#!/usr/bin/env python3
"""Local AI video upscaler: SD -> 1080p (Real-ESRGAN or FSRCNN) -> optional 4K (Lanczos).

Examples:
    python upscale_video.py input.mp4
    python upscale_video.py input.mp4 -o master_1080p.mp4 --output-4k delivery_4k.mp4
    python upscale_video.py input.mp4 --no-4k --device cpu
    python upscale_video.py master_1080p.mp4 --only-4k -o delivery_4k.mp4

Frames are decoded and encoded through FFmpeg pipes, so the frame count, frame
rate and audio always stay in sync. Nothing is uploaded anywhere.
"""
from __future__ import annotations

import argparse
import logging
import os
import queue
import shutil
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import ffmpeg
import numpy as np
from tqdm import tqdm

log = logging.getLogger("upscale")

HD_SIZE = (1920, 1080)
UHD_SIZE = (3840, 2160)

REALESRGAN_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
)
DEFAULT_WEIGHTS = (
    "RealESRGAN_x4plus.pth",
    "RealESRGAN_x4.pth",
    "weights/RealESRGAN_x4plus.pth",
    "weights/RealESRGAN_x4.pth",
)

FSRCNN_SCALE = 3
DEFAULT_FSRCNN = "models/FSRCNN_x3.pb"
FSRCNN_URL = "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x3.pb"

FFMPEG_QUIET = ("-loglevel", "error")


# ===============================
# Video metadata
# ===============================
@dataclass
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    sar: Fraction  # sample (pixel) aspect ratio; 1 for square pixels
    frame_count: int  # 0 when unknown
    has_audio: bool

    @property
    def fps_str(self) -> str:
        """Exact rational frame rate for FFmpeg, e.g. '30000/1001'."""
        return f"{self.fps.numerator}/{self.fps.denominator}"


def _parse_ratio(value: str | None, sep: str) -> Fraction | None:
    if not value:
        return None
    try:
        num, den = value.split(sep)
        ratio = Fraction(int(num), int(den))
    except (ValueError, ZeroDivisionError):
        return None
    return ratio if ratio > 0 else None


def probe_video(path: Path) -> VideoInfo:
    try:
        probe = ffmpeg.probe(str(path))
    except ffmpeg.Error as exc:
        raise SystemExit(f"ffprobe failed for {path}:\n{_stderr(exc)}") from exc

    streams = probe.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise SystemExit(f"No video stream found in {path}")

    # avg_frame_rate is the true average; r_frame_rate can be inflated for VFR sources.
    fps = _parse_ratio(video.get("avg_frame_rate"), "/") or _parse_ratio(
        video.get("r_frame_rate"), "/"
    )
    if fps is None:
        raise SystemExit(f"Could not determine frame rate of {path}")

    sar = _parse_ratio(video.get("sample_aspect_ratio"), ":") or Fraction(1)

    frame_count = int(video.get("nb_frames") or 0)
    if not frame_count:
        duration = float(video.get("duration") or probe.get("format", {}).get("duration") or 0)
        frame_count = round(duration * fps) if duration > 0 else 0

    return VideoInfo(
        width=int(video["width"]),
        height=int(video["height"]),
        fps=fps,
        sar=sar,
        frame_count=frame_count,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


def _stderr(exc: ffmpeg.Error) -> str:
    return (exc.stderr or b"").decode(errors="replace").strip() or str(exc)


# ===============================
# Upscalers
# ===============================
class Upscaler:
    name = "none"

    def process(
        self, frame_bgr: np.ndarray, sizes: tuple[tuple[int, int], ...], sar: Fraction
    ) -> list[np.ndarray]:
        """Super-resolve one BGR frame once and fit the result into each of `sizes`
        (see fit_frame), returning one BGR frame per size."""
        raise NotImplementedError


class RealESRGANUpscaler(Upscaler):
    """Real-ESRGAN-style super-resolution on the GPU: RRDBNet (rrdbnet.py, e.g.
    RealESRGAN_x4plus) or SRVGGNetCompact (srvgg.py, e.g. Ani4K v2 Compact), picked
    from the weights.

    Unlike the patch-based predict() helper of ai-forever/Real-ESRGAN (numpy
    patches, a float32 4x image copied back to the CPU, PIL conversions), the
    frame is uploaded once as uint8, inferred in half
    precision (whole frame, or large tiles if memory runs out), resized and
    padded to the output size on the GPU, and only the final uint8 frame is
    copied back.
    """

    # Context around the frame border and between tiles; 10 matches the official
    # Real-ESRGAN inference defaults (pre_pad / tile_pad). Every extra pixel costs
    # model time on all four sides.
    REFLECT_PAD = 10
    FALLBACK_TILE = 512
    # Inductor autotunes the convolutions for this frame size. The first run
    # compiles for about a minute; later runs reuse the on-disk cache (~10 s).
    COMPILE_MODE = "max-autotune-no-cudagraphs"

    def __init__(
        self, device: str, weights: Path, tile: int = 0, half: bool = True, compile_model: bool = True
    ):
        import torch
        import torch.nn.functional as F

        self.torch, self.F = torch, F
        self.device = torch.device(device)
        self.dtype = torch.float16 if half and device in ("cuda", "mps") else torch.float32
        # weights_only: third-party .pth files are pickles; only load tensors.
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        for key in ("params", "params_ema"):  # same lookup order as the wrapper
            if key in state:
                state = state[key]
                break
        model, self.scale, arch, self.input_multiple = _build_network(state)
        # Tiles must also be multiples of the input multiple (pixel unshuffle).
        self.tile = -(-tile // self.input_multiple) * self.input_multiple if tile > 0 else tile
        self.eager_model = model.eval().to(self.device, dtype=self.dtype, memory_format=torch.channels_last)
        self.model = self.eager_model
        self.compiled = False
        if device == "cuda":
            torch.backends.cudnn.benchmark = True  # frame size is fixed, so autotuning pays off
            if compile_model:
                # The model is the whole per-frame cost (~99%); compiling it fuses the
                # memory-bound activations and concatenations around each convolution.
                # Keep Triton's FMA fusion on (its pre-3.10 default, which the speedups
                # were measured with) and silence its "default will change" warning.
                # A value already set in the environment is left alone.
                os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
                self.model = torch.compile(self.eager_model, mode=self.COMPILE_MODE, dynamic=False)
                self.compiled = True

        precision = "fp16" if self.dtype == torch.float16 else "fp32"
        compiled = ", compiled" if self.compiled else ""
        self.name = f"{arch} x{self.scale} on {device} {precision}{compiled} ({weights.name})"

    def process(
        self, frame_bgr: np.ndarray, sizes: tuple[tuple[int, int], ...], sar: Fraction
    ) -> list[np.ndarray]:
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(frame_bgr).to(self.device)  # H,W,3 uint8
            x = x.permute(2, 0, 1).flip(0).unsqueeze(0)  # 1,3,H,W RGB
            x = x.to(self.dtype).div_(255).contiguous(memory_format=torch.channels_last)

            sr = self._infer(x)
            outs = [self._fit(sr, size, sar) for size in sizes]  # queued on the GPU
            return [out.cpu().numpy() for out in outs]

    def _fit(self, sr, size: tuple[int, int], sar: Fraction):
        """Resize and pad the model output to `size` on the GPU; returns H,W,3 BGR uint8."""
        F = self.F
        h, w = sr.shape[-2:]
        new_w, new_h, (top, bottom, left, right) = fit_geometry(w, h, size, sar)
        if (new_w, new_h) != (w, h):
            # antialias=True makes downscaling behave like an area filter. fp16 is
            # ample here: the result is quantized to 8 bits right after.
            sr = F.interpolate(sr, size=(new_h, new_w), mode="bicubic",
                               align_corners=False, antialias=True)
        if top or bottom or left or right:
            sr = F.pad(sr, (left, right, top, bottom), value=0.0)

        # Not in place: `sr` may still be the model output shared by other sizes.
        out = sr.clamp(0, 1).mul_(255).round_().to(self.torch.uint8)
        return out[0].flip(0).permute(1, 2, 0).contiguous()

    def _infer(self, x):
        # RRDBNet x2/x1 pixel-unshuffle their input, so it needs dimensions that
        # are multiples of 2/4.
        h, w = x.shape[-2:]
        m = self.input_multiple
        pad_h, pad_w = -h % m, -w % m
        if pad_h or pad_w:
            x = self.F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
            return self._infer_even(x)[..., : h * self.scale, : w * self.scale]
        return self._infer_even(x)

    def _infer_even(self, x):
        if self.tile <= 0:
            try:
                return self._run(x)
            except self.torch.cuda.OutOfMemoryError:
                self.tile = self.FALLBACK_TILE
            # The exception traceback can hold GPU tensors until the handler exits.
            self.torch.cuda.empty_cache()
            log.warning("Out of GPU memory on a whole frame; switching to %dpx tiles.", self.tile)
        return self._run_tiled(x)

    def _forward(self, x):
        if self.compiled:
            try:
                return self.model(x)
            except self.torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:  # compiler/toolchain problems surface on the first call
                log.warning("torch.compile failed (%s: %s); continuing without it.", type(exc).__name__, exc)
                self.model, self.compiled = self.eager_model, False
        return self.model(x)

    def _run(self, x):
        p, s = self.REFLECT_PAD, self.scale
        y = self._forward(self.F.pad(x, (p, p, p, p), mode="reflect"))
        return y[..., p * s:-p * s, p * s:-p * s]

    def _run_tiled(self, x):
        """Tile-by-tile inference; each tile sees REFLECT_PAD px of context on every side."""
        p, s, t = self.REFLECT_PAD, self.scale, self.tile
        _, c, h, w = x.shape
        xp = self.F.pad(x, (p, p, p, p), mode="reflect")
        out = x.new_empty((1, c, h * s, w * s))
        for y0 in range(0, h, t):
            y1 = min(y0 + t, h)
            for x0 in range(0, w, t):
                x1 = min(x0 + t, w)
                tile = self._forward(xp[..., y0:y1 + 2 * p, x0:x1 + 2 * p])
                out[..., y0 * s:y1 * s, x0 * s:x1 * s] = \
                    tile[..., p * s:(p + y1 - y0) * s, p * s:(p + x1 - x0) * s]
        return out


def _build_network(state: dict):
    """Pick the architecture from the weights and load them.

    Returns (model, scale, label, input_multiple), where input_multiple is the
    factor the input height and width must be divisible by.
    """
    if "conv_first.weight" in state:  # RRDBNet (Real-ESRGAN x4plus / x2plus)
        from rrdbnet import RRDBNet

        # x2 / x1 models pixel-unshuffle the input into 12 / 48 channels;
        # x4 / x8 take 3, and x8 has an extra upsampling conv.
        in_ch = state["conv_first.weight"].shape[1]
        scale = {12: 2, 48: 1}.get(in_ch) or (8 if "conv_up3.weight" in state else 4)
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
        label, multiple = "Real-ESRGAN", {2: 2, 1: 4}.get(scale, 1)
    elif "body.0.weight" in state:  # SRVGGNetCompact (realesr-*v3, Ani4K v2 Compact, ...)
        from srvgg import SRVGGNetCompact, compact_config

        config = compact_config(state)
        model = SRVGGNetCompact(**config)
        scale, label, multiple = config["upscale"], "Compact", 1
    else:
        raise SystemExit("Unrecognised weights: expected an RRDBNet or SRVGGNetCompact state dict.")
    model.load_state_dict(state, strict=True)
    return model, scale, label, multiple


class FSRCNNUpscaler(Upscaler):
    """OpenCV FSRCNN, CPU only. Needs opencv-contrib-python for cv2.dnn_superres."""

    def __init__(self, model_path: Path):
        install_help = (
            "Reinstall a compatible OpenCV contrib build with:\n"
            "  pip uninstall -y opencv-python opencv-contrib-python\n"
            '  pip install "opencv-contrib-python<5.1"'
        )
        if not hasattr(cv2, "dnn_superres"):
            raise SystemExit(f"cv2.dnn_superres is missing.\n{install_help}")
        if model_path.suffix.lower() == ".pb" and not hasattr(cv2.dnn, "readNetFromTensorflow"):
            raise SystemExit(
                f"OpenCV {cv2.__version__} cannot load TensorFlow FSRCNN models such as {model_path}.\n"
                f"{install_help}"
            )
        self.sr = cv2.dnn_superres.DnnSuperResImpl_create()
        self.sr.readModel(str(model_path))
        self.sr.setModel("fsrcnn", FSRCNN_SCALE)
        self.name = f"OpenCV FSRCNN x{FSRCNN_SCALE} on cpu ({model_path.name})"

    def process(
        self, frame_bgr: np.ndarray, sizes: tuple[tuple[int, int], ...], sar: Fraction
    ) -> list[np.ndarray]:
        sr = self.sr.upsample(frame_bgr)
        return [fit_frame(sr, size, sar) for size in sizes]


def select_device(requested: str) -> str:
    """Resolve 'auto' to cuda/mps/cpu. Torch is only imported when a GPU is wanted."""
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if requested != "auto":
            raise SystemExit(f"--device {requested} needs PyTorch, which is not installed.")
        log.warning("PyTorch not installed; falling back to CPU (FSRCNN).")
        return "cpu"

    cuda_ok = torch.cuda.is_available()
    mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()

    if requested == "auto":
        if cuda_ok:
            return "cuda"
        if mps_ok:
            return "mps"
        return "cpu"
    if requested == "cuda" and not cuda_ok:
        raise SystemExit("--device cuda requested but CUDA is not available.")
    if requested == "mps" and not mps_ok:
        raise SystemExit("--device mps requested but Apple MPS is not available.")
    return requested


def find_weights(explicit: Path | None) -> Path:
    candidates = [explicit] if explicit else [Path(p) for p in DEFAULT_WEIGHTS]
    for path in candidates:
        if path.is_file():
            return path
    looked = ", ".join(str(p) for p in candidates)
    raise SystemExit(
        f"Real-ESRGAN weights not found (looked for: {looked}).\n"
        f"Download RealESRGAN_x4plus.pth into the project root or pass --weights:\n  {REALESRGAN_URL}"
    )


def find_fsrcnn_model(path: Path) -> Path:
    if path.is_file():
        return path
    raise SystemExit(
        f"FSRCNN model not found: {path}\nDownload it with:\n"
        f"  curl -L -o {path} {FSRCNN_URL}"
    )


def build_upscaler(
    device: str, weights: Path | None, fsrcnn_model: Path, tile: int, half: bool, compile_model: bool
) -> Upscaler:
    if device == "cpu":
        return FSRCNNUpscaler(find_fsrcnn_model(fsrcnn_model))
    return RealESRGANUpscaler(
        device, find_weights(weights), tile=tile, half=half, compile_model=compile_model
    )


# ===============================
# Geometry
# ===============================
@lru_cache(maxsize=32)
def fit_geometry(
    w: int, h: int, size: tuple[int, int], sar: Fraction = Fraction(1)
) -> tuple[int, int, tuple[int, int, int, int]]:
    """Resized (width, height) and (top, bottom, left, right) black padding that fit a
    w x h frame inside `size` while keeping its display aspect ratio.

    Handles 4:3 -> 16:9 (pillarbox), wider-than-16:9 (letterbox) and anamorphic
    sources (non-square pixels, e.g. DVD 720x480) without stretching or cropping.
    """
    target_w, target_h = size
    display_w = w * sar  # width the frame should have with square pixels

    scale = min(target_w / display_w, target_h / h)
    new_w = min(target_w, max(1, round(display_w * scale)))
    new_h = min(target_h, max(1, round(h * scale)))

    pad_x, pad_y = target_w - new_w, target_h - new_h
    return new_w, new_h, (pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2)


def fit_frame(frame: np.ndarray, size: tuple[int, int], sar: Fraction = Fraction(1)) -> np.ndarray:
    """Scale `frame` to fit inside `size` keeping the display aspect ratio, then pad with black."""
    h, w = frame.shape[:2]
    new_w, new_h, (top, bottom, left, right) = fit_geometry(w, h, size, sar)
    padded = top or bottom or left or right

    if (new_w, new_h) == (w, h):
        if padded:
            return cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
        return frame

    interp = cv2.INTER_LANCZOS4 if new_w * new_h > w * h else cv2.INTER_AREA
    if not padded:
        return cv2.resize(frame, (new_w, new_h), interpolation=interp)

    # Resize into the final image so the resized pixels are written only once.
    channels = frame.shape[2:] if frame.ndim == 3 and frame.shape[2] > 1 else ()
    out = np.empty((size[1], size[0], *channels), dtype=frame.dtype)
    out[:top] = out[top + new_h:] = 0
    out[top:top + new_h, :left] = out[top:top + new_h, left + new_w:] = 0
    cv2.resize(
        frame, (new_w, new_h), dst=out[top:top + new_h, left:left + new_w], interpolation=interp
    )
    return out


# ===============================
# FFmpeg pipelines
# ===============================
def _open_decoder(src: Path, info: VideoInfo):
    """Decode `src` to raw BGR frames at a constant frame rate on stdout."""
    return (
        ffmpeg.input(str(src))["v:0"]
        .output("pipe:", format="rawvideo", pix_fmt="bgr24", r=info.fps_str)
        .global_args(*FFMPEG_QUIET, "-nostdin")
        .run_async(pipe_stdout=True)
    )


def _h264_output(video, audio, dst: Path, crf: int, preset: str, **video_options):
    streams = [video, audio] if audio is not None else [video]
    kwargs = {
        "vcodec": "libx264",
        "pix_fmt": "yuv420p",
        "crf": crf,
        "preset": preset,
        "movflags": "+faststart",
    }
    if audio is not None:
        kwargs["acodec"] = "copy"
    return ffmpeg.output(*streams, str(dst), **kwargs, **video_options)


def _lanczos_filter(size: tuple[int, int]) -> str:
    return f"scale={size[0]}:{size[1]}:flags=lanczos"


def _open_encoder(
    src: Path, info: VideoInfo, crf: int, preset: str, size: tuple[int, int],
    outputs: list[tuple[Path, tuple[int, int] | None]],
):
    """Read one BGR stream of `size` from stdin and encode it to every (dst, scale_to)
    output; outputs with `scale_to` are Lanczos-resized to that size first."""
    width, height = size
    video = ffmpeg.input(
        "pipe:", format="rawvideo", pix_fmt="bgr24", s=f"{width}x{height}", r=info.fps_str
    ).video
    audio = ffmpeg.input(str(src)).audio if info.has_audio else None
    streams = [
        _h264_output(
            video, audio, dst, crf, preset, r=info.fps_str,
            **({"vf": _lanczos_filter(scale_to)} if scale_to else {}),
        )
        for dst, scale_to in outputs
    ]
    return (
        ffmpeg.merge_outputs(*streams)
        .overwrite_output()
        .global_args(*FFMPEG_QUIET, "-nostdin")
        .run_async(pipe_stdin=True)
    )


QUEUE_DEPTH = 8  # frames buffered between the decode, upscale and encode stages


def upscale_video(
    src: Path, dst: Path, info: VideoInfo, upscaler: Upscaler, crf: int, preset: str,
    dst_4k: Path | None = None, direct_4k: bool = False,
) -> int:
    """Upscale to 1080p and optionally to 4K, with pipe I/O in background threads.

    By default the 4K file is a Lanczos upscale of the 1080p frames, encoded by the
    same FFmpeg process. With `direct_4k`, the AI output is resized straight to 4K
    on the GPU and sent to a second encoder, keeping the detail the model produced
    above 1080p.
    """
    if dst_4k is not None and direct_4k:
        sizes = (HD_SIZE, UHD_SIZE)
        encoder_specs = [(HD_SIZE, [(dst, None)]), (UHD_SIZE, [(dst_4k, None)])]
    else:
        sizes = (HD_SIZE,)
        outputs = [(dst, None)] + ([(dst_4k, UHD_SIZE)] if dst_4k is not None else [])
        encoder_specs = [(HD_SIZE, outputs)]

    try:
        with ExitStack() as stack:
            decoder = stack.enter_context(_open_decoder(src, info))
            encoders = [
                stack.enter_context(_open_encoder(src, info, crf, preset, size, outputs))
                for size, outputs in encoder_specs
            ]
            written = _process_frames(decoder, encoders, info, upscaler, sizes)
    except BrokenPipeError as exc:
        raise SystemExit("FFmpeg encoder exited early; see its error output above.") from exc

    if decoder.returncode != 0:
        raise SystemExit(f"FFmpeg decoder failed (exit code {decoder.returncode}).")
    for encoder in encoders:
        if encoder.returncode != 0:
            raise SystemExit(f"FFmpeg encoder failed (exit code {encoder.returncode}).")
    if written == 0:
        raise SystemExit("No frames were decoded from the input.")
    if info.frame_count and abs(written - info.frame_count) > 2:
        log.warning("Expected about %d frames but wrote %d.", info.frame_count, written)
    return written


def _process_frames(
    decoder, encoders: list, info: VideoInfo, upscaler: Upscaler, sizes: tuple[tuple[int, int], ...]
) -> int:
    """Decode -> upscale -> encode. encoders[i] receives the frames fitted to sizes[i]."""
    shape = (info.height, info.width, 3)
    stop = threading.Event()
    in_q: queue.Queue[np.ndarray | None] = queue.Queue(QUEUE_DEPTH)
    out_qs: list[queue.Queue[np.ndarray | None]] = [queue.Queue(QUEUE_DEPTH) for _ in encoders]

    def put(q: queue.Queue[np.ndarray | None], item: np.ndarray | None) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def get(q: queue.Queue[np.ndarray | None]) -> np.ndarray | None:
        while not stop.is_set():
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                pass
        return None

    def read_frames() -> None:
        with decoder.stdout as pipe:
            while not stop.is_set():
                frame = np.empty(shape, dtype=np.uint8)
                count = pipe.readinto(frame)
                if stop.is_set():
                    return
                if not count:
                    put(in_q, None)
                    return
                if count != frame.nbytes:
                    raise SystemExit("FFmpeg decoder returned an incomplete frame.")
                put(in_q, frame)

    def write_frames(encoder, out_q: queue.Queue[np.ndarray | None]) -> None:
        with encoder.stdin as pipe:
            while (frame := get(out_q)) is not None:
                pipe.write(frame)

    def abort() -> None:
        stop.set()
        for proc in (decoder, *encoders):
            proc.kill()

    def worker(task: Callable[..., None], *args) -> None:
        try:
            task(*args)
        except BaseException:
            abort()
            raise

    written = 0
    with ThreadPoolExecutor(max_workers=1 + len(encoders), thread_name_prefix="ffmpeg") as workers:
        try:
            reader = workers.submit(worker, read_frames)
            writers = [
                workers.submit(worker, write_frames, encoder, out_q)
                for encoder, out_q in zip(encoders, out_qs)
            ]
            with tqdm(total=info.frame_count or None, desc=upscaler.name, unit="frame") as bar:
                while (frame := get(in_q)) is not None:
                    outs = upscaler.process(frame, sizes, info.sar)
                    if not all(put(out_q, out) for out_q, out in zip(out_qs, outs)):
                        break
                    written += 1
                    bar.update(1)
            for out_q in out_qs:
                put(out_q, None)
            reader.result()
            for writer in writers:
                writer.result()
        except BaseException:
            abort()
            raise
    return written


def lanczos_upscale(src: Path, dst: Path, size: tuple[int, int], crf: int, preset: str) -> None:
    """Re-encode `src` at `size` with a Lanczos resize. Audio is copied as-is."""
    source = ffmpeg.input(str(src))
    try:
        (
            _h264_output(source["v:0"], source["a?"], dst, crf, preset, vf=_lanczos_filter(size))
            .overwrite_output()
            .global_args(*FFMPEG_QUIET, "-stats", "-nostdin")
            .run()
        )
    except ffmpeg.Error as exc:
        raise SystemExit(f"FFmpeg 4K upscale failed:\n{_stderr(exc)}") from exc


# ===============================
# CLI
# ===============================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upscale a video to 1080p with AI, then optionally to 4K with Lanczos. Fully offline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="source video file")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="1080p output path (default: <input>_1080p.mp4). With --only-4k this is the 4K output path.",
    )
    parser.add_argument(
        "--output-4k", type=Path, default=None,
        help="4K output path (default: <input>_4k.mp4)",
    )
    parser.add_argument("--no-4k", action="store_true", help="skip the 4K delivery file")
    parser.add_argument(
        "--direct-4k", action="store_true",
        help="build the 4K file straight from the AI output instead of Lanczos-upscaling the 1080p "
             "frames (sharper with x4 weights; AI artifacts are more visible too)",
    )
    parser.add_argument(
        "--only-4k", action="store_true",
        help="skip AI upscaling and only Lanczos-scale INPUT (e.g. an existing 1080p master) to 4K",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto",
        help="cuda/mps run Real-ESRGAN; cpu runs OpenCV FSRCNN",
    )
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="RRDBNet (Real-ESRGAN) or SRVGGNetCompact .pth file; architecture and scale are "
             "detected from the weights (default: search project root and weights/)",
    )
    parser.add_argument("--fsrcnn-model", type=Path, default=Path(DEFAULT_FSRCNN), help="FSRCNN .pb file for the CPU path")
    parser.add_argument(
        "--tile", type=int, default=0,
        help="Real-ESRGAN tile size in source pixels; 0 = whole frame (falls back to tiles on GPU out-of-memory)",
    )
    parser.add_argument("--fp32", action="store_true", help="run Real-ESRGAN in fp32 instead of fp16 (slower)")
    parser.add_argument(
        "--no-compile", action="store_true",
        help="skip torch.compile on CUDA (about 1.4x slower per frame, but no ~1 min compile on the first run)",
    )
    parser.add_argument("--crf", type=int, default=18, help="x264 quality; lower is better and larger")
    parser.add_argument("--preset", default="medium", help="x264 speed preset (ultrafast ... veryslow)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    args = parser.parse_args(argv)
    if args.no_4k and args.only_4k:
        parser.error("--no-4k and --only-4k are mutually exclusive")
    if args.no_4k and args.output_4k:
        parser.error("--output-4k has no effect together with --no-4k")
    if args.direct_4k and (args.no_4k or args.only_4k):
        parser.error("--direct-4k needs the AI pass and a 4K output; drop --no-4k / --only-4k")
    if args.only_4k and args.output_4k:
        parser.error("with --only-4k use -o/--output for the 4K path")
    return args


def check_tools() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise SystemExit(f"{' and '.join(missing)} not found in PATH. Install FFmpeg first.")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    check_tools()

    src: Path = args.input
    if not src.is_file():
        raise SystemExit(f"Input video not found: {src}")

    if args.only_4k:
        dst = args.output or src.with_name(f"{src.stem}_4k.mp4")
        log.info("Creating 4K delivery file from %s (Lanczos)...", src)
        lanczos_upscale(src, dst, UHD_SIZE, args.crf, args.preset)
        log.info("4K delivery complete: %s", dst)
        return 0

    info = probe_video(src)
    log.info(
        "Source: %dx%d, %s fps, %s frames, audio=%s",
        info.width, info.height, info.fps_str,
        info.frame_count or "unknown", "yes" if info.has_audio else "no",
    )
    if info.sar != 1:
        log.info("Anamorphic source (pixel aspect %s); output will use the display aspect.", info.sar)
    if info.height >= HD_SIZE[1]:
        log.warning("Source is already %dp; AI upscaling adds little here. Consider --only-4k.", info.height)

    device = select_device(args.device)
    upscaler = build_upscaler(
        device, args.weights, args.fsrcnn_model, args.tile, not args.fp32, not args.no_compile
    )
    log.info("Upscaler: %s", upscaler.name)
    if getattr(upscaler, "compiled", False):
        log.info("Compiling the model on the first frame (about 1 min the first time, cached afterwards).")

    out_1080p = args.output or src.with_name(f"{src.stem}_1080p.mp4")
    out_1080p.parent.mkdir(parents=True, exist_ok=True)
    out_4k = None
    if not args.no_4k:
        out_4k = args.output_4k or src.with_name(f"{src.stem}_4k.mp4")
        out_4k.parent.mkdir(parents=True, exist_ok=True)
        source = "straight from the AI output" if args.direct_4k else "by Lanczos from the 1080p frames"
        log.info("Encoding the 4K delivery file %s in the same pass: %s", source, out_4k)

    written = upscale_video(
        src, out_1080p, info, upscaler, args.crf, args.preset, dst_4k=out_4k, direct_4k=args.direct_4k
    )
    log.info("1080p master complete (%d frames): %s", written, out_1080p)
    if out_4k:
        log.info("4K delivery complete: %s", out_4k)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
