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
import shutil
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import ffmpeg
import numpy as np
from tqdm import tqdm

log = logging.getLogger("upscale")

HD_SIZE = (1920, 1080)
UHD_SIZE = (3840, 2160)

REALESRGAN_SCALE = 4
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

    def upscale(self, frame_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RealESRGANUpscaler(Upscaler):
    """Real-ESRGAN via the ai-forever wrapper (github.com/ai-forever/Real-ESRGAN)."""

    def __init__(self, device: str, weights: Path):
        import torch

        try:
            from RealESRGAN import RealESRGAN
        except ImportError as exc:
            raise SystemExit(
                f"Real-ESRGAN could not be imported ({exc}).\n"
                "Install it with:\n"
                "  pip install git+https://github.com/ai-forever/Real-ESRGAN.git 'huggingface-hub<0.26'"
            ) from exc

        self.model = RealESRGAN(torch.device(device), scale=REALESRGAN_SCALE)
        self.model.load_weights(str(weights), download=False)
        self.name = f"Real-ESRGAN x{REALESRGAN_SCALE} on {device} ({weights.name})"

    def upscale(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        sr = np.asarray(self.model.predict(rgb))  # predict() returns a PIL image
        return cv2.cvtColor(sr, cv2.COLOR_RGB2BGR)


class FSRCNNUpscaler(Upscaler):
    """OpenCV FSRCNN, CPU only. Needs opencv-contrib-python for cv2.dnn_superres."""

    def __init__(self, model_path: Path):
        if not hasattr(cv2, "dnn_superres"):
            raise SystemExit(
                "cv2.dnn_superres is missing. It ships with opencv-contrib-python, and having\n"
                "opencv-python installed alongside it can shadow it. Fix with:\n"
                "  pip uninstall -y opencv-python opencv-contrib-python && pip install opencv-contrib-python"
            )
        self.sr = cv2.dnn_superres.DnnSuperResImpl_create()
        self.sr.readModel(str(model_path))
        self.sr.setModel("fsrcnn", FSRCNN_SCALE)
        self.name = f"OpenCV FSRCNN x{FSRCNN_SCALE} on cpu ({model_path.name})"

    def upscale(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self.sr.upsample(frame_bgr)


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


def build_upscaler(device: str, weights: Path | None, fsrcnn_model: Path) -> Upscaler:
    if device == "cpu":
        return FSRCNNUpscaler(find_fsrcnn_model(fsrcnn_model))
    return RealESRGANUpscaler(device, find_weights(weights))


# ===============================
# Geometry
# ===============================
def fit_frame(frame: np.ndarray, size: tuple[int, int], sar: Fraction = Fraction(1)) -> np.ndarray:
    """Scale to fit inside `size` keeping the display aspect ratio, then pad with black.

    Handles 4:3 -> 16:9 (pillarbox), wider-than-16:9 (letterbox) and anamorphic
    sources (non-square pixels, e.g. DVD 720x480) without stretching or cropping.
    """
    target_w, target_h = size
    h, w = frame.shape[:2]
    display_w = w * sar  # width the frame should have with square pixels

    scale = min(target_w / display_w, target_h / h)
    new_w = min(target_w, max(1, round(display_w * scale)))
    new_h = min(target_h, max(1, round(h * scale)))

    if (new_w, new_h) != (w, h):
        interp = cv2.INTER_LANCZOS4 if new_w * new_h > w * h else cv2.INTER_AREA
        frame = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    pad_x, pad_y = target_w - new_w, target_h - new_h
    if pad_x or pad_y:
        frame = cv2.copyMakeBorder(
            frame,
            pad_y // 2, pad_y - pad_y // 2,
            pad_x // 2, pad_x - pad_x // 2,
            cv2.BORDER_CONSTANT, value=(0, 0, 0),
        )
    return frame


# ===============================
# FFmpeg pipelines
# ===============================
def _open_decoder(src: Path, info: VideoInfo):
    """Decode `src` to raw BGR frames at a constant frame rate on stdout."""
    return (
        ffmpeg.input(str(src))
        .output("pipe:", format="rawvideo", pix_fmt="bgr24", r=info.fps_str)
        .global_args(*FFMPEG_QUIET, "-nostdin")
        .run_async(pipe_stdout=True)
    )


def _open_encoder(dst: Path, src: Path, info: VideoInfo, size: tuple[int, int], crf: int, preset: str):
    """Encode raw BGR frames from stdin to H.264, muxing the source's audio untouched."""
    width, height = size
    video = ffmpeg.input(
        "pipe:", format="rawvideo", pix_fmt="bgr24", s=f"{width}x{height}", r=info.fps_str
    )
    streams = [video]
    kwargs = {
        "vcodec": "libx264",
        "pix_fmt": "yuv420p",
        "crf": crf,
        "preset": preset,
        "r": info.fps_str,
        "movflags": "+faststart",
    }
    if info.has_audio:
        streams.append(ffmpeg.input(str(src)).audio)
        kwargs["acodec"] = "copy"
    return (
        ffmpeg.output(*streams, str(dst), **kwargs)
        .overwrite_output()
        .global_args(*FFMPEG_QUIET)
        .run_async(pipe_stdin=True)
    )


def upscale_video(src: Path, dst: Path, info: VideoInfo, upscaler: Upscaler, crf: int, preset: str) -> int:
    """Run every frame of `src` through `upscaler`, fit it to 1080p and encode to `dst`."""
    frame_bytes = info.width * info.height * 3
    decoder = _open_decoder(src, info)
    encoder = _open_encoder(dst, src, info, HD_SIZE, crf, preset)
    written = 0

    try:
        with tqdm(total=info.frame_count or None, desc=upscaler.name, unit="frame") as bar:
            while True:
                buf = decoder.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, np.uint8).reshape(info.height, info.width, 3)
                out = fit_frame(upscaler.upscale(frame), HD_SIZE, info.sar)
                encoder.stdin.write(np.asarray(out, dtype=np.uint8).tobytes())
                written += 1
                bar.update(1)
    except BrokenPipeError as exc:
        raise SystemExit("FFmpeg encoder exited early; see its error output above.") from exc
    finally:
        decoder.stdout.close()
        try:
            encoder.stdin.close()
        except BrokenPipeError:
            pass
        decoder.wait()
        encoder.wait()

    if decoder.returncode != 0:
        raise SystemExit(f"FFmpeg decoder failed (exit code {decoder.returncode}).")
    if encoder.returncode != 0:
        raise SystemExit(f"FFmpeg encoder failed (exit code {encoder.returncode}).")
    if written == 0:
        raise SystemExit("No frames were decoded from the input.")
    if info.frame_count and abs(written - info.frame_count) > 2:
        log.warning("Expected about %d frames but wrote %d.", info.frame_count, written)
    return written


def lanczos_upscale(src: Path, dst: Path, size: tuple[int, int], crf: int, preset: str) -> None:
    """Re-encode `src` at `size` with a Lanczos resize. Audio is copied as-is."""
    width, height = size
    has_audio = probe_video(src).has_audio
    source = ffmpeg.input(str(src))
    streams = [source.video.filter("scale", width, height, flags="lanczos")]
    kwargs = {
        "vcodec": "libx264",
        "pix_fmt": "yuv420p",
        "crf": crf,
        "preset": preset,
        "movflags": "+faststart",
    }
    if has_audio:
        streams.append(source.audio)
        kwargs["acodec"] = "copy"
    try:
        (
            ffmpeg.output(*streams, str(dst), **kwargs)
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
        "--only-4k", action="store_true",
        help="skip AI upscaling and only Lanczos-scale INPUT (e.g. an existing 1080p master) to 4K",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto",
        help="cuda/mps run Real-ESRGAN; cpu runs OpenCV FSRCNN",
    )
    parser.add_argument("--weights", type=Path, default=None, help="Real-ESRGAN .pth file (default: search project root and weights/)")
    parser.add_argument("--fsrcnn-model", type=Path, default=Path(DEFAULT_FSRCNN), help="FSRCNN .pb file for the CPU path")
    parser.add_argument("--crf", type=int, default=18, help="x264 quality; lower is better and larger")
    parser.add_argument("--preset", default="medium", help="x264 speed preset (ultrafast ... veryslow)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    args = parser.parse_args(argv)
    if args.no_4k and args.only_4k:
        parser.error("--no-4k and --only-4k are mutually exclusive")
    if args.no_4k and args.output_4k:
        parser.error("--output-4k has no effect together with --no-4k")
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
    upscaler = build_upscaler(device, args.weights, args.fsrcnn_model)
    log.info("Upscaler: %s", upscaler.name)

    out_1080p = args.output or src.with_name(f"{src.stem}_1080p.mp4")
    out_1080p.parent.mkdir(parents=True, exist_ok=True)
    written = upscale_video(src, out_1080p, info, upscaler, args.crf, args.preset)
    log.info("1080p master complete (%d frames): %s", written, out_1080p)

    if not args.no_4k:
        out_4k = args.output_4k or src.with_name(f"{src.stem}_4k.mp4")
        log.info("Creating 4K delivery file (Lanczos)...")
        lanczos_upscale(out_1080p, out_4k, UHD_SIZE, args.crf, args.preset)
        log.info("4K delivery complete: %s", out_4k)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
