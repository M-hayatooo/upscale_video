# 🎥 AI Video Upscaler (1080p / 4K)

A **local-first, privacy-friendly AI video upscaling tool** built in Python.  
Upscale videos to **1080p and 4K** using **Real-ESRGAN (AI)** with automatic fallback to **FSRCNN (CPU)**.

No cloud. No uploads. Fully offline.

This repository is a performance-focused fork of
[pratik227/upscale_video_4k](https://github.com/pratik227/upscale_video_4k).

---

## ✨ Features

### AI Upscaling
- Real-ESRGAN (RRDBNet) for high-quality AI enhancement  
- NVIDIA CUDA and Apple Silicon (MPS) support  
- RRDBNet (Real-ESRGAN x2/x4/x8) and SRVGGNetCompact weights (e.g. Ani4K v2 Compact) are detected automatically  

### Fast GPU Pipeline
- The whole frame is inferred at once in **fp16** on the GPU (falls back to tiles if GPU memory runs out)  
- Resizing and padding to 1080p also run on the GPU; only the final 8-bit frame is copied back  
- **`torch.compile`** on CUDA for roughly 1.4× faster inference (first run compiles for about a minute, later runs reuse the cache)  
- Decoding, upscaling and encoding run in parallel threads, so the GPU never waits on I/O  
- The 1080p and 4K files are encoded **in a single pass** from the same frames  

In a side-by-side test on the same machine (RTX 3090, 1290×720 source), this fork processes
frames about **2.7× faster** than the upstream version (≈4.4 s → ≈1.6 s per frame).

### Smart Fallback
- Automatically switches to OpenCV **FSRCNN** when no GPU (or no PyTorch) is available  
- Works on CPU-only systems without configuration  

### 1080p → 4K Pipeline
- AI upscale to a 1080p master  
- **Lanczos** upscale to 4K, done from the uncompressed 1080p frames in the same pass  

### Aspect Ratio Handling
- Automatic **4:3 → 16:9** pillarboxing (and letterboxing for wider sources)  
- Anamorphic sources (e.g. DVD 720x480) are shown at their correct display aspect  
- Smart padding (no stretching or cropping)  

### Audio Preservation
- Original audio stream is copied bit-for-bit into the upscaled video  
- Frames are decoded and encoded through FFmpeg, so frame rate and A/V sync are preserved exactly  

### Local & Offline
- No uploads, no server-side processing; no data leaves your machine  

---

## 🖥 Platform & Hardware Support

### Operating Systems
- Linux (tested), macOS, Windows  

### Acceleration Backends

| Hardware | Backend | Model |
|--------|--------|--------|
| NVIDIA GPU | CUDA (fp16 + `torch.compile`) | Real-ESRGAN |
| Apple Silicon | MPS (fp16) | Real-ESRGAN |
| CPU-only | OpenCV | FSRCNN (fallback) |

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.9+** (developed with Python 3.13 and PyTorch 2.x)  
- **FFmpeg** (must be available in PATH)  

### Install FFmpeg

#### macOS
```bash
brew install ffmpeg
```

#### Linux
```bash
sudo apt install ffmpeg
```

#### Windows
Download from: [https://ffmpeg.org/download.html](https://ffmpeg.org/download.html)  
Ensure `ffmpeg` is added to PATH.

---

## 📦 Installation
1. **Clone the repository**
   ```bash
   git clone https://github.com/M-hayatooo/upscale_video.git
   cd upscale_video
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   Install a PyTorch build that matches your CUDA version (see [pytorch.org](https://pytorch.org/get-started/locally/)).
   CPU-only machines can skip the PyTorch lines in `requirements.txt`; the script
   falls back to FSRCNN automatically when PyTorch is not installed.

3. **Download model weights**

   **AI Upscaling (GPU, recommended)**  
   Place the file in the project root (or in `weights/`), or point to it with `--weights`:
   - [`RealESRGAN_x4plus.pth`](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) (official, found automatically)
   - `RealESRGAN_x4.pth` (ai-forever re-upload, found automatically)
   - [`RealESRGAN_x2plus.pth`](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth) (faster; pass it with `--weights`)
   - [`2x_Ani4Kv2_G6i2_Compact_107500.pth`](https://github.com/Sirosky/Upscale-Hub/releases/download/Ani4K-v2/2x_Ani4Kv2_G6i2_Compact_107500.pth)
     (Ani4K v2 Compact by Sirosky; trained for anime, very fast; pass it with `--weights`).
     **License: CC BY-NC 4.0, non-commercial use only.**

   **CPU Fallback**  
   ```bash
   curl -L -o models/FSRCNN_x3.pb https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x3.pb
   ```

---

## 🛠 Usage

```bash
# 1080p master + 4K delivery, next to the input file
python upscale_video.py my_video.mp4

# Choose output paths
python upscale_video.py my_video.mp4 -o master_1080p.mp4 --output-4k delivery_4k.mp4

# 1080p only
python upscale_video.py my_video.mp4 --no-4k

# Build the 4K file straight from the AI output (sharper with x4 weights)
python upscale_video.py my_video.mp4 --direct-4k

# Faster x2 model (about 1/4 of the x4 compute; enough for 720p+ sources)
python upscale_video.py my_video.mp4 --weights weights/RealESRGAN_x2plus.pth

# Anime: Ani4K v2 Compact (2x), then straight to 4K
python upscale_video.py my_anime.mp4 --weights weights/2x_Ani4Kv2_G6i2_Compact_107500.pth --direct-4k

# Only the Lanczos 4K step, from an existing 1080p file
python upscale_video.py master_1080p.mp4 --only-4k -o delivery_4k.mp4

# Force a backend, tune the encoder
python upscale_video.py my_video.mp4 --device cpu --crf 20 --preset slow
```

Run `python upscale_video.py --help` for all options.

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --output` | `<input>_1080p.mp4` | 1080p output path (4K path when using `--only-4k`) |
| `--output-4k` | `<input>_4k.mp4` | 4K output path |
| `--no-4k` | off | Skip the 4K delivery file |
| `--direct-4k` | off | Resize the AI output straight to 4K on the GPU instead of Lanczos-upscaling the 1080p frames (keeps more detail with x4 weights; AI artifacts are more visible too) |
| `--only-4k` | off | Skip AI upscaling; Lanczos-scale the input to 4K |
| `--device` | `auto` | `auto`, `cuda`, `mps` (Real-ESRGAN) or `cpu` (FSRCNN) |
| `--weights` | auto-detect | RRDBNet (Real-ESRGAN) or SRVGGNetCompact `.pth` file; architecture and scale are detected from the weights |
| `--fsrcnn-model` | `models/FSRCNN_x3.pb` | FSRCNN model for the CPU path |
| `--tile` | `0` | Tile size in source pixels; `0` = whole frame (auto-falls back to 512px tiles on GPU out-of-memory) |
| `--fp32` | off | Run Real-ESRGAN in fp32 instead of fp16 (slower) |
| `--no-compile` | off | Skip `torch.compile` on CUDA (no compile wait, but about 1.4× slower per frame) |
| `--crf` | `18` | x264 quality (lower = better, larger file) |
| `--preset` | `medium` | x264 speed preset |

### Output
- AI-enhanced 1080p master (H.264, `yuv420p`, original audio copied)
- 4K delivery file, encoded in the same pass: a Lanczos upscale of the 1080p frames by default, or the AI output resized straight to 4K with `--direct-4k`
- Exact source frame rate and frame count preserved

---

## 📚 Python Dependencies
- `numpy`, `ffmpeg-python`, `tqdm`
- `opencv-contrib-python<5.1` (the *contrib* build is required for FSRCNN; OpenCV 5.1 dropped TensorFlow `.pb` support; do not install plain `opencv-python` alongside it)
- `torch` (GPU path only)

The Real-ESRGAN network (RRDBNet) is defined in [`rrdbnet.py`](rrdbnet.py), so no
separate Real-ESRGAN package or `huggingface-hub` pin is required.

---

## ⚙️ Processing Notes
- GPU acceleration is auto-detected at runtime (`--device` overrides it)
- FSRCNN fallback is used automatically if no GPU or no PyTorch is available
- With RRDBNet the model accounts for ~99% of the per-frame time; the x2 weights are the easiest way to go faster
- Compact models (e.g. Ani4K v2) are 20× or more faster than RRDBNet x4, so x264 encoding becomes the limit; `torch.compile` brings little there and `--no-compile` avoids its warm-up
- On the first CUDA run, `torch.compile` needs about a minute before the first frame; for short one-off clips `--no-compile` can be quicker
- Sources already at 1080p or higher are better served by `--only-4k`

### Suitable for
- Old SD / 720p footage
- Personal media restoration
- Content remastering
- Offline processing pipelines

---

## 🙏 Credits
- Original project: [pratik227/upscale_video_4k](https://github.com/pratik227/upscale_video_4k) by Pratik Patel
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang et al.
- RRDBNet architecture in `rrdbnet.py` adapted from [BasicSR](https://github.com/XPixelGroup/BasicSR) (Apache 2.0) via [ai-forever/Real-ESRGAN](https://github.com/ai-forever/Real-ESRGAN) (BSD 3-Clause); see [licenses/](licenses/)
- [FSRCNN TensorFlow models](https://github.com/Saafke/FSRCNN_Tensorflow)
- [Ani4K v2](https://github.com/Sirosky/Upscale-Hub) by Sirosky (weights not included; CC BY-NC 4.0)
- SRVGGNetCompact architecture in `srvgg.py` adapted from [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD 3-Clause)

## 🧑‍💻 Maintainer
[M-hayatooo](https://github.com/M-hayatooo)

---

## 📄 License
MIT License (original copyright by Pratik Patel is retained).  
See the [LICENSE](LICENSE) file for details. Third-party code in `rrdbnet.py` and `srvgg.py`
keeps its own licenses, listed in [licenses/](licenses/). Model weights are not included and
keep their own licenses.
