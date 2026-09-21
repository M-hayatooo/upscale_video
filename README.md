# 🎥 AI Video Enhancer & Upscaler

A **local-first, privacy-friendly AI video upscaling tool** built in Python.  
Upscale videos to **1080p and 4K** using **Real-ESRGAN (AI)** with automatic fallback to **FSRCNN (CPU)**.

No cloud. No uploads. Fully offline.

---

## ✨ Features

### AI Upscaling
- Real-ESRGAN for high-quality AI enhancement  
- NVIDIA CUDA support  
- Apple Silicon (MPS) support  

### Smart Fallback
- Automatically switches to OpenCV **FSRCNN** when no GPU (or no PyTorch) is available  
- Works on CPU-only systems without configuration  

### 1080p → 4K Pipeline
- AI upscale to 1080p  
- High-quality **Lanczos interpolation** for 4K delivery  

### Aspect Ratio Handling
- Automatic **4:3 → 16:9** pillarboxing (and letterboxing for wider sources)  
- Anamorphic sources (e.g. DVD 720x480) are shown at their correct display aspect  
- Smart padding (no stretching or cropping)  

### Audio Preservation
- Original audio stream is copied bit-for-bit into the upscaled video  
- Frames are decoded and encoded through FFmpeg, so frame rate and A/V sync are preserved exactly  

### Local & Offline
- No uploads  
- No server-side processing  
- No data leaves your machine  

---

## 🖥 Platform & Hardware Support

### Operating Systems
- macOS (Intel & Apple Silicon)  
- Linux  
- Windows  

### Acceleration Backends

| Hardware | Backend | Status |
|--------|--------|--------|
| NVIDIA GPU | CUDA | Real-ESRGAN |
| Apple Silicon (M1–M3) | MPS | Real-ESRGAN |
| CPU-only | OpenCV FSRCNN | Fallback |

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.9+**  
- **FFmpeg** (must be available in PATH)  

---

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
   git clone https://github.com/pratik227/video-enhance.git
   cd video-enhance
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   CPU-only machines can skip the PyTorch lines in `requirements.txt`; the script
   falls back to FSRCNN automatically when PyTorch is not installed.

3. **Download model weights**

   **AI Upscaling (GPU, recommended)**  
   Place either file in the project root (or in `weights/`), or point to it with `--weights`:
   - [`RealESRGAN_x4plus.pth`](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) (official)
   - `RealESRGAN_x4.pth` (ai-forever re-upload)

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
| `--only-4k` | off | Skip AI upscaling; Lanczos-scale the input to 4K |
| `--device` | `auto` | `auto`, `cuda`, `mps` (Real-ESRGAN) or `cpu` (FSRCNN) |
| `--weights` | auto-detect | Real-ESRGAN `.pth` file |
| `--fsrcnn-model` | `models/FSRCNN_x3.pb` | FSRCNN model for the CPU path |
| `--crf` | `18` | x264 quality (lower = better, larger file) |
| `--preset` | `medium` | x264 speed preset |

### Output
- AI-enhanced 1080p master (H.264, `yuv420p`, original audio copied)
- 4K delivery file (Lanczos upscale of the master)
- Exact source frame rate and frame count preserved

---

## 📚 Python Dependencies
- `numpy`, `ffmpeg-python`, `tqdm`, `Pillow`
- `opencv-contrib-python` (the *contrib* build is required for FSRCNN; do not install plain `opencv-python` alongside it)
- `torch`, `torchvision` (GPU path only)
- [`ai-forever/Real-ESRGAN`](https://github.com/ai-forever/Real-ESRGAN) with `huggingface-hub<0.26` (GPU path only)

---

## ⚙️ Processing Notes
- GPU acceleration is auto-detected at runtime (`--device` overrides it)
- FSRCNN fallback is used automatically if no GPU or no PyTorch is available
- Sources already at 1080p or higher are better served by `--only-4k`
- Optimized for long-form and archival video processing

### Suitable for
- Old SD footage
- Personal media restoration
- Content remastering
- Offline processing pipelines

---

## 💖 Support & Sponsorship
If this project helps you, consider supporting its development.

💝 **GitHub Sponsors**  
[https://github.com/sponsors/pratik227](https://github.com/sponsors/pratik227)

☕ **Buy Me a Coffee**  
[https://buymeacoffee.com/pratik227](https://buymeacoffee.com/pratik227)

⭐ **Free Support**  
- Star the repository
- Share on X / Reddit / Hacker News
- Recommend it to others

---

## 🧑‍💻 Maintainer
**Pratik Patel**  
Independent builder focused on local-first, privacy-respecting tools

GitHub: [https://github.com/pratik227](https://github.com/pratik227)

---

## 📄 License
MIT License  
See the [LICENSE](LICENSE) file for details.
