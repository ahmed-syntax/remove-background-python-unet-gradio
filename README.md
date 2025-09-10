Recent BG Remover

Overview
- Gradio-based app to remove backgrounds from images and videos.
- Uses `rembg` (U^2-Net ONNX) under the hood with optional effects.
- Fancy multi-tab UI with presets, color backgrounds, blur, and replacement images.

Quickstart
- Python 3.9+ recommended
- Install deps: `pip install -r requirements.txt`
- Run UI (from the `recent/` folder): `python main.py`
- Or from parent folder: `python recent/main.py`
 
Support
- [![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/ahmedsyntax)

Features
- Image background removal to transparent PNG
- Replace background with solid color or custom image
- Edge refinement (feather) + small denoise
- Video background removal (MP4) with color or image background
- Batch image processing
- Drag & drop, live preview, downloadable results

Project Structure
- `main.py` – entrypoint to launch app
- `app/gui.py` – Gradio UI and routing
- `app/processor.py` – core image/video processing
- `app/video.py` – video utilities and processing loop
- `app/themes.py` – theme and style helpers
- `app/styles.css` – extra CSS for polish
- `assets/examples/` – sample placeholders
- `tests/test_processor.py` – smoke test for image path in/out
- `requirements.txt` – pinned dependencies

License
- Copyright (c) 2025 Ahmedsyntax (https://ahmedsyntax.com)
- Licensed under the MIT License. See `LICENSE` for details.

Notes
- First run of `rembg` may download model weights.
- Video processing can be slow; GPU-accelerated ONNX runtimes (like CUDA) help.
- For highest quality humans, try model `u2net_human_seg` in Advanced settings.
