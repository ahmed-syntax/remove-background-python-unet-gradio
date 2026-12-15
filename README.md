# Background Remover

A Python and Gradio app for removing or replacing backgrounds in images and video. It uses pretrained segmentation models through rembg and processes video frames with OpenCV.

## Run locally

Use Python 3.11 in a virtual environment. Open a terminal in the repository root, where `main.py` and `requirements.txt` are located.

```bash
python -m pip install -r requirements.txt "gradio>=4.40,<6"
python main.py
```

Open the local URL printed in the terminal. The version constraint keeps the app on the Gradio API used by the current interface. The first use of a segmentation model may download its weights.

## What it does

- Export an image with transparency, or use a solid color, a replacement image, or a blurred background.
- Preview the segmentation mask, adjust its edges, and process multiple images from one tab.
- Process MP4 video frame by frame. The video tab is experimental. Output requires an available MP4 encoder and contains no audio track.

Segmentation quality depends on the model and input. Processing video can be slow on CPU. The [examples directory](assets/examples/README.txt) explains where to put your own samples.

## Author and license

Ahmed Ibrahim ([ahmedsyntax](https://ahmedsyntax.com/)). See [LICENSE](LICENSE) for the project’s MIT license and original notice. [Ko-fi](https://ko-fi.com/ahmedsyntax)
