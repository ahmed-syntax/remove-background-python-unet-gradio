from __future__ import annotations

import io
import os
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
from PIL import Image

from .processor import RemoveOptions, remove_background_image, cutout_mask
from .video import process_video
from .themes import make_theme


def _safe_open_image(file) -> Optional[Image.Image]:
    if file is None:
        return None
    if isinstance(file, Image.Image):
        return file
    try:
        return Image.open(file)
    except Exception:
        return None


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = ''.join([c*2 for c in hex_color])
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (r, g, b)


def _build_opts(
    mode: str,
    color_hex: str,
    blur: int,
    feather: int,
    denoise: int,
    model: str,
) -> RemoveOptions:
    return RemoveOptions(
        background_mode=mode,
        color=_hex_to_rgb(color_hex),
        blur_radius=blur,
        feather_radius=feather,
        denoise_radius=denoise,
        model=model,
    )


def ui_process_image(
    image: Image.Image,
    mode: str,
    color_hex: str,
    blur: int,
    feather: int,
    denoise: int,
    model: str,
    bg_image: Optional[Image.Image],
):
    if image is None:
        return None
    opts = _build_opts(mode, color_hex, blur, feather, denoise, model)
    return remove_background_image(image, opts=opts, background_image=bg_image)


def ui_batch_images(
    files,
    mode: str,
    color_hex: str,
    blur: int,
    feather: int,
    denoise: int,
    model: str,
    bg_image: Optional[Image.Image],
):
    if not files:
        return []
    opts = _build_opts(mode, color_hex, blur, feather, denoise, model)
    out = []
    for f in files:
        try:
            im = Image.open(f.name)
            out.append(remove_background_image(im, opts=opts, background_image=bg_image))
        except Exception:
            out.append(None)
    return out


def ui_mask_preview(image: Image.Image, model: str):
    if image is None:
        return None
    return cutout_mask(image, model=model)


def ui_process_video(
    video_path: str,
    mode: str,
    color_hex: str,
    blur: int,
    feather: int,
    denoise: int,
    model: str,
    bg_image: Optional[Image.Image],
    progress=gr.Progress(track_tqdm=True),
):
    if video_path is None:
        return None, "No video provided"
    opts = _build_opts(mode, color_hex, blur, feather, denoise, model)
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "out.mp4"
    def cb(p):
        progress(p)
    path, meta = process_video(video_path, str(out_path), opts=opts, background_image=bg_image, progress=cb)
    return str(path), f"Processed {meta['frames']} frames @ {meta['fps']:.2f} fps ({meta['width']}x{meta['height']})"


def launch_app():
    theme = make_theme()

    with gr.Blocks(title="Recent BG Remover", theme=theme, css=Path(__file__).with_name("styles.css").read_text()) as demo:
        with gr.Row(equal_height=True):
            with gr.Column(scale=1):
                gr.HTML(
                    """
                    <div class='app-header'>
                      <img class='logo' src='https://em-content.zobj.net/thumbs/240/microsoft/319/scissors_2702-fe0f.png'>
                      <div>
                        <div class='big-title'>Recent Background Remover</div>
                        <div class='subtitle'>Cut out subjects. Replace backgrounds. Shine ✨</div>
                      </div>
                      <div style='flex:1'></div>
                      <div class='pill'>rembg + Gradio</div>
                    </div>
                    """
                )

                with gr.Tabs():
                    with gr.TabItem("Image"):
                        with gr.Row():
                            with gr.Column():
                                in_image = gr.Image(type="pil", label="Input Image")
                                bg_image = gr.Image(type="pil", label="Background Image (optional)")
                            with gr.Column():
                                mode = gr.Radio(["transparent", "color", "image", "blur"], value="transparent", label="Background Mode")
                                color_hex = gr.ColorPicker(value="#FFFFFF", label="Fill Color")
                                blur = gr.Slider(0, 50, 8, step=1, label="Blur Radius (for blur mode)")
                                feather = gr.Slider(0, 20, 1, step=1, label="Edge Feather")
                                denoise = gr.Slider(0, 7, 0, step=1, label="Denoise Mask (median)")
                                model = gr.Dropdown(["u2net", "u2netp", "u2net_human_seg", "isnet-general-use"], value="u2net", label="Model")
                                run_btn = gr.Button("Remove Background", variant="primary")
                        out_image = gr.Image(type="pil", label="Output", interactive=False)

                        run_btn.click(
                            fn=ui_process_image,
                            inputs=[in_image, mode, color_hex, blur, feather, denoise, model, bg_image],
                            outputs=[out_image],
                        )

                    with gr.TabItem("Batch"):
                        batch_images = gr.Gallery(label="Input Images")
                        batch_upload = gr.Files(file_types=["image"], label="Upload multiple images")
                        with gr.Row():
                            b_mode = gr.Radio(["transparent", "color", "image", "blur"], value="transparent", label="Background Mode")
                            b_color_hex = gr.ColorPicker(value="#FFFFFF", label="Fill Color")
                            b_blur = gr.Slider(0, 50, 8, step=1, label="Blur Radius")
                            b_feather = gr.Slider(0, 20, 1, step=1, label="Edge Feather")
                            b_denoise = gr.Slider(0, 7, 0, step=1, label="Denoise Mask")
                            b_model = gr.Dropdown(["u2net", "u2netp", "u2net_human_seg", "isnet-general-use"], value="u2net", label="Model")
                        b_bg_image = gr.Image(type="pil", label="Background Image (optional)")
                        b_run = gr.Button("Process Batch", variant="primary")
                        b_out = gr.Gallery(label="Results")

                        def _files_to_images(files):
                            ims = []
                            for f in files or []:
                                try:
                                    ims.append(Image.open(f.name))
                                except Exception:
                                    pass
                            return ims

                        batch_upload.change(_files_to_images, inputs=batch_upload, outputs=batch_images)
                        b_run.click(ui_batch_images, inputs=[batch_upload, b_mode, b_color_hex, b_blur, b_feather, b_denoise, b_model, b_bg_image], outputs=b_out)

                    with gr.TabItem("Video (beta)"):
                        in_vid = gr.Video(label="Input MP4")
                        with gr.Row():
                            v_mode = gr.Radio(["color", "image", "blur"], value="color", label="Background Mode")
                            v_color_hex = gr.ColorPicker(value="#FFFFFF", label="Fill Color")
                            v_blur = gr.Slider(0, 50, 12, step=1, label="Blur Radius")
                            v_feather = gr.Slider(0, 20, 2, step=1, label="Edge Feather")
                            v_denoise = gr.Slider(0, 7, 1, step=1, label="Denoise Mask")
                            v_model = gr.Dropdown(["u2net", "u2netp", "u2net_human_seg", "isnet-general-use"], value="u2net", label="Model")
                        v_bg_image = gr.Image(type="pil", label="Background Image (optional)")
                        v_run = gr.Button("Process Video", variant="primary")
                        v_out = gr.Video(label="Output")
                        v_meta = gr.Markdown()

                        v_run.click(ui_process_video, inputs=[in_vid, v_mode, v_color_hex, v_blur, v_feather, v_denoise, v_model, v_bg_image], outputs=[v_out, v_meta])

                    with gr.TabItem("Mask"):
                        m_image = gr.Image(type="pil", label="Input Image")
                        m_model = gr.Dropdown(["u2net", "u2netp", "u2net_human_seg", "isnet-general-use"], value="u2net", label="Model")
                        m_btn = gr.Button("Preview Mask", variant="secondary")
                        m_out = gr.Image(type="pil", label="Mask (L)")
                        m_btn.click(ui_mask_preview, inputs=[m_image, m_model], outputs=[m_out])

        gr.Markdown("""
        ---
        <div class='footer-note'>Tip: For portraits, try model <code>u2net_human_seg</code>. For general objects, start with <code>u2net</code>.</div>
        """)

    host = os.getenv("APP_HOST", "127.0.0.1")
    port = int(os.getenv("APP_PORT", "7860"))
    inbrowser = os.getenv("APP_BROWSER", "0").lower() in ("1", "true", "yes")
    share = os.getenv("APP_SHARE", "0").lower() in ("1", "true", "yes")

    demo.queue(max_size=32).launch(
        server_name=host,
        server_port=port,
        inbrowser=inbrowser,
        share=share,
        show_error=True,
    )
