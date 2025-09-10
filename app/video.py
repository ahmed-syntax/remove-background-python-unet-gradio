from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from .processor import RemoveOptions, remove_background_image


def _np_to_pil(frame: np.ndarray) -> Image.Image:
    # BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _pil_to_np(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB")
    arr = np.array(rgb)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return bgr


def process_video(
    input_path: str,
    output_path: str,
    opts: Optional[RemoveOptions] = None,
    background_image: Optional[Image.Image] = None,
    progress: Optional[callable] = None,
) -> Tuple[str, dict]:
    opts = opts or RemoveOptions()
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    if not out.isOpened():
        raise RuntimeError(f"Failed to open writer: {output_path}")

    pbar = tqdm(total=total, unit="f", disable=progress is not None)
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pil = _np_to_pil(frame)
            cut = remove_background_image(pil, opts=opts, background_image=background_image)
            out.write(_pil_to_np(cut))
            idx += 1
            pbar.update(1)
            if progress:
                progress(min(1.0, idx / max(1, total)))
    finally:
        pbar.close()
        cap.release()
        out.release()

    meta = {"fps": fps, "width": w, "height": h, "frames": idx}
    return output_path, meta

