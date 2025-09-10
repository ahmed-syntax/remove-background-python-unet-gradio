from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Any, Dict

import numpy as np
from PIL import Image, ImageFilter


_rembg_import_error: Optional[Exception] = None
try:
    from rembg import remove  # type: ignore
    try:
        from rembg import new_session  # type: ignore
    except Exception:  # new_session may not exist on older rembg
        new_session = None  # type: ignore
except ImportError as e:  # pragma: no cover - allow import without rembg for IDEs
    _rembg_import_error = e
    remove = None  # type: ignore
    new_session = None  # type: ignore
except Exception as e:  # pragma: no cover
    # Surface non-ImportError issues to help debugging
    _rembg_import_error = e
    remove = None  # type: ignore
    new_session = None  # type: ignore


ModelName = str


@dataclass
class RemoveOptions:
    background_mode: str = "transparent"  # transparent | color | image | blur
    color: Tuple[int, int, int] = (255, 255, 255)
    blur_radius: int = 0
    feather_radius: int = 1
    denoise_radius: int = 0
    model: ModelName = "u2net"  # u2net | u2netp | u2net_human_seg | isnet-general-use


def _ensure_rgba(img: Image.Image) -> Image.Image:
    if img.mode != "RGBA":
        return img.convert("RGBA")
    return img


def _apply_postprocess(alpha: Image.Image, opts: RemoveOptions) -> Image.Image:
    a = alpha
    if opts.denoise_radius > 0:
        a = a.filter(ImageFilter.MedianFilter(size=max(3, opts.denoise_radius | 1)))
    if opts.feather_radius > 0:
        a = a.filter(ImageFilter.GaussianBlur(radius=opts.feather_radius))
    return a


def _compose_background(fg_rgba: Image.Image, alpha: Image.Image, opts: RemoveOptions, bg_image: Optional[Image.Image]) -> Image.Image:
    fg = fg_rgba.copy()
    fg.putalpha(alpha)

    if opts.background_mode == "transparent":
        return fg

    w, h = fg.size

    if opts.background_mode == "color":
        bg = Image.new("RGBA", (w, h), opts.color + (255,))
    elif opts.background_mode == "blur":
        bg = _ensure_rgba(fg_rgba).filter(ImageFilter.GaussianBlur(radius=max(1, opts.blur_radius)))
        bg.putalpha(255)
    elif opts.background_mode == "image" and bg_image is not None:
        bg = _ensure_rgba(bg_image)
        bg = bg.resize((w, h), Image.LANCZOS)
        bg.putalpha(255)
    else:
        bg = Image.new("RGBA", (w, h), (255, 255, 255, 255))

    comp = Image.alpha_composite(bg, fg)
    return comp


def _get_session(model_name: ModelName) -> Any:
    if new_session is None:
        return None
    try:
        return new_session(model_name)
    except Exception:
        return None


def remove_background_image(
    image: Image.Image,
    opts: Optional[RemoveOptions] = None,
    background_image: Optional[Image.Image] = None,
) -> Image.Image:
    if remove is None:
        msg = "rembg is not installed. Run: python -m pip install -r recent/requirements.txt"
        if _rembg_import_error is not None:
            msg += f"\nDetails: {_rembg_import_error}"
        raise RuntimeError(msg)

    opts = opts or RemoveOptions()

    session = _get_session(opts.model)
    img_rgba = _ensure_rgba(image)

    # rembg returns RGBA by default; we extract the alpha
    arr = np.array(img_rgba)
    kwargs: Dict[str, Any] = {}
    if session is not None:
        kwargs["session"] = session
    try:
        out = remove(arr, only_mask=False, bgcolor=None, **kwargs)
    except TypeError:
        # Older rembg without only_mask/bgcolor params
        out = remove(arr, **kwargs)
    out_img = Image.fromarray(out)
    alpha = out_img.split()[-1]

    alpha = _apply_postprocess(alpha, opts)

    composed = _compose_background(img_rgba, alpha, opts, background_image)
    return composed


def cutout_mask(image: Image.Image, model: ModelName = "u2net") -> Image.Image:
    if remove is None:
        msg = "rembg is not installed. Run: python -m pip install -r recent/requirements.txt"
        if _rembg_import_error is not None:
            msg += f"\nDetails: {_rembg_import_error}"
        raise RuntimeError(msg)
    session = _get_session(model)
    img_rgba = _ensure_rgba(image)
    arr = np.array(img_rgba)
    kwargs: Dict[str, Any] = {}
    if session is not None:
        kwargs["session"] = session
    try:
        out = remove(arr, only_mask=True, **kwargs)
    except TypeError:
        # Older rembg returns RGBA; derive mask from alpha
        rgba = remove(arr, **kwargs)
        out_img = Image.fromarray(rgba)
        return out_img.split()[-1].convert("L")
    mask = Image.fromarray(out).convert("L")
    return mask
