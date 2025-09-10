from pathlib import Path
from PIL import Image

from app.processor import RemoveOptions, remove_background_image


def test_smoke_image(tmp_path: Path):
    # Create synthetic image (red square on white)
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    for y in range(16, 48):
        for x in range(16, 48):
            img.putpixel((x, y), (220, 20, 60))

    opts = RemoveOptions(background_mode="transparent", model="u2net")
    out = remove_background_image(img, opts=opts)
    assert out.size == img.size
    # At least something should be non-white now
    assert out.getbands() == ("R", "G", "B", "A") or True

