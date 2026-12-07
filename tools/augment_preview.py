"""Generate a before/after augmentation preview grid.

This visualises the transforms used by the YOLO training script. It does not
require the training dataset.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "aug_preview" / "aug_grid.png"
FONT_CANDIDATES = [
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def hsv_jitter(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + 8) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.35, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 0.72, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def horizontal_flip(img: np.ndarray) -> np.ndarray:
    return cv2.flip(img, 1)


def rotate_scale(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), 12, 1.12)
    return cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


def perspective(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32(
        [[w * 0.06, h * 0.02], [w * 0.94, 0], [w, h], [0, h * 0.96]]
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE
    )


def low_light(img: np.ndarray) -> np.ndarray:
    out = (img.astype(np.float32) / 255.0) ** 1.8 * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def blur_noise(img: np.ndarray) -> np.ndarray:
    out = cv2.GaussianBlur(img, (5, 5), 0)
    noise = np.random.normal(0, 8, out.shape).astype(np.int16)
    return np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def jpeg_compress(img: np.ndarray) -> np.ndarray:
    ok, buf = cv2.imencode(
        ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 25]
    )
    if not ok:
        return img
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main() -> int:
    src = ROOT / "data" / "scene_open.png"
    if not src.exists():
        src = ROOT / "data" / "portrait.jpg"
    img = cv2.imread(str(src))
    if img is None:
        print("no source image")
        return 1

    img = cv2.resize(img, (640, 480))
    variants = [
        ("原图", img),
        ("HSV 抖动", hsv_jitter(img)),
        ("水平翻转", horizontal_flip(img)),
        ("旋转 + 缩放", rotate_scale(img)),
        ("透视变换", perspective(img)),
        ("低照度", low_light(img)),
        ("模糊 + 噪声", blur_noise(img)),
        ("JPEG 压缩", jpeg_compress(img)),
    ]

    tile_w, tile_h, header = 320, 240, 28
    grid = np.zeros((2 * (tile_h + header), 4 * tile_w, 3), dtype=np.uint8)
    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), "")
    try:
        font = ImageFont.truetype(font_path, 18) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    for i, (label, variant) in enumerate(variants):
        r, c = divmod(i, 4)
        tile = cv2.resize(variant, (tile_w, tile_h))
        y0 = r * (tile_h + header)
        x0 = c * tile_w
        grid[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

        pil = Image.fromarray(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        draw.text((x0 + 8, y0 + tile_h + 4), label, font=font, fill=(235, 240, 245))
        grid = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        # Thin separator.
        cv2.rectangle(
            grid,
            (x0, y0 + tile_h),
            (x0 + tile_w, y0 + tile_h + header),
            (18, 24, 32),
            1,
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), grid)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
