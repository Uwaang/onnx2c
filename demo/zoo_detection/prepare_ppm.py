from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def direct_resize(image: Image.Image, size: int) -> tuple[Image.Image, dict]:
    src_w, src_h = image.size
    return image.resize((size, size), Image.Resampling.BILINEAR), {
        "mode": "direct",
        "input_width": src_w,
        "input_height": src_h,
        "output_size": size,
        "resize_width": size,
        "resize_height": size,
        "scale_x": size / src_w,
        "scale_y": size / src_h,
        "pad_x": 0,
        "pad_y": 0,
        "pad_value": None,
    }


def letterbox_resize(image: Image.Image, size: int, pad_value: int) -> tuple[Image.Image, dict]:
    src_w, src_h = image.size
    scale = min(size / src_w, size / src_h)
    resized_w = max(1, round(src_w * scale))
    resized_h = max(1, round(src_h * scale))
    resized = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (size, size), (pad_value, pad_value, pad_value))
    offset_x = (size - resized_w) // 2
    offset_y = (size - resized_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas, {
        "mode": "letterbox",
        "input_width": src_w,
        "input_height": src_h,
        "output_size": size,
        "resize_width": resized_w,
        "resize_height": resized_h,
        "scale": scale,
        "pad_x": offset_x,
        "pad_y": offset_y,
        "pad_value": pad_value,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an image to a 640x640 RGB PPM for the YOLOv6N demo."
    )
    parser.add_argument("input", type=Path, help="Input image path (jpg/png/etc.)")
    parser.add_argument("output", type=Path, help="Output PPM path")
    parser.add_argument(
        "--size",
        type=int,
        default=640,
        help="Target square size in pixels (default: 640)",
    )
    parser.add_argument(
        "--mode",
        choices=("direct", "letterbox"),
        default="letterbox",
        help="Resize mode (default: letterbox)",
    )
    parser.add_argument(
        "--pad-value",
        type=int,
        default=114,
        help="Letterbox padding value in 0..255 (default: 114)",
    )
    parser.add_argument(
        "--metadata-out",
        type=Path,
        default=None,
        help="Optional metadata JSON output path (defaults to <output>.json)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image = Image.open(args.input).convert("RGB")
    if args.mode == "direct":
        output, metadata = direct_resize(image, args.size)
    else:
        output, metadata = letterbox_resize(image, args.size, args.pad_value)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.save(args.output, format="PPM")
    metadata_path = args.metadata_out or args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"Wrote {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
