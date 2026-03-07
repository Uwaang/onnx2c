from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image, ImageDraw
from requests import RequestException


ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = ROOT / "demo" / "zoo_detection"
SAMPLES_DIR = DEMO_DIR / "samples"
IMAGE_TAG = "onnx2c-yolov6n-busybox"
DEFAULT_THRESHOLD = 0.25

SAMPLE_SOURCES = {
    "dog": ROOT / "demo" / "zoo_resnet" / "sample_dog.jpg",
    "bus": "https://ultralytics.com/images/bus.jpg",
    "zidane": "https://ultralytics.com/images/zidane.jpg",
    "hub_dog": "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
    "messi": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/messi5.jpg",
    "deeplab": "https://raw.githubusercontent.com/pytorch/hub/master/images/deeplab1.png",
}

DETECTION_RE = re.compile(
    r"#(?P<index>\d+) class=(?P<class_id>-?\d+) \((?P<label>[^)]+)\) "
    r"score=(?P<score>[0-9.]+) box=\[(?P<x1>-?[0-9.]+) (?P<y1>-?[0-9.]+) "
    r"(?P<x2>-?[0-9.]+) (?P<y2>-?[0-9.]+)\]"
)


@dataclass
class Detection:
    index: int
    class_id: int
    label: str
    score: float
    box: tuple[float, float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the YOLOv6N BusyBox demo on a sample set and save annotated outputs."
    )
    parser.add_argument(
        "--samples",
        nargs="*",
        default=list(SAMPLE_SOURCES.keys()),
        help="Sample names to run",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        choices=("direct", "letterbox"),
        default=("direct", "letterbox"),
        help="Preprocessing modes to compare",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Score threshold (default: {DEFAULT_THRESHOLD})",
    )
    return parser.parse_args()


def ensure_sample(name: str) -> Path:
    source = SAMPLE_SOURCES[name]
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    if isinstance(source, Path):
        return source

    target = SAMPLES_DIR / f"{name}.jpg"
    if not target.exists():
        response = requests.get(source, timeout=30)
        response.raise_for_status()
        target.write_bytes(response.content)
    return target


def prepare_ppm(sample_name: str, image_path: Path, mode: str) -> tuple[Path, Path]:
    ppm_path = SAMPLES_DIR / f"{sample_name}_{mode}.ppm"
    metadata_path = SAMPLES_DIR / f"{sample_name}_{mode}.json"
    cmd = [
        "python",
        str(DEMO_DIR / "prepare_ppm.py"),
        "--mode",
        mode,
        "--metadata-out",
        str(metadata_path),
        str(image_path),
        str(ppm_path),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    return ppm_path, metadata_path


def run_detector(ppm_path: Path, threshold: float) -> list[Detection]:
    docker_path = f"/data/samples/{ppm_path.name}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{DEMO_DIR}:/data:ro",
        IMAGE_TAG,
        docker_path,
        str(threshold),
    ]
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    detections: list[Detection] = []
    for line in result.stdout.splitlines():
        match = DETECTION_RE.match(line.strip())
        if not match:
            continue
        detections.append(
            Detection(
                index=int(match.group("index")),
                class_id=int(match.group("class_id")),
                label=match.group("label"),
                score=float(match.group("score")),
                box=(
                    float(match.group("x1")),
                    float(match.group("y1")),
                    float(match.group("x2")),
                    float(match.group("y2")),
                ),
            )
        )
    return detections


def remap_box(box: tuple[float, float, float, float], metadata: dict) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    src_w = metadata["input_width"]
    src_h = metadata["input_height"]

    if metadata["mode"] == "direct":
        scale_x = src_w / metadata["output_size"]
        scale_y = src_h / metadata["output_size"]
        mapped = (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)
    else:
        scale = metadata["scale"]
        pad_x = metadata["pad_x"]
        pad_y = metadata["pad_y"]
        mapped = (
            (x1 - pad_x) / scale,
            (y1 - pad_y) / scale,
            (x2 - pad_x) / scale,
            (y2 - pad_y) / scale,
        )

    return (
        max(0.0, min(mapped[0], src_w - 1)),
        max(0.0, min(mapped[1], src_h - 1)),
        max(0.0, min(mapped[2], src_w - 1)),
        max(0.0, min(mapped[3], src_h - 1)),
    )


def annotate_image(
    image_path: Path,
    detections: list[Detection],
    metadata: dict,
    output_path: Path,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for detection in detections:
        x1, y1, x2, y2 = remap_box(detection.box, metadata)
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=4)
        label = f"{detection.label} {detection.score:.3f}"
        label_y = max(0, y1 - 24)
        draw.rectangle((x1, label_y, min(image.width, x1 + 220), y1), fill=(255, 0, 0))
        draw.text((x1 + 6, label_y + 4), label, fill=(255, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def main() -> int:
    args = parse_args()
    summary_lines = ["| Sample | Mode | Top detections |", "| --- | --- | --- |"]

    for sample_name in args.samples:
        try:
            image_path = ensure_sample(sample_name)
        except RequestException as exc:
            print(f"Skipping {sample_name}: download failed: {exc}")
            continue
        for mode in args.modes:
            ppm_path, metadata_path = prepare_ppm(sample_name, image_path, mode)
            detections = run_detector(ppm_path, args.threshold)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            output_path = SAMPLES_DIR / f"{sample_name}_{mode}_orig_det.png"
            annotate_image(image_path, detections, metadata, output_path)
            top = ", ".join(f"{d.label} {d.score:.3f}" for d in detections[:4]) or "none"
            summary_lines.append(f"| `{sample_name}` | `{mode}` | {top} |")
            print(f"{sample_name}/{mode}: {top}")
            print(f"  annotated: {output_path}")

    summary_path = SAMPLES_DIR / "comparison_summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
