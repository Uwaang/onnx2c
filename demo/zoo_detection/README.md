# YOLOv6 End-to-End Export Notes

This directory is for reproducible object-detection export experiments.
Large model files are ignored by `.gitignore`.

## Target

- Model: `YOLOv6-N`
- Export mode: `ONNX Runtime end-to-end`
- Command intent: generate an ONNX model with `NonMaxSuppression`

## Upstream

- Repo: `https://github.com/meituan/YOLOv6`
- Export script: `deploy/ONNX/export_onnx.py`
- Relevant flags: `--end2end --ort`

## Local Environment Used

- Python `3.11`
- PyTorch `2.10.0+cpu`

## Reproduction

1. Clone YOLOv6 somewhere outside this repo.
2. Create a virtual environment.
3. Install the packages needed for export:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip setuptools<81 wheel
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install numpy opencv-python PyYAML scipy tqdm addict onnx onnxscript requests
```

4. Download weights:

```powershell
Invoke-WebRequest -Uri "https://github.com/meituan/YOLOv6/releases/download/0.4.0/yolov6n.pt" -OutFile yolov6n.pt
```

5. Apply these compatibility patches to upstream YOLOv6:

- In `yolov6/utils/checkpoint.py`, change all `torch.load(...)` calls to `torch.load(..., weights_only=False)`.
- In `deploy/ONNX/export_onnx.py`, change the `torch.onnx.export(...)` call to include `dynamo=False`.

6. Run export:

```powershell
.venv\Scripts\python deploy/ONNX/export_onnx.py --weights yolov6n.pt --img-size 640 640 --batch-size 1 --device cpu --end2end --ort
```

## Model Outputs

The exported `yolov6n.onnx` produces:

- `num_dets`
- `det_boxes`
- `det_scores`
- `det_classes`

## onnx2c Status

The end-to-end `YOLOv6-N` export now converts with the local `onnx2c` tree after
adding support/fixes for:

- `NonMaxSuppression`
- `Tile`
- `TopK`
- `Cast` to `INT64`
- selected constant-folding paths used by dynamic-shape helper subgraphs
- limited constant-condition `If` lowering
- `Reduce` codegen stability fixes

## Verification

Verified locally in three steps:

1. `onnx2c yolov6n.onnx > yolov6n.c`
2. compile generated C with [runner_yolov6n.c](/D:/dev/onnx2c/demo/zoo_detection/runner_yolov6n.c)
3. run a BusyBox image containing the static binary

The current BusyBox zero-input smoke test prints:

```text
num_dets=100
#0 class=0 score=0.015392 box=[0.152994 0.000093 21.168150 12.129285]
```
