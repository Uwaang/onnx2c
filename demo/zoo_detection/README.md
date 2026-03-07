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

## Real Image Demo

The BusyBox demo runner now expects a `640x640` binary PPM (`P6`) image and
scales RGB bytes to `float32` in the `0..1` range before calling `entry(...)`.
Class IDs are decoded using [coco80_labels.h](/D:/dev/onnx2c/demo/zoo_detection/coco80_labels.h).

Prepare a PPM from a regular image:

```powershell
python .\demo\zoo_detection\prepare_ppm.py .\demo\zoo_resnet\sample_dog.jpg .\demo\zoo_detection\sample_dog_640.ppm
```

This also writes a sidecar JSON file with the resize and padding metadata needed
to map detections back to the original image coordinates.

Run the BusyBox demo against that image:

```powershell
docker build -f .\Dockerfile.busybox.yolov6n -t onnx2c-yolov6n-busybox .
docker run --rm -v "${PWD}\demo\zoo_detection:/data:ro" onnx2c-yolov6n-busybox /data/sample_dog_640.ppm 0.25
```

Notes:

- `prepare_ppm.py` supports both `--mode direct` and `--mode letterbox`.
- The current direct path is a simple resize to `640x640`.
- The letterbox path preserves aspect ratio and pads with `114`.

## Original Coordinate Visualization

Use [run_sample_suite.py](/D:/dev/onnx2c/demo/zoo_detection/run_sample_suite.py) to:

1. download or reuse sample images
2. prepare direct and letterbox PPM inputs
3. run the BusyBox detector
4. map detection boxes back to the original image coordinates
5. save annotated original-resolution PNGs under `demo/zoo_detection/samples/`

Example:

```powershell
python .\demo\zoo_detection\run_sample_suite.py --samples dog bus zidane hub_dog messi deeplab
```

## Sample Comparison

Six images were checked with the BusyBox runner at score threshold `0.25`.

| Image | Direct resize | Letterbox |
| --- | --- | --- |
| `sample_dog.jpg` | `dog` `0.806` | `dog` `0.712`, extra `cat` false positive |
| `bus.jpg` | 3 `person` + 1 `bus` | 1 `bus` + 3 `person` |
| `zidane.jpg` | 2 `person` | 2 `person` |
| `hub dog.jpg` | `dog` `0.806` | `dog` `0.712`, extra `cat` false positive |
| `messi5.jpg` | `sports ball` first, then `person` | `person` first, then `sports ball` |
| `deeplab1.png` | `person` + `sheep` detections | `person` + `sheep` detections |

Practical takeaway:

- For `sample_dog.jpg`, direct resize scored better.
- For `bus.jpg`, letterbox produced the cleaner ordering because `bus` became the top detection.
- For `zidane.jpg`, both worked and letterbox slightly increased person scores.
- For `messi5.jpg`, letterbox improved ordering by moving `person` ahead of `sports ball`.
- For `deeplab1.png`, both worked with only minor score differences.
- There is still no clear universal winner from these six samples alone.
