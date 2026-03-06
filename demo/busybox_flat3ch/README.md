# BusyBox Flat-UChar 3-Channel Demo

This demo uses `test/simple_networks/conv_3ch.onnx` and a minimal runner that reads a flat `uint8` binary input.

Input format:
- exactly 75 bytes (`5*5*3`)
- HWC order
- no header, raw bytes only

Run:

```sh
docker compose -f docker-compose.busybox.flat3ch.yml up --build
```

Use your own input:

```sh
docker run --rm -v "$PWD/demo/busybox_flat3ch:/inputs:ro" onnx2c-flat3ch-busybox:latest /inputs/your_flat.bin
```
