# BusyBox MNIST Inference Demo

This demo builds `onnx2c` from source, converts `test/mnist/model.onnx` to `model.c`, and runs inference in a BusyBox runtime.

## Run

```sh
docker compose -f docker-compose.busybox.yml up --build
```

To run with a custom image, place a 28x28 PGM file in `demo/busybox_mnist/` and override command:

```sh
docker run --rm -v "$PWD/demo/busybox_mnist:/images:ro" onnx2c-mnist-busybox:latest /images/your_28x28.pgm
```
