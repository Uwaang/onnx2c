#!/bin/sh
# Run test_fast_kernels.py on an emulated Cortex-M4 microcontroller.
# Usage: test_fast_kernels.sh [path to onnx2c] [options to test_fast_kernels.py]
# Needs arm-none-eabi-gcc with newlib, qemu-system-arm and the ONNX Python package.
#
# This checks that the results are correct. Speed on real hardware can not be measured with an emulator.
set -e
dir=$(cd "$(dirname "$0")" && pwd)
export CC=arm-none-eabi-gcc
export CFLAGS="${OPT:--O2} -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 -ffp-contract=off \
 -nostartfiles -Wl,-z,noexecstack --specs=rdimon.specs -T $dir/mps2.ld $dir/startup.c"
export RUN="timeout 60 qemu-system-arm -M mps2-an386 -display none -monitor none -serial null -semihosting -kernel"
exec python3 "$dir/../test_fast_kernels.py" "$@"
