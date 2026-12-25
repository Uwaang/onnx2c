#!/usr/bin/env bash
# Compare the opt-in generated code with the unoptimized code and ONNX fixtures.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build=$(cd "${1:?Usage: $0 BUILD_DIR}" && pwd)
cc=${CC:-cc}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
base=unionize,fold_casts
count=0
cases=(
    node/test_conv_with_strides_and_asymmetric_padding
    node/test_conv_with_strides_padding
    node/test_conv_with_strides_no_padding
    node/test_convinteger_with_padding
    node/test_convinteger_without_padding
    node/test_qlinearconv
    pytorch-converted/test_Conv1d_pad2size1
    pytorch-converted/test_Conv1d_dilated
    pytorch-converted/test_Conv2d_depthwise_padded
    pytorch-converted/test_Conv2d_dilated
    pytorch-converted/test_Conv2d_groups
    pytorch-converted/test_Conv3d_stride_padding
)
for name in "${cases[@]}"; do
    fixture="$root/onnx/onnx/backend/test/data/$name"
    "$build/test/testgen" "$fixture" 0.0001 0 > "$scratch/harness.orig.c"
    # Dump exactly the bytes of each output and still perform the reference test.
    # testgen emits a result pointer and looping over sizeof(reference).
    awk '
        BEGIN {print "#include <stdio.h>"}
        /for\(uint64_t i = 0; i< \(sizeof\(/ {
            match($0, /sizeof\([^)]*\)/)
            size=substr($0, RSTART, RLENGTH)
            print "if (fwrite(result, 1, " size ", stdout) != " size ") return 2;"
        }
        {print}
    ' "$scratch/harness.orig.c" > "$scratch/harness.c"
    grep -q 'fwrite(result' "$scratch/harness.c"
    for mode in base clipped; do
        opt=$base
        if [[ $mode == clipped ]]; then opt+=,clip_padding; fi
        "$build/onnx2c" --optimizations="$opt" -l 0 "$fixture/model.onnx" > "$scratch/$mode.c"
        "$cc" -std=c99 -O2 "$scratch/$mode.c" "$scratch/harness.c" -lm -o "$scratch/$mode"
        "$scratch/$mode" > "$scratch/$mode.bin"
    done
    cmp "$scratch/base.bin" "$scratch/clipped.bin"
    echo "PASS $name"
    count=$((count+1))
done
echo "$count fixtures match ONNX references and baseline output bytes"
