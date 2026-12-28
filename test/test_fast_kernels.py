#!/usr/bin/env python3
"""Compare the optimized Conv, MatMul and Gemm kernels against the reference loops.

Creates random models, and checks that each optimization pass gives the same result as the
unoptimized code: exactly for all but the Winograd kernels.
Requires the ONNX and NumPy Python packages. The compiler and its options, and an emulator
to run the binaries with, can be given in the environment variables CC, CFLAGS and RUN.
"""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CTYPES = {np.dtype("float32"): "float", np.dtype("float64"): "double", np.dtype("int8"): "int8_t",
          np.dtype("uint8"): "uint8_t", np.dtype("int32"): "int32_t"}
BASE = "unionize,fold_casts"


def make_model(nodes, inputs, outputs, constants):
    def info(name, a):
        return helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(np.dtype(a[0])), a[1])
    graph = helper.make_graph(nodes, "fast-kernels", [info(n, (a.dtype, a.shape)) for n, a in inputs.items()],
                              [info(n, a) for n, a in outputs.items()],
                              [numpy_helper.from_array(np.asarray(a), n) for n, a in constants.items()])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)


def run(tool, tmp, model, inputs, outputs, passes, cflags, extra_args=()):
    """Generate, compile and run the model. Return its C source and outputs."""
    onnx.save(model, tmp / "model.onnx")
    source = subprocess.run([str(tool), "-l", "0", "-p", passes, *extra_args, "model.onnx"],
                            cwd=tmp, stdout=subprocess.PIPE, text=True, check=True).stdout
    (tmp / "model.c").write_text(source)

    def dims(shape):
        return "".join(f"[{d}]" for d in shape)
    args = [f"const {CTYPES[a.dtype]} {n}{dims(a.shape)}" for n, a in inputs.items()]
    args += [f"{CTYPES[np.dtype(t)]} {n}{dims(s)}" for n, (t, s) in outputs.items()]
    names = list(inputs) + list(outputs)
    main = "#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\n"
    main += "void entry(" + ", ".join(args) + ");\n"
    main += "".join(f"static {a.removeprefix('const ')};\n" for a in args)
    main += 'int main(void) {\n\tFILE* f = fopen("in.bin", "rb");\n\tif (!f) return 1;\n'
    main += "".join(f"\tif (fread({n}, sizeof {n}, 1, f) != 1) return 1;\n" for n in inputs)
    main += "".join(f"\tmemset({n}, 0x55, sizeof {n});\n" for n in outputs)
    # run twice, to see that nothing is left over from the previous run
    main += f"\tfclose(f);\n\tentry({', '.join(names)});\n\tentry({', '.join(names)});\n"
    main += '\tf = fopen("out.bin", "wb");\n\tif (!f) return 1;\n'
    main += "".join(f"\tif (fwrite({n}, sizeof {n}, 1, f) != 1) return 1;\n" for n in outputs)
    main += "\treturn fclose(f);\n}\n"
    (tmp / "main.c").write_text(main)
    (tmp / "in.bin").write_bytes(b"".join(a.tobytes() for a in inputs.values()))
    objects = ["weights.S"] if "--weights-bin=weights" in extra_args else []
    subprocess.run([*shlex.split(os.environ.get("CC", "cc")), *cflags, "model.c", "main.c", *objects,
                    "-lm", "-o", "test"], cwd=tmp, check=True)
    subprocess.run([*shlex.split(os.environ.get("RUN", "")), "./test"], cwd=tmp, check=True)
    data, result, offset = (tmp / "out.bin").read_bytes(), [], 0
    for dtype, shape in outputs.values():
        a = np.frombuffer(data, dtype, int(np.prod(shape)), offset).reshape(shape)
        offset += a.nbytes
        result.append(a)
    return source, result


def random_conv(rng, kind):
    """Return model, inputs, outputs. Shapes are picked to hit the edge cases of the kernels:
    incomplete panels and vectors, more weights than fit the packing buffer, kernels partly or
    fully in the padding..."""
    nd = int(rng.choice([1, 2, 2, 2, 3])) if kind == "Conv" else 2
    group = int(rng.choice([1, 1, 1, 2, 3])) if kind != "ConvInteger" else 1
    gi, go = int(rng.integers(1, 12)), int(rng.integers(1, 11))
    if rng.random() < .2:
        gi = int(rng.integers(30, 70))
    if kind != "ConvInteger" and rng.random() < .2:
        group, gi, go = int(rng.integers(2, 9)), 1, int(rng.integers(1, 3))  # depthwise
    winograd = kind == "Conv" and rng.random() < .4
    if winograd:
        nd, group, go = 2, 1, max(go, 2)
    kernel = [3] * nd if winograd else rng.integers(1, 6, nd).tolist()
    strides = [1] * nd if winograd else rng.integers(1, 4, nd).tolist()
    dilations = [1] * nd if winograd or kind == "ConvInteger" else rng.integers(1, 3, nd).tolist()
    pads = rng.integers(0, 4, 2 * nd).tolist()
    span = [(k - 1) * d + 1 for k, d in zip(kernel, dilations)]
    hi = 8 if nd == 3 else 30
    size = [int(max(1, s - pads[i] - pads[i + nd]) + rng.integers(0, hi)) for i, s in enumerate(span)]
    out = [(size[i] + pads[i] + pads[i + nd] - span[i]) // strides[i] + 1 for i in range(nd)]
    batch = int(rng.integers(1, 3))
    attributes = dict(kernel_shape=kernel, strides=strides, dilations=dilations, pads=pads, group=group)
    x_shape, w_shape = (batch, gi * group, *size), (go * group, gi, *kernel)
    y_shape = (batch, go * group, *out)
    bias = rng.random() < .7
    if kind == "Conv":
        dtype = np.float32 if rng.random() < .9 else np.float64
        constants = {"w": rng.standard_normal(w_shape).astype(dtype)}
        if bias:
            constants["bias"] = rng.standard_normal(go * group).astype(dtype)
        inputs, outputs = {"x": rng.standard_normal(x_shape).astype(dtype)}, {"y": (dtype, y_shape)}
        if rng.random() < .15:  # weights not known at compile time
            inputs["w"] = constants.pop("w")
        node_inputs = ["x", "w"] + ["bias"] * bias
    else:
        xt, wt = rng.choice([np.int8, np.uint8]), rng.choice([np.int8, np.int8, np.int8, np.int8, np.uint8])
        yt = rng.choice([np.int8, np.uint8])

        def full_range(t, shape):
            return rng.integers(np.iinfo(t).min, np.iinfo(t).max + 1, shape).astype(t)
        inputs = {"x": full_range(xt, x_shape)}
        constants = {"w": full_range(wt, w_shape), "xz": full_range(xt, ())}
        channels = (go * group,) if kind == "QLinearConv" and rng.random() < .5 else ()
        constants["wz"] = np.zeros(channels, wt) if wt == np.int8 else full_range(wt, channels)
        if kind == "ConvInteger":
            node_inputs, outputs = ["x", "w", "xz", "wz"], {"y": (np.int32, y_shape)}
        else:
            scale = 60 / (75 * 75 * np.sqrt(np.prod(w_shape[1:])))
            constants |= {"xs": np.float32(.02), "ws": (rng.uniform(.3, 1.5, channels) * scale).astype(np.float32),
                          "ys": np.float32(.02), "yz": full_range(yt, ())}
            if bias:
                constants["bias"] = rng.integers(-9999, 9999, go * group).astype(np.int32)
            node_inputs = ["x", "xs", "xz", "w", "ws", "wz", "ys", "yz"] + ["bias"] * bias
            outputs = {"y": (yt, y_shape)}
    node = helper.make_node(kind, node_inputs, ["y"], name="conv", **attributes)
    return make_model([node], inputs, outputs, constants), inputs, outputs


def random_matmul(rng, kind):
    i, k, j = (int(rng.integers(1, 40)) for _ in range(3))
    if rng.random() < .2:
        k = int(rng.integers(250, 600))
    f32 = np.float32
    if kind == "Gemm":
        ta, tb = int(rng.integers(2)), int(rng.integers(2))
        a = rng.standard_normal((k, i) if ta else (i, k)).astype(f32)
        b = rng.standard_normal((j, k) if tb else (k, j)).astype(f32)
        c = rng.standard_normal([(i, j), (1, j), (j,), (i, 1)][rng.integers(4)]).astype(f32)
        node = helper.make_node("Gemm", ["a", "b", "c"], ["y"], name="gemm", transA=ta, transB=tb, alpha=.7, beta=1.3)
        shape, constants = (i, j), {"b": b, "c": c}
    elif kind == "MatMul":
        batch = [(), (3,), (2, 3)][rng.integers(3)]
        a = rng.standard_normal((*batch, i, k)).astype(f32)
        b = rng.standard_normal((*(batch if rng.random() < .5 else ()), k, j)).astype(f32)
        node = helper.make_node("MatMul", ["a", "b"], ["y"], name="matmul")
        shape, constants = (*batch, i, j), {"b": b}
    else:
        a = rng.integers(0, 256, (i, k)).astype(np.uint8)
        constants = {"b": rng.integers(-128, 128, (k, j)).astype(np.int8), "as": f32(.02), "az": np.uint8(121),
                     "bs": np.asarray(rng.uniform(.3, 1.5, j if rng.random() < .5 else ()) * .01 / np.sqrt(k), f32), "bz": np.int8(3), "ys": f32(.02), "yz": np.uint8(128)}
        if constants["bs"].ndim:  # quantized per column
            constants["bz"] = rng.integers(-5, 5, j).astype(np.int8)
        node = helper.make_node(kind, ["a", "as", "az", "b", "bs", "bz", "ys", "yz"], ["y"], name="matmul")
        shape = (i, j)
    inputs = {"a": a}
    if rng.random() < .3:
        inputs["b"] = constants.pop("b")
    outputs = {"y": (np.uint8 if kind == "QLinearMatMul" else f32, shape)}
    return make_model([node], inputs, outputs, constants), inputs, outputs


def constant_bytes(source):
    """Size of all the constant tensors in the generated code"""
    total = 0
    for ctype, dims in re.findall(r"^static const (\w+) tensor_\w+((?:\[\d+\])+)", source, re.M):
        dtype = next(t for t, name in CTYPES.items() if name == ctype)
        total += dtype.itemsize * int(np.prod([int(d) for d in re.findall(r"\d+", dims)]))
    return total


def test_memory(tool, tmp, cflags):
    """Weights must be stored only once, and not be padded, whatever kernels are selected.
    Winograd is an exception to the latter, but the weights still may not be duplicated."""
    rng = np.random.default_rng(0)

    def conv(x, w, y, **attributes):
        return helper.make_node("Conv", [x, w], [y], name=y, pads=[1] * 4, **attributes)
    x = rng.standard_normal((1, 16, 18, 18)).astype(np.float32)
    f32 = np.float32
    w = {"w": rng.standard_normal((16, 16, 3, 3)).astype(f32)}
    y = {"y": (f32, x.shape)}
    vector = {"v": rng.standard_normal((3, 20)).astype(f32)}
    w2 = {"w2": rng.standard_normal((20, 20)).astype(f32), "c": np.ones(1, f32)}
    cases = {
        # name: nodes, inputs, outputs, constants, largest growth with Winograd, expected kernel
        "shared by two": ([conv("x", "w", "a"), conv("a", "w", "y")], {"x": x}, y, w, 4, "o2c_conv2d"),
        "shared, different dilation": ([conv("x", "w", "a"), conv("a", "w", "y", dilations=[2, 2])], {"x": x},
                                       {"y": (f32, (1, 16, 16, 16))}, w, 1, "o2c_conv2d"),
        "also used by another node": ([conv("x", "w", "a"), helper.make_node("ReduceMax", ["w"], ["m"], keepdims=0),
                                       helper.make_node("Add", ["a", "m"], ["y"])], {"x": x}, y, w, 1, "O2C_RESTRICT row"),
        "5 channels": ([conv("x", "w", "y")], {"x": x}, {"y": (f32, (1, 5, 18, 18))}, {"w": w["w"][:5]}, 4 * 8 / 5, "o2c_conv2d"),
        "Gemm, shared": ([helper.make_node("Gemm", ["v", "w2", "c"], ["b"], transB=1),
                          helper.make_node("Gemm", ["b", "w2", "c"], ["y"], transB=1)], vector, {"y": (f32, (3, 20))}, w2, 1, "o2c_matmul"),
        "Gemm, shared, transposed in one": ([helper.make_node("Gemm", ["v", "w2", "c"], ["b"], transB=1),
                                             helper.make_node("Gemm", ["b", "w2", "c"], ["y"])], vector, {"y": (f32, (3, 20))}, w2, 1, "o2c_matmul"),
    }
    for name, (nodes, inputs, outputs, constants, winograd_growth, kernel) in cases.items():
        model = make_model(nodes, inputs, outputs, constants)
        reference, (expected,) = run(tool, tmp, model, inputs, outputs, BASE, cflags)
        original = constant_bytes(reference)
        assert original, "no constants found in the generated code"
        for passes, limit in (("fast", 1), ("fast,conv_winograd4", winograd_growth)):
            source, (result,) = run(tool, tmp, model, inputs, outputs, passes, cflags)
            growth = constant_bytes(source) / original
            assert growth <= limit, f"{name}, {passes}: size of constants is {growth} times the original"
            assert np.allclose(result, expected, rtol=1e-4, atol=1e-3), f"{name}, {passes}: outputs differ"
            assert passes != "fast" or kernel in source, f"{name}: {kernel} is not used"
    print("Memory use: OK", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("converter", type=Path)
    parser.add_argument("-n", type=int, default=20, help="number of random models for each operand")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0, help="largest relative difference to accept from the "
                        "kernels that are exact in portable C. C compilers may use fused multiply-add instructions "
                        "differently in each implementation, unless prevented with -ffp-contract=off")
    args = parser.parse_args()
    tool = args.converter.resolve()
    cflags = shlex.split(os.environ.get("CFLAGS", "-O2 -ffp-contract=off")) + ["-Wall", "-Werror"]
    kinds = ["Conv", "QLinearConv", "ConvInteger", "MatMul", "Gemm", "QLinearMatMul"]
    used, worst = {}, 0
    with tempfile.TemporaryDirectory() as d:
        test_memory(tool, Path(d), cflags)
        for kind in kinds:
            for n in range(args.n * (3 if kind == "Conv" else 1)):
                rng = np.random.default_rng([args.seed, kinds.index(kind), n])
                conv = "Conv" in kind
                model, inputs, outputs = (random_conv if conv else random_matmul)(rng, kind)
                _, (expected,) = run(tool, Path(d), model, inputs, outputs, BASE, cflags)
                tests = [("fast", ()), ("fast", ("--no-globals",)), ("fast,tensor_arena", ("--weights-bin=weights",))]
                if conv:
                    tests.append((BASE + ",conv_interchange", ()))
                if kind == "Conv":
                    tests += [("fast,conv_winograd2", ()), ("fast,conv_winograd4", ())]
                for passes, extra in tests:
                    source, (result,) = run(tool, Path(d), model, inputs, outputs, passes, cflags, extra)
                    message = f"{kind} seed {args.seed} number {n}, {passes} {' '.join(extra)}"
                    winograd = "_wino" in source
                    tolerance = max(args.tolerance, 2e-5) if winograd else args.tolerance
                    if tolerance and expected.dtype.kind == "f":
                        error = float(np.abs(result - expected).max() / max(1, np.abs(expected).max()))
                        assert error < tolerance, f"{message}: relative error {error}"
                        worst = max(worst, error) if winograd else worst
                    else:
                        assert result.tobytes() == expected.tobytes(), f"{message}: outputs differ"
                    for name in ("o2c_conv2d", "o2c_qconv2d", "o2c_wino2_conv2d", "o2c_wino4_conv2d", "o2c_matmul", "O2C_RESTRICT row"):
                        if name in source:
                            used[name] = used.get(name, 0) + 1
            print(f"{kind}: OK", flush=True)
    print("Number of models tested with each kernel:", used)
    print(f"Largest relative error of the Winograd kernels: {worst:.1e}")


if __name__ == "__main__":
    main()
