#!/usr/bin/env python3
"""Exercise the copy-elision pass using synthetic, public-reproducible models.

Requires the existing ONNX Python tools for fixture generation only.
No nonstandard library is required by the generated C.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

def model(path, shape, nodes, outputs, initializers=()):
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)
    outs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)
            for name, dims in outputs]
    graph = helper.make_graph(nodes, "copy-test", [inp], outs, initializer=initializers)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(m)
    onnx.save(m, path)

def run_case(tool, tmp, name, shape, nodes, outputs, expected, initializers=(), repeat=1, memory="unionize"):
    inp = (np.arange(np.prod(shape), dtype=np.int32) % 257 - 128).astype(np.float32).reshape(shape)
    input_bin = tmp / "input.bin"
    inp.tofile(input_bin)
    m = tmp / "model.onnx"
    model(m, shape, nodes, outputs, initializers)
    expected_bin = tmp / "expected.bin"
    with expected_bin.open("wb") as f:
        for a in expected(inp):
            np.asarray(a, dtype=np.float32).tofile(f)
    base = "fold_casts" + ("," + memory if memory else "")
    sources = {}
    for mode, opt in [("base", base), ("elide", base + ",elide_copies")]:
        source = tmp / (mode + ".c")
        with source.open("w") as f:
            subprocess.run([str(tool), "--optimizations=" + opt, "-l", "0", str(m)], stdout=f, check=True)
        sources[mode] = source
    # Compile the generated C separately to prevent the benchmark loop from being optimized away.
    input_dims = "".join(f"[{d}]" for d in shape)
    outdecl = "\n".join(f"static float out{i}" + "".join(f"[{d}]" for d in dims) + ";"
                        for i, (_, dims) in enumerate(outputs))
    args = ", ".join(["input"] + [f"out{i}" for i in range(len(outputs))])
    writes = "\n".join(f"if (fwrite(out{i}, 1, sizeof out{i}, f) != sizeof out{i}) return 4;"
                       for i in range(len(outputs)))
    prototype = "extern void entry(const float input" + input_dims + ", " + ", ".join(f"float out{i}" + "".join(f"[{d}]" for d in dims) for i, (_, dims) in enumerate(outputs)) + ");"
    harness = tmp / "harness.c"
    harness.write_text(f'''
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdint.h>
#include <time.h>
{prototype}
static float input{input_dims};
{outdecl}
static uint64_t now(void) {{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + t.tv_nsec;
}}
int main(void) {{
    FILE *f = fopen("input.bin", "rb");
    if (!f || fread(input, 1, sizeof input, f) != sizeof input) return 2;
    fclose(f);
    // Warmup and repeat with an input change to prevent dead-code elimination.
    entry({args});
    uint64_t t=now();
    for (unsigned i=0; i<{repeat}; ++i) {{
        ((float*)input)[0] = (float)(i & 1);
        entry({args});
    }}
    uint64_t dt=now()-t;
    printf("%.6f\\n", (double)dt / ({repeat} * 1e6));
    f = fopen("input.bin", "rb");
    if (!f || fread(input, 1, sizeof input, f) != sizeof input) return 2;
    fclose(f);
    entry({args});
    f=fopen("output.bin","wb");
    if (!f) return 3;
    {writes}
    fclose(f);
    return 0;
}}
''')
    import statistics
    for level in (1, 2, 3):
        for mode, source in sources.items():
            subprocess.run([os.environ.get("CC", "cc"), f"-O{level}", "-std=c99",
                            str(source), str(harness), "-lm",
                            "-o", str(tmp / mode)], check=True)
        samples = {"base": [], "elide": []}
        for i in range(5 if repeat > 1 else 1):
            for mode in (("base", "elide") if i % 2 == 0 else ("elide", "base")):
                result = subprocess.check_output([str(tmp / mode)], cwd=tmp, text=True)
                assert (tmp / "output.bin").read_bytes() == expected_bin.read_bytes(), (name, level, mode)
                samples[mode].append(float(result))
        b, e = map(statistics.median, (samples["base"], samples["elide"]))
        print(f"{name} O{level}: byte-exact; {b:.4f} -> {e:.4f} ms", flush=True)
    return sources["base"].read_text(), sources["elide"].read_text()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("converter", type=Path)
    parser.add_argument("--memory", default="unionize", choices=["", "unionize", "tensor_arena", "tensor_arena,memory_schedule"])
    args = parser.parse_args()
    tool = args.converter.resolve()
    n=helper.make_node
    shape=[1,16,128,128]
    init=numpy_helper.from_array(np.array(shape,dtype=np.int64), name="shape")
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        nodes=[n("Relu",["x"],["a"]), n("Identity",["a"],["b"],name="elide_id"),
               n("Reshape",["b","shape"],["c"],name="elide_reshape"),
               n("Add",["c","c"],["y"]), n("Add",["a","b"],["z"])]
        base,elide=run_case(tool,tmp,"fanout",shape,nodes,[("y",shape),("z",shape)],
                           lambda x:[2*np.maximum(x,0)]*2,[init],repeat=80,memory=args.memory)
        assert "node_elide_id(" in base and "node_elide_id(" not in elide
        assert "node_elide_reshape(" in base and "node_elide_reshape(" not in elide
        shape2=[8,16]
        nodes=[n("Identity",["x"],["a"],name="elide_input"),
               n("Flatten",["a"],["b"],name="elide_flatten",axis=1),
               n("Identity",["b"],["y"],name="keep_output")]
        _,elide=run_case(tool,tmp,"interface",shape2,nodes,[("y",shape2)],lambda x:[x],memory=args.memory)
        assert "node_elide_input(" not in elide and "node_elide_flatten(" not in elide
        assert "node_keep_output(" in elide
        shape3=[2,4,8]
        nodes=[n("Flatten",["x"],["a"],axis=1,name="keep_shape"),
               n("Identity",["a"],["y"])]
        _,elide=run_case(tool,tmp,"reshape",shape3,nodes,[("y",[2,32])],lambda x:[x.reshape(2,32)],memory=args.memory)
        assert "node_keep_shape(" in elide

if __name__ == "__main__":
    main()
