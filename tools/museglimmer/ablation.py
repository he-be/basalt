#!/usr/bin/env python3
"""ablation.py OUT [--cvec FILE.gguf[:SCALE]] [--edit FILE.safetensors[:SCALE]] - a direction file for BASALT_GLIMMER_ABLATE.

--cvec: a llama.cpp control vector (`direction.N`, projected out of the residual stream after layer N, as llama.cpp's
        --cvec-mode project does).
--edit: a weight-orthogonalization edit with `V.layers.I.{attn,mlp}.V` and `.s` (W' = (I - s V V^T) W on o_proj / down_proj),
        applied as the same projection of the product's output before its post norm.
Directions are normalized; SCALE multiplies each one's s (default 1).
Format: "GLAB0001", int32 width, int32 layers, then for kind in (residual, attention, MLP) and each layer: float32 scale,
and when it is not 0 the width float32 values.
"""
import argparse, json, os, struct, sys
import numpy as np

WIDTH, LAYERS = 6656, 52


def split(arg):
    if ":" in arg and not os.path.exists(arg):
        p, s = arg.rsplit(":", 1)
        return p, float(s)
    return arg, 1.0


def read_safetensors(path):
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8:8 + n])
    out = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32", (k, v["dtype"])
        a, e = v["data_offsets"]
        out[k] = np.frombuffer(b[8 + n + a:8 + n + e], dtype=np.float32).reshape(v["shape"])
    return out


def read_cvec(path):
    sys.path.insert(0, os.path.expanduser("~/LLM/llama.cpp/gguf-py"))
    import gguf
    r = gguf.GGUFReader(path)
    return {t.name: np.array(t.data, dtype=np.float32).reshape(-1) for t in r.tensors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cvec")
    ap.add_argument("--edit")
    a = ap.parse_args()
    s = np.zeros((3, LAYERS), np.float32)
    v = np.zeros((3, LAYERS, WIDTH), np.float32)
    if a.cvec:
        p, k = split(a.cvec)
        for name, d in read_cvec(p).items():
            if name.startswith("direction."):
                l = int(name.split(".")[1])
                v[0, l] = d / np.linalg.norm(d)
                s[0, l] = k
    if a.edit:
        p, k = split(a.edit)
        t = read_safetensors(p)
        for l in range(LAYERS):
            for i, kind in ((1, "attn"), (2, "mlp")):
                key = f"V.layers.{l}.{kind}"
                if key + ".V" in t:
                    d = t[key + ".V"].reshape(-1)
                    v[i, l] = d / np.linalg.norm(d)
                    s[i, l] = float(t[key + ".s"].reshape(-1)[0]) * k
    with open(a.out, "wb") as f:
        f.write(b"GLAB0001" + struct.pack("<ii", WIDTH, LAYERS))
        for i in range(3):
            for l in range(LAYERS):
                f.write(struct.pack("<f", s[i, l]))
                if s[i, l] != 0:
                    f.write(v[i, l].astype("<f4").tobytes())
    print(a.out, "residual", int((s[0] != 0).sum()), "attention", int((s[1] != 0).sum()), "MLP", int((s[2] != 0).sum()),
          "scales", sorted(set(np.round(s[s != 0], 4).tolist())))


if __name__ == "__main__":
    main()
