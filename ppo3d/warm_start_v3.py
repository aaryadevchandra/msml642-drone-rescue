"""
Turn a sensor-v2 checkpoint into a sensor-v3 one, so v3 training starts from the
v2 policy instead of from scratch.

v3 appends three inputs (the shortest path's direction, body frame) to the end of
the v2 vector, just before the map. Both networks read [vector, map features], so
the only weights that change shape are the first Linear layer of each trunk: three
new input columns are inserted after the old vector columns, initialised to ZERO.
The v3 network therefore computes exactly what the v2 one did until training
gives those columns weight. The normaliser gets mean 0 / var 1 for the new inputs
(they are already unit-vector components). The optimiser state is dropped, since
its moment tensors have the old shapes; training starts a fresh Adam.

    python ppo3d/warm_start_v3.py runs/aperture_v2/ppo3d_aperture_field.pt runs/aperture_v3/start_v3.pt
"""
import argparse

import numpy as np
import torch

NEW = 3


def convert(src, dst):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if ck.get("sensor", "v1") != "v2":
        raise SystemExit(f"{src} is sensor {ck.get('sensor', 'v1')!r}, need 'v2'")
    old_vec = len(ck["norm"]["mean"])
    net = dict(ck["net"])
    for head in ("actor", "critic"):
        k = f"{head}.mlp.0.weight"
        w = net[k]
        if w.shape[1] != old_vec + 64:          # vector + 64 map features
            raise SystemExit(f"{k} has {w.shape[1]} inputs, expected {old_vec + 64}")
        z = torch.zeros(w.shape[0], NEW, dtype=w.dtype)
        net[k] = torch.cat([w[:, :old_vec], z, w[:, old_vec:]], dim=1)
    norm = dict(ck["norm"])
    norm["mean"] = np.concatenate([norm["mean"], np.zeros(NEW)])
    norm["var"] = np.concatenate([norm["var"], np.ones(NEW)])
    out = {k: v for k, v in ck.items() if k not in ("opt", "best_rate", "eval_rate")}
    out.update(net=net, norm=norm, sensor="v3", warm_start_from=src)
    torch.save(out, dst)
    print(f"{src} (v2, vector {old_vec}) -> {dst} (v3, vector {old_vec + NEW}), "
          f"step {ck.get('step', 0):,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    convert(a.src, a.dst)
