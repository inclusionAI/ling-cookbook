"""Training / validation-only ridge diagnostics to isolate where useful signal was lost."""

import argparse
from pathlib import Path

import numpy as np
from corpus import TYPES, save
from metrics import score, valid_dev
from scoring import labels, pairs, predict


def diagnostic(data, features):
    from safetensors.torch import load_file

    tr, gt, order = pairs(data, "train", features)
    val, refs, queries = pairs(data, "validation", features)
    eligible = valid_dev(val, tr)
    a = load_file(str(Path(features) / "train" / "full.safetensors"))
    b = load_file(str(Path(features) / "validation" / "full.safetensors"))
    y = (labels(gt, order) == 0).astype(np.float32)
    states = {}
    for col in ("pre_dense", "residual"):
        z = a[col].float().numpy()
        h = b[col].float().numpy()
        for group in ("one", "per_relation"):
            predictions = np.full(len(queries), np.nan, dtype=np.float32)
            for name in [None] if group == "one" else TYPES:
                train_mask = np.array([not name or k == name for x, i, j, k in order])
                val_mask = np.array([not name or k == name for x, i, j, k in queries])
                X = z[train_mask]
                Y = y[train_mask]
                avg = X.mean(0)
                sd = np.maximum(X.std(0), 1e-7)
                X = (X - avg) / sd
                U = (h[val_mask] - avg) / sd
                target = Y - Y.mean()
                ridge = np.eye(X.shape[1], dtype=np.float32) * (0.1 * len(X))
                w = np.linalg.solve(X.T @ X + ridge, X.T @ target)
                predictions[val_mask] = U @ w + Y.mean()
            block = {}
            for cut in [0.5, 0.38]:
                pred = predict(
                    val, queries, np.column_stack([predictions, np.full_like(predictions, cut)])
                )
                block[str(cut)] = score(eligible, refs, pred)["metrics"]["all"]
            states[col + "_" + group] = block
            print(col, group, block["0.5"], flush=True)
    return states


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", default="data")
    a.add_argument("--features", default="features")
    a.add_argument("--out", default="runs/validation_probes.json")
    args = a.parse_args()
    save(args.out, diagnostic(args.data, args.features))
