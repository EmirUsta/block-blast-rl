"""v14_v2 BC scaling ablation runner.

Tek dataset (50K ep) üzerinde {5K, 12500, 25K, 50K} subset BC eğit, eval et.
Output: scaling tablosu.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def make_subset(full_path: Path, n_episodes: int, out_path: Path):
    """Episode-based subset: ilk n_episodes."""
    data = dict(np.load(full_path))
    eps = data["episode_id"]
    keep = eps < n_episodes
    sub = {k: v[keep] if v.ndim >= 1 and len(v) == len(eps) else v
           for k, v in data.items()}
    # episode_length: ilk n_episodes
    sub["episode_length"] = data["episode_length"][:n_episodes]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **sub)
    return len(sub["action"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-dataset", required=True)
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[5000, 12500, 25000, 50000])
    parser.add_argument("--config", default="configs/env_v11.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out-dir", default="models/bc_scaling")
    args = parser.parse_args()

    full = Path(args.full_dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for size in args.sizes:
        print(f"\n{'='*60}\n=== Scaling run: {size} episodes ===\n{'='*60}", flush=True)
        subset_path = out_dir / f"subset_{size}.npz"
        ckpt_path = out_dir / f"bc_v14_v2_{size}.zip"

        t0 = time.time()
        n_states = make_subset(full, size, subset_path)
        print(f"  subset: {size} ep, {n_states:,} states, {time.time()-t0:.1f}s")

        # Run training as subprocess
        train_cmd = [
            sys.executable, "-m", "src.scripts.train_bc_v14",
            "--dataset", str(subset_path),
            "--config", args.config,
            "--epochs", str(args.epochs),
            "--batch-size", "4096",
            "--val-episodes", str(min(size // 10, 2000)),
            "--env-eval-episodes", "200",
            "--env-eval-every", "5",
            "--target-env-eplen", "60.0",  # 60.0 = effectively no early stop
            "--out", str(ckpt_path),
        ]
        print(f"  training: {' '.join(train_cmd[1:])}", flush=True)
        t0 = time.time()
        proc = subprocess.run(train_cmd, capture_output=True, text=True)
        train_time = time.time() - t0
        if proc.returncode != 0:
            print(f"  TRAIN FAILED:\n{proc.stderr[-2000:]}")
            continue
        print(f"  train done in {train_time:.0f}s")
        # Find best env ep_len from output
        last_lines = proc.stdout.strip().split("\n")[-10:]
        best_eplen = None
        for line in last_lines:
            if "Best env ep_len" in line:
                best_eplen = float(line.split(":")[-1].strip())
                break
        print(f"  best env ep_len (200 ep): {best_eplen}")

        # Run 1000-ep eval
        eval_cmd = [
            sys.executable, "-m", "src.scripts.eval",
            "--model", str(ckpt_path),
            "--config", args.config,
            "--episodes", "1000",
            "--seed", "12345",
            "--deterministic",
        ]
        print(f"  eval 1000 ep...", flush=True)
        t0 = time.time()
        proc = subprocess.run(eval_cmd, capture_output=True, text=True)
        eval_time = time.time() - t0
        if proc.returncode != 0:
            print(f"  EVAL FAILED:\n{proc.stderr[-1000:]}")
            continue
        # Parse "length | mean=X median=Y..."
        ep_len = score = clears_per_ep = clears_per_move = None
        for line in proc.stdout.split("\n"):
            if line.startswith("length"):
                # length         | mean=22.6  median=22  max=61  min=8
                ep_len = float(line.split("mean=")[1].split()[0])
            elif line.startswith("score"):
                score = float(line.split("mean=")[1].split()[0])
            elif line.startswith("clears/ep"):
                clears_per_ep = float(line.split("mean=")[1].split()[0])
            elif line.startswith("clears/move"):
                # clears/move    | global=0.2342  ep_mean=0.2107
                clears_per_move = float(line.split("global=")[1].split()[0])
        print(f"  eval: ep_len={ep_len} score={score} clears/ep={clears_per_ep} "
              f"clears/move={clears_per_move} ({eval_time:.0f}s)")

        results.append({
            "dataset_size": size,
            "n_states": n_states,
            "train_time_s": train_time,
            "eval_ep_len": ep_len,
            "eval_score": score,
            "eval_clears_per_ep": clears_per_ep,
            "eval_clears_per_move": clears_per_move,
            "ckpt": str(ckpt_path),
        })

    # Final tablo
    print(f"\n\n{'='*60}\n=== Scaling tablosu ===\n{'='*60}")
    print(f"{'Size':>6} {'States':>10} {'ep_len':>7} {'score':>7} "
          f"{'clears/move':>12} {'distill_eff':>12}")
    for r in results:
        eff = r["eval_ep_len"] / 75.3 * 100  # vs Greedy C
        print(f"{r['dataset_size']:>6} {r['n_states']:>10,} "
              f"{r['eval_ep_len']:>7.1f} {r['eval_score']:>7.1f} "
              f"{r['eval_clears_per_move']:>12.4f} {eff:>11.1f}%")

    out_json = out_dir / "scaling_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
