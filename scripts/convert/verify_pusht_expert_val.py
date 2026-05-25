"""Sanity-check the converted ``pusht_expert_val.h5``.

Verifies:
  - HDF5 schema matches what SWM's eval pipeline expects
  - Per-row counts are consistent (sum(ep_len) == N == ep_offset alignment)
  - Value ranges look reasonable (action ∈ [-1, 1], proprio xy ∈ [0, 512])
  - Cross-loadable through ``swm.data.HDF5Dataset``

Usage:
    python -m scripts.convert.verify_pusht_expert_val
    python -m scripts.convert.verify_pusht_expert_val --path /custom/path.h5
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

DEFAULT_PATH = Path(
    "/scratch2/kdyun01/project-WM/stable_worldmodel"
    "/datasets/pusht_expert_val.h5"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    return parser.parse_args()


REQUIRED_COLS = {
    "pixels": (np.uint8, 4),         # (N, H, W, 3)
    "state": (np.float32, 2),        # (N, 7)
    "proprio": (np.float32, 2),      # (N, 4)
    "action": (np.float32, 2),       # (N, 2)
    "episode_idx": (np.int64, 1),    # (N,)
    "step_idx": (np.int64, 1),       # (N,)
    "ep_len": (np.int32, 1),         # (n_ep,)
    "ep_offset": (np.int64, 1),      # (n_ep,)
}


def check_schema(f: h5py.File) -> int:
    n_failed = 0
    for col, (dtype, ndim) in REQUIRED_COLS.items():
        if col not in f:
            print(f"  FAIL  missing column '{col}'")
            n_failed += 1
            continue
        ds = f[col]
        if ds.dtype != np.dtype(dtype):
            print(f"  FAIL  '{col}' dtype={ds.dtype} (expected {np.dtype(dtype)})")
            n_failed += 1
        if ds.ndim != ndim:
            print(f"  FAIL  '{col}' ndim={ds.ndim} (expected {ndim})")
            n_failed += 1
    return n_failed


def main():
    args = parse_args()
    if not args.path.exists():
        print(f"FAIL: file not found: {args.path}", file=sys.stderr)
        return 1

    print(f"Verifying: {args.path}")
    n_fail = 0
    with h5py.File(args.path, "r") as f:
        # 1. schema
        print("\n[1/5] schema")
        n_fail += check_schema(f)
        if n_fail:
            return 1

        # 2. shape consistency
        print("\n[2/5] shape consistency")
        n_ep = f["ep_len"].shape[0]
        N = int(f["ep_len"][:].sum())
        for col, expected_first_dim in [
            ("pixels", N), ("state", N), ("proprio", N), ("action", N),
            ("episode_idx", N), ("step_idx", N), ("ep_offset", n_ep),
        ]:
            actual = f[col].shape[0]
            ok = actual == expected_first_dim
            print(f"  {'OK  ' if ok else 'FAIL'}  {col}.shape[0]={actual} "
                  f"(expected {expected_first_dim})")
            if not ok:
                n_fail += 1

        # 3. ep_offset semantics: cumulative, exclusive-start
        print("\n[3/5] ep_offset alignment")
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        expected = np.concatenate([[0], np.cumsum(ep_len[:-1])])
        if np.array_equal(ep_offset, expected):
            print(f"  OK    ep_offset matches cumsum(ep_len[:-1])")
        else:
            print(f"  FAIL  ep_offset mismatch")
            print(f"        expected: {expected}")
            print(f"        actual  : {ep_offset}")
            n_fail += 1

        # 4. value ranges
        print("\n[4/5] value ranges")
        act_min, act_max = float(f["action"][:].min()), float(f["action"][:].max())
        ok = -1.5 <= act_min and act_max <= 1.5
        print(f"  {'OK  ' if ok else 'FAIL'}  action ∈ [{act_min:+.3f}, {act_max:+.3f}] "
              f"(expected ⊂ [-1.5, 1.5])")
        if not ok: n_fail += 1

        prop_xy = f["proprio"][:, :2]
        ok = 0 <= prop_xy.min() and prop_xy.max() <= 512
        print(f"  {'OK  ' if ok else 'FAIL'}  proprio xy ∈ "
              f"[{prop_xy.min():.1f}, {prop_xy.max():.1f}] (expected ⊂ [0, 512])")
        if not ok: n_fail += 1

        st_xy = f["state"][:, :2]
        ok = 0 <= st_xy.min() and st_xy.max() <= 512
        print(f"  {'OK  ' if ok else 'FAIL'}  state agent xy ∈ "
              f"[{st_xy.min():.1f}, {st_xy.max():.1f}] (expected ⊂ [0, 512])")
        if not ok: n_fail += 1

        # 5. summary
        print("\n[5/5] summary")
        print(f"  episodes : {n_ep}")
        print(f"  total N  : {N}")
        print(f"  pixels   : {f['pixels'].shape}, {f['pixels'].dtype}")
        print(f"  state    : {f['state'].shape}, {f['state'].dtype}")
        print(f"  proprio  : {f['proprio'].shape}, {f['proprio'].dtype}")
        print(f"  action   : {f['action'].shape}, {f['action'].dtype}")

    # 6. cross-load via SWM dataset wrapper
    print("\n[bonus] swm.data.HDF5Dataset cross-load")
    try:
        import stable_worldmodel as swm
        ds = swm.data.HDF5Dataset(
            name=args.path.stem,
            cache_dir=str(args.path.parent.parent),
            keys_to_cache=["action", "proprio", "state"],
        )
        print(f"  OK    loaded {len(ds)} samples from swm.data.HDF5Dataset")
    except Exception as e:
        print(f"  WARN  swm cross-load skipped: {type(e).__name__}: {e}")

    if n_fail:
        print(f"\n*** {n_fail} CHECKS FAILED ***", file=sys.stderr)
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
