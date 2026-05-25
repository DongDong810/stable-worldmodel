"""Convert DINO-WM ``pusht_noise/val`` (`.pth` + `.mp4`) → SWM-compatible HDF5.

Why
---
SWM's evaluation pipeline reads from a single HDF5 (e.g.
``pusht_expert_train.h5``) and currently uses the SAME file for training and
evaluation, so it lacks an episode-level held-out test set. DINO-WM's original
repo, by contrast, ships a separate ``pusht_noise/val/`` directory of 21
held-out episodes. Comparing dataset statistics confirms that
``pusht_expert_train.h5`` ≡ ``pusht_noise/train`` (same 18,685 episodes,
2,336,736 timesteps), so the 21 ``val`` episodes are guaranteed NOT to have
been seen during training of any model trained on ``pusht_expert_train.h5``.

This script converts those 21 episodes into the SWM HDF5 schema so SWM's
``eval_wm.py`` pipeline can use them out-of-the-box.

Schema produced (matches ``pusht_expert_train.h5``):
    pixels       (N, 224, 224, 3)  uint8       HWC, RGB
    state        (N, 7)            float32     (agent_xy, block_xy, block_angle, agent_vel_xy)
    proprio      (N, 4)            float32     (agent_xy, agent_vel_xy)
    action       (N, 2)            float32     normalized to [-1, 1]
    episode_idx  (N,)              int64
    step_idx     (N,)              int64
    ep_len       (n_ep,)           int32       (auto-written by HDF5Writer)
    ep_offset    (n_ep,)           int64       (auto-written by HDF5Writer)

Action scaling
--------------
DINO-WM's `pusht_dset.py:43` divides raw actions by ``action_scale=100``
before passing them to the model. SWM's PushT env defines
``action_space=Box(-1.0, 1.0, (2,))``. The raw ``rel_actions.pth`` values are
therefore stored at native env scale (≈ ``[-100, 100]``). We auto-detect the
scale from the actual data and divide accordingly. Override with
``--action-scale`` if needed.

Usage
-----
    python -m scripts.convert.convert_pusht_noise_val_to_h5
    # custom paths:
    python -m scripts.convert.convert_pusht_noise_val_to_h5 \
        --src /scratch2/kdyun01/project-WM/data/dino-wm/pusht_noise/val \
        --dst /scratch2/kdyun01/project-WM/stable_worldmodel/datasets/pusht_expert_val.h5
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader

from stable_worldmodel.data.formats.hdf5 import HDF5Writer

DEFAULT_SRC = Path(
    "/scratch2/kdyun01/project-WM/data/dino-wm/pusht_noise/val"
)
DEFAULT_DST = Path(
    "/scratch2/kdyun01/project-WM/stable_worldmodel"
    "/datasets/pusht_expert_val.h5"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="DINO-WM val directory (states.pth + .mp4)")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST,
                        help="Output HDF5 path")
    parser.add_argument(
        "--action-scale", type=float, default=None,
        help="Divide raw actions by this value to get [-1, 1]. "
             "If omitted, auto-detect from |max action| in the data.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow overwriting an existing destination file.",
    )
    return parser.parse_args()


def load_pth_arrays(src: Path):
    """Load .pth arrays as numpy. Returns (states, velocities, rel_acts, seq_lens)."""
    states = torch.load(src / "states.pth", weights_only=False).numpy()
    velocities = torch.load(src / "velocities.pth", weights_only=False).numpy()
    rel_acts = torch.load(src / "rel_actions.pth", weights_only=False).numpy()
    with open(src / "seq_lengths.pkl", "rb") as f:
        seq_lens = pickle.load(f)
    return states, velocities, rel_acts, seq_lens


def detect_action_scale(rel_acts: np.ndarray, override: float | None) -> float:
    """Pick a divisor so the resulting actions land in [-1, 1] range."""
    if override is not None:
        return float(override)
    raw_max = float(np.abs(rel_acts).max())
    if raw_max > 10.0:
        scale = 100.0
        print(
            f"[scale] auto-detect: raw |action|.max={raw_max:.1f} > 10  "
            f"→ divide by {scale}"
        )
    else:
        scale = 1.0
        print(
            f"[scale] auto-detect: raw |action|.max={raw_max:.3f} ≤ 10  "
            f"→ no scaling"
        )
    return scale


def build_episode_dict(
    ep: int,
    L: int,
    pixels: np.ndarray,           # (L, H, W, 3) uint8
    states: np.ndarray,           # (n_ep, T_max, 5)
    velocities: np.ndarray,       # (n_ep, T_max, 2)
    rel_acts: np.ndarray,         # (n_ep, T_max, 2)
    action_scale: float,
) -> dict:
    """Construct the per-episode column dict to hand off to HDF5Writer."""
    s5 = states[ep, :L].astype(np.float32)              # (L, 5): agent_xy, block_xy, block_angle
    vel = velocities[ep, :L].astype(np.float32)         # (L, 2): agent vel xy
    act = rel_acts[ep, :L].astype(np.float32) / action_scale  # (L, 2)

    state_7 = np.concatenate([s5, vel], axis=-1)        # (L, 7)
    proprio_4 = np.concatenate([s5[:, :2], vel], axis=-1)  # (L, 4)

    episode_idx = np.full(L, ep, dtype=np.int64)
    step_idx = np.arange(L, dtype=np.int64)

    return {
        "pixels": pixels.astype(np.uint8),
        "state": state_7,
        "proprio": proprio_4,
        "action": act,
        "episode_idx": episode_idx,
        "step_idx": step_idx,
    }


def read_episode_video(src: Path, ep: int, L: int) -> np.ndarray:
    """Decode the first L frames of the per-episode mp4 with decord."""
    mp4 = src / "obses" / f"episode_{ep:03d}.mp4"
    if not mp4.exists():
        raise FileNotFoundError(f"Missing video: {mp4}")
    vr = VideoReader(str(mp4), num_threads=1)
    if len(vr) < L:
        raise RuntimeError(
            f"ep {ep}: video has {len(vr)} frames < seq_len {L}; "
            f"can't satisfy seq_lengths.pkl"
        )
    pixels = vr.get_batch(list(range(L))).asnumpy()
    if pixels.shape[1:] != (224, 224, 3):
        raise RuntimeError(
            f"ep {ep}: pixel shape {pixels.shape} ≠ (L, 224, 224, 3); "
            f"DINO-WM val expected to be already 224x224 RGB"
        )
    return pixels


def main():
    args = parse_args()

    if args.dst.exists() and not args.overwrite:
        print(
            f"[abort] {args.dst} already exists. "
            f"Use --overwrite to replace.",
            file=sys.stderr,
        )
        return 1

    print(f"Source : {args.src}")
    print(f"Dest   : {args.dst}")

    states, velocities, rel_acts, seq_lens = load_pth_arrays(args.src)
    n_ep = len(seq_lens)
    if states.shape[0] != n_ep:
        raise RuntimeError(
            f"shape mismatch: states.shape[0]={states.shape[0]} "
            f"vs len(seq_lens)={n_ep}"
        )
    print(
        f"Loaded {n_ep} episodes, "
        f"total timesteps = {sum(seq_lens)}, "
        f"mean ep_len = {np.mean(seq_lens):.1f}, "
        f"min/max = {min(seq_lens)}/{max(seq_lens)}"
    )

    action_scale = detect_action_scale(rel_acts, args.action_scale)

    args.dst.parent.mkdir(parents=True, exist_ok=True)

    with HDF5Writer(args.dst) as writer:
        for ep in range(n_ep):
            L = int(seq_lens[ep])
            pixels = read_episode_video(args.src, ep, L)
            ep_data = build_episode_dict(
                ep=ep, L=L,
                pixels=pixels,
                states=states, velocities=velocities, rel_acts=rel_acts,
                action_scale=action_scale,
            )
            writer.write_episode(ep_data)
            act_arr = ep_data["action"]
            print(
                f"  ep {ep:02d}: L={L:>3}  "
                f"pixels.dtype={pixels.dtype} pixels[0].mean={pixels[0].mean():.1f}  "
                f"action range=[{act_arr.min():+.3f}, {act_arr.max():+.3f}]"
            )

    print(f"\nWrote {args.dst}")
    print(f"Total: {sum(seq_lens)} timesteps across {n_ep} episodes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
