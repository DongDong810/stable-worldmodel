"""Variable-length waypoint slicer for HWM training (Push-T).

Implements paper §B.3 sampling protocol:

    "We subsample trajectory segments with lengths uniformly drawn between
     25 and 70 timesteps. From each segment, we sample N=5 waypoint states
     [...] middle [3] waypoints sampled uniformly at random within the
     segment, endpoints fixed."

Decisions §1.4: pad-and-mask (NOT resample-to-fixed) so that variable-length
action chunks between consecutive waypoints retain their native temporal
information; padding goes through the L2 ActionEncoder's key-padding mask.

Wraps an underlying SWM trajectory dataset whose ``__getitem__(idx)``
yields a per-trajectory dict of arrays/tensors (e.g., the dataset returned
by ``swm.data.HDF5Dataset(...)`` with ``window=None`` so we can index into
arbitrary segments).

Per-item output shapes (with paper Push-T defaults: N=5, max_chunk_len=14,
frameskip=5):

    obs_l2:
        pixels    (N=5, C, H, W)
        proprio   (N=5, P_dim_raw)
    state_l2     (N=5, state_dim)        [optional, if underlying dset has state]
    act_chunked  (N-1=4, max_chunk_len=14, action_dim_dwm)
    action_mask  (N-1=4, max_chunk_len=14)   bool, True at real positions
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class HWMTrajSlicerDataset(Dataset):
    """Slice a trajectory-level dataset into HWM-style waypoint windows.

    Args:
        dataset: underlying trajectory-level dataset where ``dataset[i]``
            returns a per-trajectory dict and ``dataset.get_seq_length(i)``
            returns its raw-frame length T_i.
        l2_n_waypoints: N. Push-T: 5 (paper §B.3).
        seg_min_raw: min segment length in raw env timesteps. Push-T: 25.
        seg_max_raw: max segment length in raw env timesteps. Push-T: 70.
        frameskip: dino_wm frameskip. Push-T = 5.
        max_chunk_len_dwm: max chunk length in dino_wm-step units.
            Default = ``ceil(seg_max_raw / frameskip)`` = 14 (Decisions §1.5).
        seed: rng seed.
        keys: which trajectory keys to slice. Defaults to common Push-T
            keys. Items whose value is None are silently dropped from the
            output.

    Notes:
        - Action chunking convention: the underlying primitive action stream
          is grouped into dino_wm-steps of ``frameskip`` raw actions each.
          One "chunk" between waypoints t_k and t_{k+1} therefore has length
          ``ceil((t_{k+1} - t_k) / frameskip)`` dino_wm-steps. Padding to
          ``max_chunk_len_dwm`` produces a fixed-shape tensor with a boolean
          mask (True == real, False == pad).
        - The action *dimension* per dino_wm-step equals ``frameskip *
          raw_action_dim`` (5 * 2 = 10 for Push-T; concatenated primitives).
    """

    DEFAULT_KEYS: Tuple[str, ...] = ('pixels', 'proprio', 'state')

    def __init__(
        self,
        dataset: Dataset,
        l2_n_waypoints: int = 5,         # paper §B.3
        seg_min_raw: int = 25,           # paper §B.3
        seg_max_raw: int = 70,           # paper §B.3
        frameskip: int = 5,              # paper §B.3
        max_chunk_len_dwm: int = 14,     # Decisions §1.5
        seed: int = 0,
        keys: Tuple[str, ...] | None = None,
    ) -> None:
        if l2_n_waypoints < 2:
            raise ValueError('l2_n_waypoints must be >= 2')
        if seg_min_raw > seg_max_raw:
            raise ValueError('seg_min_raw must be <= seg_max_raw')
        if seg_min_raw < frameskip * (l2_n_waypoints - 1):
            # Need at least one dwm-step between consecutive waypoints.
            # If this fails the user has misconfigured the sampler.
            pass  # allow but rely on chunk-len pad to absorb it.

        self.dataset = dataset
        self.l2_n_waypoints = l2_n_waypoints
        self.seg_min_raw = seg_min_raw
        self.seg_max_raw = seg_max_raw
        self.frameskip = frameskip
        self.max_chunk_len_dwm = max_chunk_len_dwm
        self._rng = np.random.default_rng(seed)
        self._keys = keys if keys is not None else self.DEFAULT_KEYS

        # Pre-compute the list of trajectories long enough to host any
        # segment in [seg_min_raw, seg_max_raw].
        self._eligible: list[int] = []
        for i in range(len(self.dataset)):
            T = int(self._seq_length(i))
            if T >= seg_min_raw + 1:
                self._eligible.append(i)
        if not self._eligible:
            raise ValueError(
                f'No trajectories long enough for seg_min_raw={seg_min_raw}.'
            )

    # ----- helpers --------------------------------------------------------

    def _seq_length(self, i: int) -> int:
        if hasattr(self.dataset, 'get_seq_length'):
            return int(self.dataset.get_seq_length(i))
        # Fallback: dataset[i] returns dict-of-arrays, length from first key.
        sample = self.dataset[i]
        if isinstance(sample, dict):
            for v in sample.values():
                if hasattr(v, 'shape') and len(v.shape) > 0:
                    return int(v.shape[0])
        raise RuntimeError(
            f'Cannot determine sequence length for trajectory {i}.'
        )

    # ----- Dataset interface ---------------------------------------------

    def __len__(self) -> int:
        return len(self._eligible)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 1. Pick a trajectory and a segment.
        traj_idx = self._eligible[idx % len(self._eligible)]
        T_traj = self._seq_length(traj_idx)
        L_seg = int(self._rng.integers(
            self.seg_min_raw, self.seg_max_raw + 1
        ))
        L_seg = min(L_seg, T_traj - 1)
        start = int(self._rng.integers(0, max(1, T_traj - L_seg)))

        # 2. Sample N=5 waypoint frame indices within [start, start + L_seg].
        # Endpoints fixed; middle (N-2) sampled uniformly without replacement
        # then sorted ascending.
        N = self.l2_n_waypoints
        if L_seg + 1 < N:
            inner = list(range(L_seg + 1))
        else:
            inner_choices = self._rng.choice(
                np.arange(1, L_seg), size=N - 2, replace=False
            )
            inner = [0] + sorted(inner_choices.tolist()) + [L_seg]
        waypoint_offsets = np.array(inner, dtype=np.int64)
        waypoint_idx = (start + waypoint_offsets).tolist()  # raw-frame indices

        # 3. Pull the trajectory dict and slice waypoint frames + actions.
        traj = self.dataset[traj_idx]
        if not isinstance(traj, dict):
            raise TypeError(
                f'Underlying dataset[{traj_idx}] must return a dict; got '
                f'{type(traj).__name__}'
            )

        out: Dict[str, torch.Tensor] = {}

        # Per-key waypoint slicing.
        for key in self._keys:
            if key not in traj:
                continue
            arr = traj[key]
            arr_t = arr if torch.is_tensor(arr) else torch.as_tensor(arr)
            # arr_t shape (T, ...). We index along axis 0 with waypoint_idx.
            try:
                sliced = arr_t[waypoint_idx]
            except (IndexError, RuntimeError):
                # Index OOB — defensive fallback.
                continue
            out_key = key if key != 'pixels' else 'pixels'
            out[out_key] = sliced

        # 4. Build per-transition action chunks.
        if 'actions' in traj:
            actions = traj['actions']
        elif 'action' in traj:
            actions = traj['action']
        else:
            actions = None

        if actions is not None:
            actions_t = (
                actions if torch.is_tensor(actions)
                else torch.as_tensor(actions)
            )
            chunks, mask = self._chunk_actions(
                actions_t, waypoint_idx,
            )
            out['act_chunked'] = chunks
            out['action_mask'] = mask

        return out

    # ----- action chunking ------------------------------------------------

    def _chunk_actions(
        self,
        actions: torch.Tensor,           # (T-1, A_raw) or (T, A_raw)
        waypoint_idx: list[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build the (N-1, L_max, A_dwm) chunked action tensor.

        Inside one chunk between consecutive waypoints t_k and t_{k+1}:
            * raw actions a[t_k : t_{k+1}] are grouped into ceil((t_{k+1}-t_k)/frameskip)
              dino_wm-steps, each step concatenating up to ``frameskip``
              consecutive primitive actions into a single ``frameskip * A_raw``
              vector.
            * pad short chunks to ``max_chunk_len_dwm`` dwm-steps with zeros;
              mask records real positions.
        """
        if actions.ndim == 1:
            actions = actions.unsqueeze(-1)
        A_raw = actions.shape[-1]
        A_dwm = self.frameskip * A_raw
        L_max = self.max_chunk_len_dwm
        N = len(waypoint_idx)

        chunks = torch.zeros(N - 1, L_max, A_dwm, dtype=actions.dtype)
        mask = torch.zeros(N - 1, L_max, dtype=torch.bool)

        for k in range(N - 1):
            t0, t1 = waypoint_idx[k], waypoint_idx[k + 1]
            # Slice raw actions in [t0, t1).
            t1 = min(t1, actions.shape[0])
            raw_seg = actions[t0:t1]                          # (t1-t0, A_raw)
            n_raw = raw_seg.shape[0]
            if n_raw == 0:
                continue
            # Pad raw_seg up to a multiple of frameskip with zeros so we
            # can reshape into dwm-steps. The trailing pad becomes mask=False.
            pad_len = (-n_raw) % self.frameskip
            if pad_len:
                pad_block = torch.zeros(pad_len, A_raw, dtype=raw_seg.dtype)
                raw_seg = torch.cat([raw_seg, pad_block], dim=0)
            n_dwm = raw_seg.shape[0] // self.frameskip
            n_dwm = min(n_dwm, L_max)
            grouped = raw_seg[: n_dwm * self.frameskip].reshape(
                n_dwm, self.frameskip * A_raw
            )
            chunks[k, :n_dwm] = grouped

            # Mask: True for the dwm-steps that contain at least one real
            # raw action. The last dwm-step may have been zero-padded if
            # n_raw % frameskip != 0; we still mark it as real because at
            # least one of its frameskip slots had a primitive action.
            real_steps = (n_raw + self.frameskip - 1) // self.frameskip
            real_steps = min(real_steps, L_max)
            mask[k, :real_steps] = True

        return chunks, mask


__all__ = ['HWMTrajSlicerDataset']
