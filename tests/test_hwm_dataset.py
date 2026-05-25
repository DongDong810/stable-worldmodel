"""Shape / mask tests for ``HWMTrajSlicerDataset`` (Decisions §1.4)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from stable_worldmodel.wm.hwm import HWMTrajSlicerDataset


class _MockTrajDataset(Dataset):
    """Tiny synthetic trajectory dataset.

    Each item is a per-trajectory dict of shape ``(T, ...)``. Used to exercise
    the slicer without needing a real HDF5 file.
    """

    def __init__(self, num_traj: int = 4, T: int = 100):
        self.num_traj = num_traj
        self.T = T

    def __len__(self) -> int:
        return self.num_traj

    def get_seq_length(self, i: int) -> int:
        return self.T

    def __getitem__(self, i: int) -> dict:
        return {
            'pixels': torch.randn(self.T, 3, 32, 32),
            'proprio': torch.randn(self.T, 4),
            'state': torch.randn(self.T, 8),
            'actions': torch.randn(self.T, 2),         # primitive 2-D actions
        }


def _build_slicer(seed: int = 0) -> HWMTrajSlicerDataset:
    base = _MockTrajDataset(num_traj=4, T=100)
    return HWMTrajSlicerDataset(
        base,
        l2_n_waypoints=5,        # paper §B.3
        seg_min_raw=25,          # paper §B.3
        seg_max_raw=70,          # paper §B.3
        frameskip=5,             # paper §B.3
        max_chunk_len_dwm=14,    # Decisions §1.5
        seed=seed,
    )


def test_output_shapes():
    ds = _build_slicer(seed=0)
    item = ds[0]
    assert item['pixels'].shape == (5, 3, 32, 32)        # N, C, H, W
    assert item['proprio'].shape == (5, 4)
    assert item['state'].shape == (5, 8)
    # act_chunked: (N-1=4, L_max=14, A_dwm = frameskip*A_raw = 5*2 = 10)
    assert item['act_chunked'].shape == (4, 14, 10)
    assert item['action_mask'].shape == (4, 14)
    assert item['action_mask'].dtype == torch.bool


def test_mask_consistency():
    """Padded positions (mask=False) must contain zeros in act_chunked.

    Real positions (mask=True) need not be zero (they hold real action
    data — the mock dataset draws from randn so the prob of all-zero is
    effectively zero).
    """
    ds = _build_slicer(seed=42)
    item = ds[0]
    chunks = item['act_chunked']
    mask = item['action_mask']
    pad_zeros = chunks[~mask]
    assert torch.allclose(pad_zeros, torch.zeros_like(pad_zeros)), (
        'Padded action positions must be zero.'
    )


def test_different_seeds_produce_different_segments():
    a = _build_slicer(seed=0)[0]
    b = _build_slicer(seed=1)[0]
    # Different RNG → at least one of (pixels, proprio, state) should differ
    # across the two sliced items (they sample different waypoint indices).
    same = (
        torch.equal(a['pixels'], b['pixels'])
        and torch.equal(a['proprio'], b['proprio'])
    )
    assert not same, 'Different seeds should yield different waypoint slices.'


def test_len_equals_eligible_count():
    base = _MockTrajDataset(num_traj=4, T=100)
    ds = HWMTrajSlicerDataset(
        base,
        l2_n_waypoints=5,
        seg_min_raw=25,
        seg_max_raw=70,
        frameskip=5,
        max_chunk_len_dwm=14,
        seed=0,
    )
    # All four trajectories are >= seg_min_raw + 1 = 26 → all eligible.
    assert len(ds) == 4


if __name__ == '__main__':
    test_output_shapes()
    test_mask_consistency()
    test_different_seeds_produce_different_segments()
    test_len_equals_eligible_count()
    print('all dataset tests passed')
