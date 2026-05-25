"""Tensor-shape and mask-respect tests for ``hwm.module.ActionEncoder``.

Runs both under pytest and as a plain script:

    cd baselines/stable_worldmodel
    uv run python -m pytest tests/test_hwm_action_encoder.py -v
    # or:
    uv run python tests/test_hwm_action_encoder.py
"""

from __future__ import annotations

import torch

from stable_worldmodel.wm.hwm import ActionEncoder


def _build_encoder() -> ActionEncoder:
    """Construct the ActionEncoder with Decisions §1.1 / §1.2 defaults."""
    return ActionEncoder(
        z_dim=8,
        action_dim=10,
        max_chunk_len=14,
        depth=2,
        heads=8,
        emb_dim=384,
        mlp_dim=1024,
    )


def _make_inputs(seed: int = 0):
    """Build a batched action chunk + a varied-length mask.

    Returns:
        action_chunks : (B=2, N-1=4, L_max=14, A=10)
        pad_mask      : (B=2, N-1=4, L_max=14)
            row 0,0 fully True (length 14)
            row 0,1 first 7 True
            row 0,2 first 1 True
            row 0,3 first 10 True
            row 1,0 fully True (length 14)
            row 1,1 first 5 True
            row 1,2 first 7 True
            row 1,3 first 12 True
    """
    torch.manual_seed(seed)
    B, Nm1, L_max, A = 2, 4, 14, 10
    action_chunks = torch.randn(B, Nm1, L_max, A)

    pad_mask = torch.zeros(B, Nm1, L_max, dtype=torch.bool)
    real_lens = [
        [14, 7, 1, 10],
        [14, 5, 7, 12],
    ]
    for b in range(B):
        for n in range(Nm1):
            pad_mask[b, n, : real_lens[b][n]] = True
    return action_chunks, pad_mask


def test_output_shape() -> None:
    """ActionEncoder maps (B, N-1, L_max, A) -> (B, N-1, z_dim)."""
    enc = _build_encoder()
    enc.eval()
    actions, mask = _make_inputs(seed=42)
    with torch.no_grad():
        z = enc(actions, mask)
    assert z.shape == (2, 4, 8), f'unexpected output shape: {tuple(z.shape)}'


def test_no_nan_inf() -> None:
    """Output has no NaN / Inf at deterministic init."""
    enc = _build_encoder()
    enc.eval()
    actions, mask = _make_inputs(seed=123)
    with torch.no_grad():
        z = enc(actions, mask)
    assert torch.isfinite(z).all(), 'ActionEncoder produced NaN or Inf'


def test_pad_mask_respected() -> None:
    """Flipping values at fully-padded positions does not change the output.

    For row (b=0, n=2) the mask has only position 0 as real; positions 1..13
    are padded. Replacing those padded positions with arbitrary new values
    must yield exactly the same z for that row.
    """
    enc = _build_encoder()
    enc.eval()
    actions, mask = _make_inputs(seed=7)

    with torch.no_grad():
        z_orig = enc(actions, mask)

    # Pick the row with only one real position: (b=0, n=2). real_len = 1 means
    # positions 1..13 are padded (mask=False).
    actions_modified = actions.clone()
    actions_modified[0, 2, 1:, :] = (
        actions_modified[0, 2, 1:, :] + 1000.0
    )  # huge perturbation in padded region

    with torch.no_grad():
        z_mod = enc(actions_modified, mask)

    # The modified row must be identical to the original row.
    diff_modified_row = (z_orig[0, 2] - z_mod[0, 2]).abs().max().item()
    assert diff_modified_row < 1e-6, (
        f'mask is being violated: padded-position change leaks into z '
        f'(max abs diff at row [0, 2] = {diff_modified_row}).'
    )

    # Other rows should change because we did not touch them — no assertion
    # needed there; the point is just that the *masked* row is unchanged.


def test_full_mask_no_pad() -> None:
    """All-True mask (no padding anywhere) still produces correct shape."""
    enc = _build_encoder()
    enc.eval()
    torch.manual_seed(0)
    actions = torch.randn(2, 4, 14, 10)
    mask = torch.ones(2, 4, 14, dtype=torch.bool)
    with torch.no_grad():
        z = enc(actions, mask)
    assert z.shape == (2, 4, 8)
    assert torch.isfinite(z).all()


if __name__ == '__main__':
    # Plain-script fallback (when pytest is unavailable).
    test_output_shape()
    print('  - test_output_shape: OK')
    test_no_nan_inf()
    print('  - test_no_nan_inf: OK')
    test_pad_mask_respected()
    print('  - test_pad_mask_respected: OK')
    test_full_mask_no_pad()
    print('  - test_full_mask_no_pad: OK')
    print('[hwm.ActionEncoder] all tests passed.')
