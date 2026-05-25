"""Tensor-shape tests for ``hwm.module.HighLevelPredictor``.

Runs both under pytest and as a plain script:

    cd baselines/stable_worldmodel
    uv run python -m pytest tests/test_hwm_high_level_predictor.py -v
    # or:
    uv run python tests/test_hwm_high_level_predictor.py

Notes on dimension choices:
    * The L2 predicts the FROZEN L1 latent ``z = E(s)`` at ``in_dim=384``
      (paper §2.5 Eq. 1). ``emb_dim=768`` is the ViT body's INTERNAL width
      only (paper §B.3); the predictor maps 384<->768 via ``in_embed`` /
      ``out_head``. So both the input and the output are 384-d.
    * Real Push-T config has P=256, depth=10, mlp_dim=3072 — heavy. We use
      P=16, depth=2, reduced mlp_dim here; shape semantics are identical.
"""

from __future__ import annotations

import torch

from stable_worldmodel.wm.hwm import HighLevelPredictor


def _build_predictor(P: int = 16, N: int = 5) -> HighLevelPredictor:
    """Instantiate HighLevelPredictor with paper-pinned dims at small P.

    We keep in_dim=384 (frozen L1 latent), emb_dim=768 / heads=12 /
    dim_head=64 (paper Table 7) but reduce depth and mlp_dim so the test
    runs quickly. Architecture is identical in shape semantics.
    """
    return HighLevelPredictor(
        num_waypoints=N,
        num_patches=P,
        in_dim=384,          # frozen L1 latent dim (predict/target)
        emb_dim=768,         # L2 ViT internal width (paper §B.3)
        depth=2,             # smoke-test reduced (paper: 10)
        heads=12,            # paper Table 7
        mlp_dim=768,         # smoke-test reduced (paper: 3072)
        dim_head=64,         # Decisions §1.5
        z_dim=8,             # Decisions §1.1
        z_emb_hidden=768,    # Decisions §1.5
        dropout=0.0,
        residual=True,
        predictor_ln=True,
    )


def test_output_shape() -> None:
    """HighLevelPredictor maps (B, N, P, 384) + (B, N-1, 8) -> (B, N-1, P, 384)."""
    pred = _build_predictor(P=16, N=5)
    pred.eval()
    z = torch.randn(2, 5, 16, 384)
    l = torch.randn(2, 4, 8)
    with torch.no_grad():
        y = pred(z, l)
    assert y.shape == (2, 4, 16, 384), f'unexpected output shape: {tuple(y.shape)}'


def test_no_nan_inf() -> None:
    """Output has no NaN / Inf at deterministic init."""
    torch.manual_seed(0)
    pred = _build_predictor(P=16, N=5)
    pred.eval()
    z = torch.randn(2, 5, 16, 384)
    l = torch.randn(2, 4, 8)
    with torch.no_grad():
        y = pred(z, l)
    assert torch.isfinite(y).all(), 'HighLevelPredictor produced NaN or Inf'


def test_grad_flows() -> None:
    """Grad flows from output to all trainable params (in_embed, z_to_emb,
    proj_in, pos_embedding, transformer, final_ln, out_head) in train mode."""
    pred = _build_predictor(P=16, N=5)
    pred.train()
    z = torch.randn(2, 5, 16, 384)
    l = torch.randn(2, 4, 8)
    y = pred(z, l)
    y.sum().backward()
    missing = [
        name for name, p in pred.named_parameters() if p.grad is None
    ]
    assert not missing, f'params with no grad: {missing[:5]}'


def test_causal_mask_respects_temporal_order() -> None:
    """Predictions at frame k must be invariant to changes at frames > k.

    With the (T*P, T*P) lower-triangular block mask, a token at flattened
    position (k, p) attends only to positions (k', _) with k' <= k. So
    perturbing the input at strictly later frames k' > k should not change
    the output at frame k.
    """
    pred = _build_predictor(P=8, N=5)
    pred.eval()
    torch.manual_seed(123)
    z = torch.randn(2, 5, 8, 384)
    l = torch.randn(2, 4, 8)

    with torch.no_grad():
        y_orig = pred(z, l)                                       # (2, 4, 8, 384)

    # Perturb everything at frames > 1: i.e. frames 2, 3, 4 of z, and
    # macro-actions at transitions >= 2 (which are the actions
    # coming OUT OF those later frames).
    z_mod = z.clone()
    z_mod[:, 2:] = torch.randn_like(z_mod[:, 2:]) * 100.0
    l_mod = l.clone()
    l_mod[:, 2:] = torch.randn_like(l_mod[:, 2:]) * 100.0

    with torch.no_grad():
        y_mod = pred(z_mod, l_mod)                                # (2, 4, 8, 384)

    # Outputs at frames 0 and 1 must be unchanged (causal mask).
    diff_early = (y_orig[:, :2] - y_mod[:, :2]).abs().max().item()
    assert diff_early < 1e-4, (
        f'causal mask violated: max abs diff at frames 0..1 = {diff_early}'
    )


def test_residual_path() -> None:
    """With ``residual=True`` the output equals ``z[:, :N-1] + delta``; with
    ``residual=False`` it is just ``delta``. The difference between the two
    (same weights) must therefore be exactly the 384-d input ``z[:, :N-1]``."""
    torch.manual_seed(0)
    pred_res = _build_predictor(P=8, N=5)
    pred_no_res = _build_predictor(P=8, N=5)
    # Copy weights so only the residual flag differs.
    pred_no_res.load_state_dict(pred_res.state_dict())
    pred_no_res.residual = False

    pred_res.eval()
    pred_no_res.eval()
    z = torch.randn(2, 5, 8, 384)
    l = torch.randn(2, 4, 8)

    with torch.no_grad():
        y_res = pred_res(z, l)
        y_no = pred_no_res(z, l)

    # The two should differ by exactly z[:, :N-1] (residual in the 384-d
    # in_dim space).
    expected_diff = z[:, : 5 - 1]
    actual_diff = y_res - y_no
    err = (actual_diff - expected_diff).abs().max().item()
    assert err < 1e-4, f'residual path differs from z[:, :N-1] by {err}'


if __name__ == '__main__':
    test_output_shape()
    print('  - test_output_shape: OK')
    test_no_nan_inf()
    print('  - test_no_nan_inf: OK')
    test_grad_flows()
    print('  - test_grad_flows: OK')
    test_causal_mask_respects_temporal_order()
    print('  - test_causal_mask_respects_temporal_order: OK')
    test_residual_path()
    print('  - test_residual_path: OK')
    print('[hwm.HighLevelPredictor] all tests passed.')
