"""Integration tests for ``stable_worldmodel.wm.hwm.HWM``.

Uses a mock PreJEPA-shaped L1 (``_MockPreJEPA``) so we can exercise the
full HWM forward path (encode -> action_encoder -> high-level predictor
-> criterion_high) without loading any heavy DINOv2 weights. Tensor shapes
match the real Push-T config but at a small P=16 for speed.

The L2 predicts the FROZEN L1 latent ``z = E(s)`` at 384-d (paper §2.5
Eq. 1): ``emb_l2`` is an alias of ``pixels_emb`` and the predictor I/O is
384-d (768 is the ViT body's internal width only).

Runs both under pytest and as a plain script:

    cd baselines/stable_worldmodel
    uv run python -m pytest tests/test_hwm_module.py -v
    # or:
    uv run python tests/test_hwm_module.py
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stable_worldmodel.wm.hwm import (
    HWM,
    ActionEncoder,
    HighLevelPredictor,
)


# -----------------------------------------------------------------------------
# Mock PreJEPA
# -----------------------------------------------------------------------------


class _MockPreJEPA(nn.Module):
    """Tiny stand-in for ``stable_worldmodel.wm.PreJEPA``.

    Mimics the two methods HWM actually consumes:

      - ``encode(info, prefix=None)`` -> populates ``info['pixels_emb']``
        (and ``info['emb']``) with a tensor of shape (B, T, P, 384). The
        real PreJEPA.encode does much more (extra encoders, action fusion,
        caching) but HWM.encode only reads ``pixels_emb``.

      - ``rollout(info, action_sequence)`` -> not exercised in this test
        (would be needed for ``HWM.get_cost``); a placeholder is provided
        so that any downstream assertion on attribute existence passes.

    Carries one trainable Parameter so the freeze-on-init logic
    (``requires_grad_(False)``) has something to flip — and so the
    ``parameters()`` iterator returns a non-empty list to verify against.
    """

    def __init__(self, P: int = 16, D: int = 384):
        super().__init__()
        self.P = P
        self.D = D
        # One parameter that the freeze test will check.
        self.dummy = nn.Parameter(torch.zeros(1))
        # An nn.Linear with dropout to confirm eval() actually disables
        # training-mode side-effects.
        self.dropout = nn.Dropout(p=0.5)
        self.lin = nn.Linear(D, D)

    def encode(
        self, info: dict, emb_keys=None, prefix: str | None = None
    ) -> dict:
        """Populate info with a (B, T, P, 384) pixels_emb tensor.

        ``emb_keys`` is accepted (and ignored) to match the real
        ``PreJEPA.encode`` signature that ``HWM.encode`` calls with.
        """
        pixels = info['pixels']                                  # (B, T, 3, H, W)
        B, T = pixels.shape[:2]
        emb = torch.randn(
            B, T, self.P, self.D, device=pixels.device, dtype=pixels.dtype
        )
        info['pixels_emb'] = emb                                 # (B, T, P, 384)
        info['emb'] = emb                                        # match PreJEPA layout
        return info

    def rollout(self, info: dict, action_sequence: torch.Tensor) -> dict:
        """Stub rollout that fabricates a 'predicted_pixels_emb'.

        Not exercised in this test file (HWM.get_cost would call it). Kept
        here so the mock is shape-faithful for any future test additions.
        """
        B, S, T_act = action_sequence.shape[:3]
        # Pretend the rollout returns S predicted patch-token frames per env.
        info['predicted_pixels_emb'] = torch.randn(
            B, S, T_act, self.P, self.D,
            device=action_sequence.device, dtype=action_sequence.dtype,
        )
        return info


# -----------------------------------------------------------------------------
# Builders
# -----------------------------------------------------------------------------


def _build_hwm(P: int = 16, N: int = 5) -> HWM:
    """Construct a small HWM matching the real Push-T API.

    Uses paper-pinned widths (in_dim=384, emb_dim=768, heads=12,
    dim_head=64) but a reduced ViT depth/MLP for speed. Architecture is
    shape-faithful: the L2 predicts the frozen 384-d L1 latent.
    """
    l1 = _MockPreJEPA(P=P, D=384)
    a_psi = ActionEncoder(
        z_dim=8,
        action_dim=10,
        max_chunk_len=14,
        depth=2,
        heads=8,
        emb_dim=384,
        mlp_dim=1024,
    )
    p2 = HighLevelPredictor(
        num_waypoints=N,
        num_patches=P,
        in_dim=384,          # frozen L1 latent dim (predict/target)
        emb_dim=768,         # L2 ViT internal width (paper §B.3)
        depth=2,             # reduced (paper: 10)
        heads=12,
        mlp_dim=768,         # reduced (paper: 3072)
        dim_head=64,
        z_dim=8,
        z_emb_hidden=768,
        dropout=0.0,
    )
    return HWM(
        l1=l1,
        action_encoder=a_psi,
        l2_predictor=p2,
        history_size=3,
        num_waypoints=N,
        max_chunk_dwm_steps=14,
        z_dim=8,
        gamma_tf=1.0,
        gamma_roll=0.0,
    )


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_freeze_on_init() -> None:
    """L1 parameters must have requires_grad=False after HWM.__init__."""
    hwm = _build_hwm()
    for name, p in hwm.l1.named_parameters():
        assert not p.requires_grad, (
            f'L1 param {name} has requires_grad=True after HWM.__init__'
        )


def test_l1_stays_in_eval_after_train() -> None:
    """``HWM.train(True)`` must keep L1 in eval mode (architecture doc §5.5).

    The trainable submodules (action_encoder, l2_predictor) should switch
    to train mode; only L1 stays frozen+eval.
    """
    hwm = _build_hwm()
    # Sanity: L1 starts in eval.
    assert hwm.l1.training is False

    hwm.train(True)
    assert hwm.l1.training is False, (
        'L1 left eval mode after HWM.train(True)'
    )
    # The HWM wrapper itself should be in training mode...
    assert hwm.training is True
    # ... and so should each trainable child.
    assert hwm.action_encoder.training is True
    assert hwm.l2_predictor.training is True


def test_encode_returns_emb_and_emb_l2() -> None:
    """``HWM.encode`` populates 'emb' and 'emb_l2' (= frozen 384-d latent)."""
    hwm = _build_hwm(P=16, N=5)
    hwm.eval()

    info = {
        'pixels': torch.randn(2, 5, 3, 224, 224),
    }
    info = hwm.encode(info)

    assert 'emb' in info, "HWM.encode did not produce 'emb'"
    assert 'emb_l2' in info, "HWM.encode did not produce 'emb_l2'"
    assert info['emb'].shape == (2, 5, 16, 384), info['emb'].shape
    # emb_l2 is the frozen 384-d L1 latent (alias of pixels_emb), not 768.
    assert info['emb_l2'].shape == (2, 5, 16, 384), info['emb_l2'].shape


def test_predict_high_shape() -> None:
    """``HWM.predict_high`` matches HighLevelPredictor's contract (384-d)."""
    hwm = _build_hwm(P=16, N=5)
    hwm.eval()

    z_l2 = torch.randn(2, 5, 16, 384)
    l = torch.randn(2, 4, 8)
    with torch.no_grad():
        y = hwm.predict_high(z_l2, l)
    assert y.shape == (2, 4, 16, 384), y.shape


def test_rollout_high_end_to_end() -> None:
    """``HWM.rollout_high`` ties encode + action_encoder + predict_high."""
    hwm = _build_hwm(P=16, N=5)
    hwm.eval()

    info = {
        'pixels': torch.randn(2, 5, 3, 224, 224),
    }
    action_chunks = torch.randn(2, 4, 14, 10)                    # (B, N-1, L_max, A)
    pad_mask = torch.ones(2, 4, 14, dtype=torch.bool)            # all-real

    with torch.no_grad():
        info = hwm.rollout_high(info, action_chunks, pad_mask)

    assert info['emb_l2'].shape == (2, 5, 16, 384)
    assert info['z_macro'].shape == (2, 4, 8)
    assert info['predicted_emb_l2'].shape == (2, 4, 16, 384)


def test_criterion_high_returns_grad_scalar() -> None:
    """``HWM.criterion_high`` returns a scalar with grad enabled in train mode.

    The scalar must require grad (so the optimizer can step on
    action_encoder + l2_predictor).
    """
    hwm = _build_hwm(P=16, N=5)
    hwm.train(True)

    info = {
        'pixels': torch.randn(2, 5, 3, 224, 224),
    }
    action_chunks = torch.randn(2, 4, 14, 10)
    pad_mask = torch.ones(2, 4, 14, dtype=torch.bool)
    info = hwm.rollout_high(info, action_chunks, pad_mask)

    loss = hwm.criterion_high(info)
    assert loss.ndim == 0, f'expected scalar, got shape {tuple(loss.shape)}'
    assert loss.requires_grad, 'criterion_high output does not require grad'

    # Backprop should hit at least one trainable submodule's parameters.
    loss.backward()
    n_with_grad = sum(
        1
        for p in hwm.l2_predictor.parameters()
        if p.grad is not None and p.grad.abs().sum().item() > 0
    )
    assert n_with_grad > 0, 'no l2_predictor params received non-zero grads'

    # And L1 params must remain grad-free (frozen).
    for p in hwm.l1.parameters():
        assert p.grad is None, (
            "L1 param received a grad during HWM training step — freeze leaked"
        )


if __name__ == '__main__':
    test_freeze_on_init()
    print('  - test_freeze_on_init: OK')
    test_l1_stays_in_eval_after_train()
    print('  - test_l1_stays_in_eval_after_train: OK')
    test_encode_returns_emb_and_emb_l2()
    print('  - test_encode_returns_emb_and_emb_l2: OK')
    test_predict_high_shape()
    print('  - test_predict_high_shape: OK')
    test_rollout_high_end_to_end()
    print('  - test_rollout_high_end_to_end: OK')
    test_criterion_high_returns_grad_scalar()
    print('  - test_criterion_high_returns_grad_scalar: OK')
    print('[hwm.HWM] all tests passed.')
