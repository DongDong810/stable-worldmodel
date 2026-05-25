"""Production-HWM integration test for ``HierarchicalSolver`` sliding window.

The ``test_hwm_hierarchical_solver.py`` tests use a tiny ``_MockHWM`` whose
``predict_high`` accepts any N. The real ``HighLevelPredictor`` asserts
``N == num_waypoints``; this test exercises the post-fix sliding-window
code path (review C-2 / C-3) with a real ``HWM`` wrapping a mock L1.

The L2 predicts the FROZEN 384-d L1 latent (paper §2.5 Eq. 1) — so the
``z_init_l2`` / ``z_goal_l2`` / ``z_subgoal`` latents are all 384-d.
"""

from __future__ import annotations

import numpy as np
import torch
from gymnasium.spaces import Box
from torch import nn

from stable_worldmodel.policy import PlanConfig
from stable_worldmodel.solver.hierarchical import HierarchicalSolver
from stable_worldmodel.wm.hwm import (
    HWM,
    ActionEncoder,
    HighLevelPredictor,
)


class _MockPreJEPAForSolver(nn.Module):
    """L1 stand-in: encode produces (B, T, P, 384); rollout produces
    predicted_pixels_emb (B, S, T, P, 384) consumed by HWM.get_cost.
    """

    def __init__(self, P: int = 16, D: int = 384):
        super().__init__()
        self.P = P
        self.D = D
        self.dummy = nn.Parameter(torch.zeros(1))

    def encode(
        self, info: dict, emb_keys=None, prefix: str | None = None
    ) -> dict:
        # ``emb_keys`` accepted (ignored) to match the real PreJEPA.encode
        # signature that HWM.encode calls with.
        pixels = info['pixels']
        if pixels.dim() == 3:
            B, H, W = pixels.shape
            T = 1
        elif pixels.dim() == 4:
            B, T, H, W = pixels.shape
        elif pixels.dim() == 5:
            B, T, C, H, W = pixels.shape
        else:
            B = pixels.shape[0]
            T = 1
        emb = torch.randn(B, T, self.P, self.D, dtype=torch.float32)
        info['pixels_emb'] = emb
        info['emb'] = emb
        return info

    def rollout(self, info: dict, action_sequence: torch.Tensor) -> dict:
        # action_sequence: (B, S, h, A) when called from HWM.get_cost.
        # Produce a (B, S, h, P, 384) predicted stream so terminal
        # slicing in HWM.get_cost works.
        if action_sequence.dim() == 4:
            B, S, h, A = action_sequence.shape
            pred = torch.randn(B, S, h, self.P, self.D)
        else:
            # (B, h, A) flat call.
            B, h, A = action_sequence.shape
            pred = torch.randn(B, h, self.P, self.D)
        info['predicted_pixels_emb'] = pred
        return info


def _build_real_hwm(
    P: int = 16,
    num_waypoints: int = 5,
    z_dim: int = 8,
    in_dim: int = 384,
    emb_dim: int = 768,
):
    l1 = _MockPreJEPAForSolver(P=P, D=in_dim)
    action_encoder = ActionEncoder(
        action_dim=10, max_chunk_len=14,
        emb_dim=384, depth=2, heads=8, mlp_dim=1024,
        z_dim=z_dim, head_hidden=1024, dropout=0.0,
    )
    l2_predictor = HighLevelPredictor(
        num_waypoints=num_waypoints,
        num_patches=P,
        in_dim=in_dim,                  # frozen L1 latent dim (predict/target)
        emb_dim=emb_dim,                # L2 ViT internal width
        depth=2, heads=4, mlp_dim=128, dim_head=emb_dim // 4,
        z_dim=z_dim, z_emb_hidden=emb_dim, dropout=0.0,
    )
    return HWM(
        l1=l1,
        action_encoder=action_encoder,
        l2_predictor=l2_predictor,
        history_size=3,
        num_waypoints=num_waypoints,
        max_chunk_dwm_steps=14,
        z_dim=z_dim,
    )


def _make_plan_cfg(horizon: int, action_block: int = 1):
    # PlanConfig is a frozen dataclass — HierarchicalSolver.configure calls
    # dataclasses.replace() on it, which requires a real dataclass instance.
    return PlanConfig(
        horizon=horizon, receding_horizon=horizon, action_block=action_block
    )


def test_high_costable_sliding_window_no_crash():
    """C-2 fix: _HighCostable.get_cost must NOT crash on N!=num_waypoints.

    Builds a real HighLevelPredictor inside HWM, then runs a single HIGH CEM
    iteration. With the pre-fix code, HighLevelPredictor.forward asserts
    ``N == num_waypoints == 5`` and the loop crashed at the first step
    (it fed N=1).
    """
    torch.manual_seed(0)
    P, z_dim, in_dim = 16, 8, 384
    B = 2
    hwm = _build_real_hwm(P=P, num_waypoints=5, z_dim=z_dim, in_dim=in_dim)
    solver = HierarchicalSolver(
        model=hwm,
        high_solver=dict(
            num_samples=4, topk=2, n_steps=1, var_scale=1.0, var_ema=0.9, seed=0,
            horizon=2,
        ),
        low_solver=dict(
            num_samples=4, topk=2, n_steps=1, var_scale=1.0, var_ema=0.8, seed=0,
        ),
        z_dim=z_dim,
        device='cpu',
    )

    primitive_action_space = Box(low=-1.0, high=1.0, shape=(1, 10), dtype=np.float32)
    # action_block=1 keeps the LOW CEM action_dim at A=10 for shape clarity.
    plan_cfg = _make_plan_cfg(horizon=3, action_block=1)
    solver.configure(action_space=primitive_action_space, n_envs=B, config=plan_cfg)

    info = {
        # L2 latents are the FROZEN 384-d L1 latent (in_dim), not 768.
        'z_init_l2': torch.randn(B, P, in_dim),
        'z_goal_l2': torch.randn(B, P, in_dim),
        # pixels needed for LOW CEM's HWM.get_cost path.
        'pixels': torch.randn(B, 3, 3, 224, 224),
    }
    out = solver.solve(info)

    # Solver returned a primitive plan of correct shape.
    assert out['actions'].shape == (B, 3, 10), (
        f"expected (B={B}, predh=3, A=10); got {out['actions'].shape}"
    )
    assert not torch.isnan(out['actions']).any()
    # z_subgoal extraction (C-3) ran the predictor at N=5; shape preserved
    # in the 384-d frozen-latent space.
    assert out['z_subgoal'].shape == (B, P, in_dim)
    # z_macro is in macro-action space (8-d), not action_block-inflated (40-d).
    # Confirms C-4 fix: HIGH solver got action_block=1 internally.
    assert out['z_macro'].shape == (B, 2, z_dim), (
        f'C-4 regression: HIGH macro plan should be ({B}, 2, {z_dim}); '
        f"got {out['z_macro'].shape}"
    )


if __name__ == '__main__':
    test_high_costable_sliding_window_no_crash()
    print('production-HWM HierarchicalSolver smoke test passed')
