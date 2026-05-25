"""Synthetic-data smoke test for ``HierarchicalSolver``.

Builds a tiny mock HWM with ``predict_high`` and ``get_cost`` so we can
exercise the full two-stage CEM flow without loading a real DINO-WM
checkpoint.
"""

from __future__ import annotations

import numpy as np
import torch
from gymnasium.spaces import Box
from torch import nn

from stable_worldmodel.policy import PlanConfig
from stable_worldmodel.solver.hierarchical import HierarchicalSolver


class _MockHWM(nn.Module):
    """Tiny stand-in for HWM with the exact methods HierarchicalSolver calls."""

    def __init__(self, P: int = 4, D: int = 16, A: int = 2, z_dim: int = 8):
        super().__init__()
        self.P = P
        self.D = D
        self.A = A
        self.z_dim = z_dim
        # Need at least one parameter for CEMSolver dtype detection.
        self._lin_high = nn.Linear(z_dim, P * D)
        self._lin_low = nn.Linear(A, P * D)

    # HighLevelPredictor interface ---------------------------------------
    def predict_high(self, z: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
        # z: (B, N, P, D), l: (B, N-1, z_dim) -> (B, N-1, P, D)
        B, Nm1, z_dim = l.shape
        flat = self._lin_high(l)                              # (B, N-1, P*D)
        flat = flat.reshape(B, Nm1, self.P, self.D)
        # Residual to make the predictor look identity-like for short horizons.
        return flat + z[:, :Nm1]

    # Costable interface (LOW level) -------------------------------------
    def get_cost(
        self,
        info_dict: dict,
        action_candidates: torch.Tensor,
    ) -> torch.Tensor:
        # action_candidates: (B, S, h, A); info has 'z_subgoal' of shape (B, S, P, D).
        B, S, h, A = action_candidates.shape
        a_flat = action_candidates.reshape(B * S, h, A)
        # Trivial dynamics: project last action to (P, D) and sum L1 vs subgoal.
        last = a_flat[:, -1]                                  # (B*S, A)
        proj = self._lin_low(last).reshape(B, S, self.P, self.D)
        z_sub = info_dict['z_subgoal']                        # (B, S, P, D)
        if z_sub.dim() == 3:
            z_sub = z_sub.unsqueeze(1).expand(B, S, *z_sub.shape[1:])
        return (proj - z_sub).abs().sum(dim=(2, 3))           # (B, S)


def _make_plan_cfg(horizon: int):
    # PlanConfig is a frozen dataclass — HierarchicalSolver.configure calls
    # dataclasses.replace() on it, which requires a real dataclass instance.
    return PlanConfig(horizon=horizon, receding_horizon=horizon, action_block=1)


def test_hierarchical_solver_returns_correct_shapes():
    torch.manual_seed(0)
    P, D, A, z_dim = 4, 16, 2, 8
    B = 2
    hwm = _MockHWM(P=P, D=D, A=A, z_dim=z_dim)

    solver = HierarchicalSolver(
        model=hwm,
        high_solver=dict(
            num_samples=8, topk=2, n_steps=2, var_scale=1.0, seed=0,
            horizon=2,
        ),
        low_solver=dict(
            num_samples=8, topk=2, n_steps=2, var_scale=1.0, seed=0,
        ),
        z_dim=z_dim,
        device='cpu',
    )

    primitive_action_space = Box(low=-1.0, high=1.0, shape=(1, A), dtype=np.float32)
    plan_cfg = _make_plan_cfg(horizon=3)            # predh = 3
    solver.configure(action_space=primitive_action_space, n_envs=B, config=plan_cfg)

    # Pre-encoded latents to skip mock encode wiring.
    info = {
        'z_init_l2': torch.randn(B, P, D),
        'z_goal_l2': torch.randn(B, P, D),
    }
    out = solver.solve(info)

    assert 'actions' in out
    actions = out['actions']
    assert actions.shape == (B, 3, A), (
        f'expected actions shape (B={B}, predh=3, A={A}); got {actions.shape}'
    )
    assert not torch.isnan(actions).any()
    assert 'z_subgoal' in out
    assert out['z_subgoal'].shape == (B, P, D)
    assert 'z_macro' in out
    assert out['z_macro'].shape == (B, 2, z_dim)


if __name__ == '__main__':
    test_hierarchical_solver_returns_correct_shapes()
    print('hierarchical solver smoke test passed')
