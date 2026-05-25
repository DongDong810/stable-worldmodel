"""Hierarchical (two-stage) CEM planner for HWM.

Implements the SWM ``Solver`` Protocol but composes two flat ``CEMSolver``s
internally — one over macro-action sequences ``l_{1:H} in R^{H x z_dim}``,
one over primitive actions ``a_{1:h} in R^{h x A}``.

Algorithm (paper §2.3, Table 10):

    1. Encode current obs (``info_dict['pixels']``) and goal
       (``info_dict['pixels_goal']``) via frozen L1 + projector ->
       z_1_l2, z_g_l2 in R^{P x 768}.

    2. HIGH-level CEM (``predH`` macro-actions, |z|=z_dim):
            cost = || z_g_l2 - P^(2)(l_{1:H}; z_1_l2)[..., -1, :, :] ||_1
       outputs l*_{1:predH}.

    3. Subgoal extraction:
            tilde_z_1 = P^(2)(l*_{1:1}; z_1_l2)   (B, P, 768)
       stash into ``info_dict['z_subgoal']``.

    4. LOW-level CEM (``predh`` primitive actions) on the wrapped HWM:
            cost = || tilde_z_1 - projector(P^(1)(a_{1:h}; z_1)) ||_1
       outputs a*_{1:predh}.

    5. Return primitive plan (consumed by ``WorldModelPolicy``).

The HIGH-level cost is computed via an internal ``_HighCostable`` adapter
since the two levels operate in different action spaces; see architecture
doc §5.3.
"""

from __future__ import annotations

import dataclasses
from copy import deepcopy
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box

from .cem import CEMSolver
from .solver import Costable  # noqa: F401  -- Protocol typing reference


class _HighCostable:
    """Internal adapter that exposes a ``Costable`` surface for HIGH CEM.

    HIGH CEM samples macro-action sequences ``(B, S, predH, z_dim)`` and
    asks "what is the L1-norm distance between the L2 predictor's terminal
    state and the goal latent?".

    Autoregressive rollout (paper §2.3, ``P^(2)(l_{1:H}; z_1)``):
        ``HighLevelPredictor`` is a causal transformer over N waypoint
        slots — slot k's output is causally a function of slots ``0..k``
        only. Under teacher-forced training slot k therefore learns the
        transition "predict waypoint k+1 given the *real* waypoints 0..k";
        each slot learns a DIFFERENT conditional.

        To roll the predictor out H macro-steps from ``z_1`` we grow the
        context one slot at a time::

            z_seq = [z_1, _, _, _, _]            # slot 0 = real init
            for k in 0..H-1:
                l_seq[k]   = cand[k]
                pred       = P^(2)(z_seq, l_seq) # read slot k
                z_seq[k+1] = pred[k]             # feed prediction forward
            terminal = pred[H-1]

        Step k reads predictor slot k — the slot trained for the (k+1)-th
        waypoint — conditioned on the real init plus the k predictions
        accumulated so far. Every step is evaluated at the slot and
        context depth it actually saw in training.

    History (fixed 2026-05-21):
        An earlier implementation collapsed this into a single-token Markov
        loop that read slot 0 on EVERY step (``z_{k+1}=predict(z_k,l_k)``,
        slot 0 only, other slots replicated/zeroed). Slot 0 is trained
        exclusively on the real segment-start waypoint, so every step past
        the first fed it an out-of-distribution predicted latent and
        discarded the causal context the transformer was built to use.
        With ``predH=4`` (paper Table 10 d=50) the terminal-latent error
        compounded to ~3x the teacher-forced error and Push-T eval
        collapsed to ~12%. See ``baselines/README.md`` (2026-05-21 entry).

    This adapter is constructed and held by ``HierarchicalSolver``; it is
    NOT a public class.
    """

    def __init__(self, hwm) -> None:
        self.hwm = hwm
        # CEMSolver introspects ``model.parameters()`` for dtype detection.
        self.parameters = hwm.parameters

    def get_cost(
        self,
        info_dict: dict,                 # has 'z_init_l2' (B, S, P, 768) and 'z_goal_l2' (B, S, P, 768)
        action_candidates: torch.Tensor,  # (B, S, predH, z_dim)
    ) -> torch.Tensor:                    # (B, S)
        """Growing-context autoregressive HIGH-level rollout cost.

        Implements ``P^(2)(l_{1:H}; z_1)`` (paper §2.3) by growing the
        causal context one waypoint slot per macro-step::

            z_seq = [z_1, _, _, _, _]            # slot 0 = real init
            for k in range(H):
                l_seq[k]   = cand[k]
                pred       = P^(2)(z_seq, l_seq) # full N-slot forward
                z_seq[k+1] = pred[k]             # read slot k, feed forward
            terminal = pred[H-1]
            cost     = ||terminal - z_goal||_1

        Step k reads predictor slot k — the slot teacher-forced to predict
        the (k+1)-th waypoint — conditioned on the real init plus the k
        predictions accumulated so far. Each slot is evaluated at exactly
        the position and context depth it saw in training.

        Args:
            info_dict: must contain 'z_init_l2' (B, S, P, 768) and
                'z_goal_l2' (B, S, P, 768) — both populated by the
                HierarchicalSolver before HIGH CEM is invoked.
            action_candidates: (B, S, predH, z_dim) macro-actions.
                ``predH`` must satisfy ``1 <= predH <= N-1`` (the
                HighLevelPredictor has exactly ``N-1`` output slots).

        Returns:
            (B, S) terminal L1-norm cost.
        """
        z_init = info_dict['z_init_l2']                       # (B, S, P, D)
        z_goal = info_dict['z_goal_l2']                       # (B, S, P, D)
        B, S, P, D = z_init.shape
        H = action_candidates.shape[2]
        z_dim = action_candidates.shape[3]

        Bp = B * S
        N = getattr(self.hwm, 'num_waypoints', 5)
        assert 1 <= H <= N - 1, (
            f'predH={H} out of range: HighLevelPredictor has N-1={N - 1} '
            f'output slots (N={N}), so predH must be in [1, {N - 1}].'
        )

        cand = action_candidates.reshape(Bp, H, z_dim)        # (Bp, H, z_dim)

        # z_seq: full N-slot waypoint sequence. Slot 0 = real init, all
        # other slots start as a copy of the init and get overwritten by
        # predictions as the rollout grows. l_seq: N-1 macro-action slots,
        # zero-padded; slot k is filled just before the k-th forward pass.
        z_seq = (
            z_init.reshape(Bp, P, D)
            .unsqueeze(1)
            .expand(Bp, N, P, D)
            .contiguous()
        )                                                     # (Bp, N, P, D)
        l_seq = torch.zeros(
            Bp, N - 1, z_dim, dtype=cand.dtype, device=cand.device,
        )                                                     # (Bp, N-1, z_dim)

        pred = None
        for k in range(H):
            l_seq[:, k] = cand[:, k]                          # fill slot k macro
            pred = self.hwm.predict_high(z_seq, l_seq)        # (Bp, N-1, P, D)
            z_seq[:, k + 1] = pred[:, k]                      # slot k -> next init

        terminal = pred[:, H - 1].reshape(B, S, P, D)         # (B, S, P, D)
        cost = (terminal - z_goal).abs().sum(
            dim=tuple(range(2, terminal.ndim))
        )                                                     # (B, S)
        return cost


class HierarchicalSolver:
    """Two-stage CEM planner. Holds two ``CEMSolver`` instances internally.

    Implements ``Solver`` Protocol surface:
        ``configure``, ``action_dim``, ``n_envs``, ``horizon``, ``solve``.
    """

    def __init__(
        self,
        model,                              # HWM instance
        high_solver: dict | None = None,    # CEMSolver kwargs for HIGH (predH, S, K, iters, var)
        low_solver: dict | None = None,     # CEMSolver kwargs for LOW
        z_dim: int = 8,                     # Decisions §1.1
        device: str | torch.device = 'cpu',
    ) -> None:
        """
        Args:
            model: a ``HWM`` instance providing the L1+L2 forward primitives.
            high_solver: kwargs for the HIGH CEMSolver (num_samples,
                topk, n_steps, var_scale). Action space is synthetic
                Box(shape=(z_dim,)).
            low_solver: kwargs for the LOW CEMSolver (num_samples,
                topk, n_steps, var_scale). Action space inherits the
                env's primitive action space.
            z_dim: macro-action latent dim. Decisions §1.1.
            device: torch device for solver internal tensors.
        """
        self.model = model
        self.z_dim = z_dim
        self.device = device

        high_kwargs = dict(high_solver or {})
        low_kwargs = dict(low_solver or {})

        # `horizon` is NOT a CEMSolver constructor kwarg — it lives on
        # PlanConfig and is consumed at .configure() time. Stash it
        # separately so it overrides the LOW PlanConfig.horizon for HIGH.
        self._high_horizon = high_kwargs.pop('horizon', None)
        self._low_horizon = low_kwargs.pop('horizon', None)

        # `device` may appear in both the top-level kwarg AND the sub-dicts
        # (from hierarchical_cem.yaml high_solver.device / low_solver.device).
        # Pop from sub-dicts to avoid "multiple values for keyword argument"
        # when CEMSolver is constructed; use the sub-dict value if present.
        _high_device = high_kwargs.pop('device', device)
        _low_device = low_kwargs.pop('device', device)

        self._high_kwargs = high_kwargs
        self._low_kwargs = low_kwargs

        self._high_costable = _HighCostable(model)
        # LOW CEM uses HWM directly (calls hwm.get_cost via Costable).
        # ``tag`` only labels the diagnostic heartbeat in stdout (HIGH/LOW).
        self._low = CEMSolver(
            model=model, device=_low_device, tag='LOW', **low_kwargs
        )
        self._high = CEMSolver(
            model=self._high_costable,
            device=_high_device,
            tag='HIGH',
            **high_kwargs,
        )

        self._configured = False

    # ----- Solver Protocol surface ----------------------------------------

    def configure(
        self,
        *,
        action_space: gym.Space,            # primitive action space (Box(2,))
        n_envs: int,
        config: Any,                        # PlanConfig
    ) -> None:
        """Configure both child solvers.

        - LOW solver gets the real ``action_space`` and the caller's
          ``config`` (its ``horizon`` becomes ``predh``).
        - HIGH solver gets a synthetic ``Box(low=-inf, high=inf, shape=(1, z_dim))``
          and a cloned ``config`` whose ``horizon`` is overridden by
          ``high_solver.horizon`` if provided.
        """
        self._n_envs = n_envs
        self._config = config

        # LOW: real action space, real config (horizon = predh).
        self._low.configure(
            action_space=action_space,
            n_envs=n_envs,
            config=config,
        )

        # HIGH: synthetic Box action space of shape (1, z_dim), so that
        # CEMSolver._action_dim = z_dim (CEMSolver does prod(shape[1:])).
        high_action_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(1, self.z_dim),
            dtype=np.float32,
        )
        # HIGH's predH comes from `high_solver.horizon` in cfg (popped at
        # __init__ time). Fall back to PlanConfig.high_horizon (if user
        # passed one) else inherit predh.
        high_horizon = self._high_horizon
        if high_horizon is None:
            high_horizon = getattr(config, 'high_horizon', config.horizon)

        # PlanConfig is a frozen dataclass — use dataclasses.replace() to
        # build a modified copy rather than direct attribute assignment.
        _cfg_overrides = {}
        if hasattr(config, 'horizon'):
            _cfg_overrides['horizon'] = int(high_horizon)
        # HIGH macro-actions have no frameskip grouping — action_block=1
        # (Review C-4 fix). The LOW solver retains the caller's action_block
        # (=frameskip for Push-T) since primitive actions DO group.
        if hasattr(config, 'action_block'):
            _cfg_overrides['action_block'] = 1
        high_config = dataclasses.replace(config, **_cfg_overrides)
        self._high.configure(
            action_space=high_action_space,
            n_envs=n_envs,
            config=high_config,
        )
        self._configured = True

    def __call__(self, *args, **kwargs) -> dict:
        """Make solver callable, forwarding to solve() (mirrors CEMSolver)."""
        return self.solve(*args, **kwargs)

    @property
    def action_dim(self) -> int:
        """Primitive action dim (executed by env). Equals ``low.action_dim``."""
        return self._low.action_dim

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def horizon(self) -> int:
        """LOW-level horizon (predh) — the executed plan length."""
        return self._low.horizon

    @torch.inference_mode()
    def solve(
        self,
        info_dict: dict,
        init_action: torch.Tensor | None = None,
    ) -> dict:
        """Run the two-stage CEM planner.

        Args:
            info_dict: dict carrying current obs ('pixels' etc.) AND goal
                obs ('pixels_goal' etc.). The goal keys are produced by
                ``WorldModelPolicy`` per its standard convention.
            init_action: optional warm-start primitive plan, shape
                ``(B, predh, A)``. Used by LOW solver only; HIGH solver
                is cold-started each replan since the subgoal recomputes.

        Returns:
            dict with at minimum:
                'actions'   : (B, predh, A)         primitive plan
                'z_macro'   : (B, predH, z_dim)     macro plan
                'z_subgoal' : (B, P, 768)           subgoal latent
                'high_costs', 'costs' : lists for logging
        """
        # 1. Encode current obs + goal via frozen L1 + projector.
        # We follow PreJEPA's convention: keys with no suffix are "current",
        # keys with '_goal' suffix are the target. WorldModelPolicy does
        # the goal-side encode separately; here we accept either an already
        # encoded ``z_init_l2`` / ``z_goal_l2`` tensor in info_dict (from
        # WorldModelPolicy.process) OR we encode here.
        info_dict = self._ensure_encoded(info_dict)
        z_init_l2 = info_dict['z_init_l2']                    # (B, P, 768)
        z_goal_l2 = info_dict['z_goal_l2']                    # (B, P, 768)
        B, P, D = z_init_l2.shape

        # 2. HIGH CEM. CEMSolver expands info_dict to (B, S, ...); we
        # therefore add the leading samples-axis at expand-time and pass
        # raw (B, P, D) tensors. CEMSolver's expansion code handles tensors
        # by ``unsqueeze(1).expand(B, S, ...)``.
        high_info = {
            'z_init_l2': z_init_l2,
            'z_goal_l2': z_goal_l2,
        }
        high_out = self._high.solve(high_info)
        z_macro = high_out['actions']                         # (B, predH, 1*z_dim)
        # Reshape (B, predH, 1*z_dim) -> (B, predH, z_dim).
        if z_macro.ndim == 3 and z_macro.shape[-1] != self.z_dim:
            z_macro = z_macro.reshape(B, -1, self.z_dim)

        # 3. Subgoal extraction: tilde_z_1 = P^(2)(l*_{1:1}; z_1_l2).
        # Paper §2.3: "the first L2 prediction ~z_1 = P^(2)(l*_1; z_1)" is
        # used as the L1 subgoal. This is a single-step prediction of z_1
        # from z_init via the first macro-action l*_1.
        #
        # We mirror _HighCostable.get_cost: read position 0 of the L2 ViT
        # (causally isolated; matches training distribution exactly where
        # position 0 always saw a real (z_0, l_0) pair).
        l_first = z_macro[:, :1].to(z_init_l2.device)         # (B, 1, z_dim)
        N = getattr(self.model, 'num_waypoints', 5)
        z_in = z_init_l2.unsqueeze(1).expand(B, N, P, D).contiguous()
        l_pad = torch.zeros(
            B, N - 1, self.z_dim, dtype=l_first.dtype, device=l_first.device,
        )
        l_pad[:, 0] = l_first[:, 0]                            # position 0 macro
        with torch.inference_mode():
            pred = self.model.predict_high(z_in, l_pad)       # (B, N-1, P, D)
        z_subgoal = pred[:, 0]                                # position 0 output

        # 4. LOW CEM with the subgoal latent.
        low_info = {k: v for k, v in info_dict.items()}
        low_info['z_subgoal'] = z_subgoal
        low_out = self._low.solve(low_info, init_action=init_action)

        return {
            'actions': low_out['actions'],                    # (B, predh, A)
            'costs': low_out.get('costs', []),
            'high_costs': high_out.get('costs', []),
            'z_macro': z_macro,
            'z_subgoal': z_subgoal,
            'mean': low_out.get('mean', []),
            'var': low_out.get('var', []),
        }

    # ----- helpers --------------------------------------------------------

    def _ensure_encoded(self, info_dict: dict) -> dict:
        """If z_init_l2 / z_goal_l2 missing, run model.encode() to populate.

        Caller may pre-encode for efficiency (avoid re-running L1 each
        replan); otherwise we encode here.
        """
        if 'z_init_l2' in info_dict and 'z_goal_l2' in info_dict:
            return info_dict
        if 'pixels' not in info_dict:
            raise KeyError(
                "info_dict must carry either ('pixels', 'pixels_goal') for "
                "encoding or ('z_init_l2', 'z_goal_l2') pre-encoded."
            )
        # Move all tensors to the model's device before encoding.
        # WorldModelPolicy passes CPU tensors; flat CEMSolver would move them
        # at expand-time, but we need to encode before we reach CEMSolver.
        model_device = next(self.model.parameters()).device
        info_dict = {
            k: v.to(model_device) if torch.is_tensor(v) else v
            for k, v in info_dict.items()
        }
        # Encode current observations.
        cur_info = {k: v for k, v in info_dict.items()
                    if not k.startswith('goal')}
        cur_info = self.model.encode(cur_info)
        emb_l2 = cur_info['emb_l2']                           # (B, T, P, 768)
        z_init_l2 = emb_l2[:, -1] if emb_l2.ndim == 4 else emb_l2
        info_dict['z_init_l2'] = z_init_l2

        # Encode goal observations.
        # World stores goal pixels under key 'goal' (not 'pixels_goal').
        # Remap 'goal' -> 'pixels' so HWM.encode can consume it normally.
        if 'goal' not in info_dict:
            raise KeyError(
                "info_dict must carry 'goal' (goal pixels, shape B,T,3,H,W) "
                "— populated by WorldModelPolicy from World._evaluate_from_dataset."
            )
        goal_info = {'pixels': info_dict['goal']}
        goal_info = self.model.encode(goal_info)
        emb_l2_goal = goal_info['emb_l2']                     # (B, T, P, 768)
        z_goal_l2 = emb_l2_goal[:, -1] if emb_l2_goal.ndim == 4 else emb_l2_goal
        info_dict['z_goal_l2'] = z_goal_l2
        return info_dict


__all__ = ['HierarchicalSolver']
