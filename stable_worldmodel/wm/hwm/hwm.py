"""Hierarchical World Model (Zhang et al. 2026) on top of DINO-WM (PreJEPA).

Wraps a frozen :class:`stable_worldmodel.wm.PreJEPA` (= DINO-WM L1) and adds:

    - :class:`L2VisualProjector` : Linear lift 384 -> 768
    - :class:`ActionEncoder`     : A_psi (transformer + CLS + MLP head)
    - :class:`HighLevelPredictor`: P^(2) (75M ViT, paper Table 7)

Training (this class' ``criterion_high``) only updates the new modules; the
frozen L1 chain (encoder, predictor, extra_encoders) stays in ``eval()`` with
``requires_grad=False`` (architecture doc §5.5).

Mirrors the PLDM/LeWM API surface (encode / predict / rollout / get_cost) so
that ``HierarchicalSolver`` can call ``get_cost`` through the same
``Costable`` Protocol that ``CEMSolver`` already consumes.

Paper sections:
    §2.3   E_1, E_2 cost forms
    §2.5   Eq. 1 — high-level teacher-forced loss
    §B.3   Push-T architecture and hyperparameters

Decisions doc:
    §1.1   z_dim = 8
    §1.2   ActionEncoder dims
    §1.3   No proprio loss at L2 (Push-T)
    §1.5   L2 ViT dim_head, max_chunk_dwm_steps, projector
    §1.8   history_size = 3 (matches public DINO-WM Push-T ckpt)
    §5.1   Choice (b): apply the trainable L2 projector to L1 predicted output
           in low-level cost (don't pseudo-invert).
    §5.5   Triple-locked freezing of L1.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from .module import ActionEncoder, HighLevelPredictor


class HWM(nn.Module):
    """Hierarchical World Model wrapping a frozen DINO-WM (PreJEPA) L1.

    Implements the ``Costable`` Protocol (``criterion`` + ``get_cost``) so
    it can serve as the world model for ``CEMSolver`` at the LOW level
    inside ``HierarchicalSolver``. The HIGH-level cost is computed inline
    in ``HierarchicalSolver``; see architecture doc §5.3.

    L1 freezing (architecture doc §5.5):
      1. ``__init__`` calls ``self.l1.requires_grad_(False)`` and
         ``self.l1.eval()``.
      2. :meth:`train` is overridden so ``self.l1`` always stays in
         ``eval()`` regardless of parent ``train()``/``eval()`` calls.
      3. The training script must additionally exclude ``l1.parameters()``
         from optimizer param groups — third defence at trainer-build time.
    """

    def __init__(
        self,
        l1: nn.Module,                         # frozen DINO-WM (PreJEPA)
        action_encoder: ActionEncoder,         # A_psi
        l2_predictor: HighLevelPredictor,      # P^(2)
        history_size: int = 3,                 # Decisions §1.8
        num_waypoints: int = 5,                # paper §B.3 (N = 5)
        max_chunk_dwm_steps: int = 14,         # Decisions §1.5 (= 70 / 5)
        z_dim: int = 8,                        # Decisions §1.1
        gamma_tf: float = 1.0,                 # paper Table 7 (Push-T)
        gamma_roll: float = 0.0,               # paper Table 7 (Push-T)
    ) -> None:
        """
        Args:
            l1: pretrained PreJEPA (DINO-WM) module. Will be frozen in place
                via ``requires_grad_(False)`` and ``eval()``. Optimizer
                construction at the trainer level must additionally exclude
                ``l1.parameters()`` (architecture doc §5.5).
            action_encoder: A_psi instance (already constructed).
            l2_predictor: P^(2) instance (already constructed). Predicts the
                frozen L1 latent E(s) directly; the 384<->768 mapping is
                internal to it (in_embed / out_head).
            history_size: L1 history window length (DINO-WM convention,
                query-exclusive). For Push-T = 3 (Decisions §1.8).
            num_waypoints: number of waypoints N per chunk. Paper §B.3 N=5.
            max_chunk_dwm_steps: max action chunk length in dwm-steps.
                Paper §B.3 raw = [25, 70] frames; with frameskip=5 -> [5, 14]
                dwm-steps. L_max = 14 (Decisions §1.5).
            z_dim: latent macro-action dim. Decisions §1.1: 8 for Push-T.
            gamma_tf: teacher-forcing loss weight. Paper Table 7 Push-T = 1.0.
            gamma_roll: rollout loss weight. Paper Table 7 Push-T = 0.0
                (skip rollout loss for Push-T HWM).
        """
        super().__init__()
        self.l1 = l1
        self.action_encoder = action_encoder
        self.l2_predictor = l2_predictor

        self.history_size = history_size
        self.num_waypoints = num_waypoints
        self.max_chunk_dwm_steps = max_chunk_dwm_steps
        self.z_dim = z_dim
        self.gamma_tf = gamma_tf
        self.gamma_roll = gamma_roll

        # === Triple-locked freeze of L1 (architecture doc §5.5).
        # (1) requires_grad=False on every L1 parameter.
        self.l1.requires_grad_(False)
        # (2) eval() — disables dropout / BN running-stats updates.
        self.l1.eval()

    # -------------------------------------------------------------------------
    # train()/eval() override — keep L1 frozen+eval regardless of mode.
    # Mirrors baselines/dino_wm/models/hwm.py:HierarchicalWorldModel.train.
    # -------------------------------------------------------------------------

    def train(self, mode: bool = True) -> 'HWM':
        """Override so L1 always stays in eval() (architecture doc §5.5).

        Args:
            mode: whether to set the *trainable* HWM submodules to train mode.

        Returns:
            self.
        """
        super().train(mode)
        self.l1.eval()
        return self

    # -------------------------------------------------------------------------
    # Public API (encode / predict / rollout / criterion / get_cost) — parity
    # with PLDM / LeWM / PreJEPA naming conventions.
    # -------------------------------------------------------------------------

    def encode(self, info: dict, prefix: str | None = None) -> dict:
        """Frozen-L1 encode + L2 lift.

        Mutates ``info`` in place and returns it. After the call, ``info``
        carries both the L1 patch latents under ``'emb'`` and the lifted L2
        latents under ``'emb_l2'``. Any extra keys produced by L1 (e.g.
        ``pixels_emb``, ``action_emb``, etc.) are also kept untouched.

        Args:
            info: dict with at least ``'pixels'`` of shape (B, T, 3, H, W),
                plus any other keys consumed by ``l1.extra_encoders``
                (proprio / action / ...). When a non-empty ``prefix`` is
                provided it is forwarded to ``l1.encode`` so multi-target
                callers (e.g. goal encoding) can write to a different key.
            prefix: optional prefix forwarded to ``l1.encode`` so the same
                method can encode goals or other named buffers.

        Returns:
            ``info`` with two new keys added:
                ``info['emb']``    : (B, T, P, 384) — L1 patch latents
                                     (under ``f'{target}'`` if non-default
                                     target was used by L1.encode; we use
                                     the default ``'emb'`` here).
                ``info['emb_l2']`` : (B, T, P, 384) — L2 latents = an alias
                                     of the frozen L1 ``'pixels_emb'``.

        Notes:
          * The L1 encode call runs under the frozen submodule's existing
            ``torch.no_grad()`` boundary (PreJEPA._encode_image already
            ``.detach()``s its DINOv2 output) so we do not need an outer
            ``no_grad`` wrapper here. The projector is trainable and lives
            outside the L1 boundary.
        """
        # === L1 encode — skip extra_encoders (proprio/action): downstream only
        # uses pixels_emb (the DINOv2-only stream), not the fused emb.
        # emb_keys=[] avoids KeyError on missing proprio/action in HWM batches.
        info = (
            self.l1.encode(info, emb_keys=[], prefix=prefix)
            if prefix is not None
            else self.l1.encode(info, emb_keys=[])
        )

        # === L2 latent = the FROZEN L1 patch latents (paper §2.5 Eq. 1:
        # the L2 predicts z = E(s)). 'emb_l2' is an alias of the DINOv2-only
        # 'pixels_emb' stream — NOT a separately-projected space. The
        # trainable L2VisualProjector was removed (it concentrated 72% of
        # variance into 5 dims and caused predictor copy-collapse — see
        # docs/diagnosis/hwm_planner_rootcause.md §13). The 384<->768 mapping
        # now lives inside HighLevelPredictor (in_embed / out_head).
        pixels_emb = info['pixels_emb']                          # (B, T, P, 384)
        info['emb_l2'] = pixels_emb                              # (B, T, P, 384)

        return info

    def predict_high(
        self,
        z_l2: Tensor,                # (B, N, P, 384)  frozen L1 latents
        l: Tensor,                   # (B, N-1, z_dim)
    ) -> Tensor:                     # (B, N-1, P, 384)
        """One forward pass of P^(2) (teacher-forced).

        Args:
            z_l2: frozen L1 patch latents at the N waypoint frames.
            l: latent macro-actions for the N-1 transitions.

        Returns:
            Predicted next-waypoint patch latents, one per input transition.
        """
        return self.l2_predictor(z_l2, l)

    def predict_low(
        self,
        emb: Tensor,                 # (B, T, P, 384)
        action: Tensor,              # (B, T, A=10)
    ) -> Tensor:                     # (B, T, P, 384)
        """Teacher-forced single-step L1 predict (passthrough to PreJEPA).

        Note: PreJEPA's ``predict`` consumes the action-fused embedding
        (``info['emb']`` after ``replace_action_in_embedding``) directly,
        not a separate ``(emb, action)`` pair. This passthrough is kept for
        API parity but actual L1 rollouts go through ``rollout_low`` /
        ``self.l1.rollout``.
        """
        raise NotImplementedError(
            'predict_low is API-parity only; use rollout_low / self.l1.rollout '
            'for L1 forward passes during planning.'
        )

    def rollout_high(
        self,
        info: dict,                  # has 'pixels' (B, N, 3, H, W) etc.
        action_chunks_seq: Tensor,   # (B, N-1, L_max, A) — variable-length action chunks
        action_pad_mask: Tensor | None = None,  # (B, N-1, L_max), bool
    ) -> dict:
        """High-level rollout — encode + ActionEncoder + P^(2).

        Mirrors ``PreJEPA.rollout`` style: encodes the observations, runs
        the modules in sequence, and writes intermediate / predicted tensors
        back into the ``info`` dict.

        Args:
            info: dict with ``'pixels'`` of shape (B, N, 3, H, W). Will be
                augmented with the encoded and predicted latents.
            action_chunks_seq: variable-length primitive-action chunks
                between consecutive waypoints, padded to ``max_chunk_dwm_steps``.
                Shape ``(B, N-1, L_max, A)``.
            action_pad_mask: bool mask of shape ``(B, N-1, L_max)`` with
                True at real positions. If None, all positions are real
                (i.e. all chunks are full length L_max).

        Returns:
            ``info`` augmented with:
                ``info['emb']``         : (B, N, P, 384)  L1 patch latents
                ``info['emb_l2']``      : (B, N, P, 384)  L2 latents (= frozen
                                          L1 'pixels_emb')
                ``info['z_macro']``     : (B, N-1, z_dim) latent macro-actions
                ``info['predicted_emb_l2']``: (B, N-1, P, 384) P^(2) outputs
        """
        # === Encode observations (frozen L1 -> 384; emb_l2 = frozen latent).
        info = self.encode(info)
        emb_l2 = info['emb_l2']                                  # (B, N, P, 384)
        B, N, P, _ = emb_l2.shape

        # === Build pad mask (default: every step real).
        if action_pad_mask is None:
            action_pad_mask = torch.ones(
                action_chunks_seq.shape[:3],
                dtype=torch.bool,
                device=action_chunks_seq.device,
            )

        # === Encode action chunks -> latent macro-actions z (paper §B.3).
        z_macro = self.action_encoder(
            action_chunks_seq, action_pad_mask
        )                                                        # (B, N-1, z_dim)
        info['z_macro'] = z_macro

        # === High-level predictor — teacher-forced next-waypoint prediction.
        predicted = self.predict_high(emb_l2, z_macro)           # (B, N-1, P, 384)
        info['predicted_emb_l2'] = predicted

        return info

    # Keys that PreJEPA.rollout knows how to consume. HWM-specific keys
    # like 'z_subgoal' / 'emb_l2' / 'z_macro' must NOT be forwarded — they
    # are not L1-shaped and PreJEPA's per-key tensor slicing breaks on them
    # (review I-4).
    _L1_PASSTHROUGH_KEYS = (
        'pixels', 'proprio', 'action', 'state', 'id', 'step_idx',
        # PreJEPA also writes encoded keys back to info; safe to forward
        # if already present (it will just be re-overwritten).
        'emb', 'pixels_emb', 'proprio_emb', 'action_emb',
    )

    def rollout_low(
        self,
        info: dict,                  # 'pixels' (B, S, T, 3, H, W) etc.
        action_sequence: Tensor,     # (B, S, T, A=10)
    ) -> dict:
        """Frozen-L1 rollout. Thin wrapper around ``self.l1.rollout(...)``.

        Used by ``HierarchicalSolver``'s LOW-level CEM via :meth:`get_cost`.
        Per Decisions §5.1 the *predicted* L1 latents are subsequently
        lifted to 768 by ``self.l2_projector`` inside :meth:`get_cost`.

        We strip HWM-specific keys (``z_subgoal``, ``emb_l2``, ...) before
        delegating so PreJEPA's per-key tensor slicing logic doesn't trip
        on them (review I-4).
        """
        l1_info = {
            k: v for k, v in info.items() if k in self._L1_PASSTHROUGH_KEYS
        }
        l1_out = self.l1.rollout(l1_info, action_sequence)
        # Merge L1 outputs (predicted_*_emb etc.) back into the caller's
        # dict so HierarchicalSolver / get_cost can read them.
        for k, v in l1_out.items():
            info[k] = v
        return info

    # -------------------------------------------------------------------------
    # Training losses (paper §2.5 Eq. 1; §B.1 Eq. 2 for L1)
    # -------------------------------------------------------------------------

    def criterion_high(
        self,
        info: dict,                  # carries 'predicted_emb_l2' and 'emb_l2'
    ) -> Tensor:                     # scalar
        """High-level teacher-forced loss (paper Eq. 1).

            L = (1 / (N-1)) * sum_k  || P^(2)((l, z)_{<=k}) - z_{t_{k+1}} ||_1

        Push-T paper Table 7: gamma_tf=1, gamma_roll=0. Computed in the
        frozen 384-d L1 latent space (paper §2.5 Eq. 1: target z = E(s)).
        Targets are detached.

        No proprio loss at L2 for Push-T (Decisions §1.3).

        Args:
            info: dict that has been through :meth:`rollout_high` and so
                carries:
                    ``info['emb_l2']``           : (B, N,   P, 384)
                    ``info['predicted_emb_l2']`` : (B, N-1, P, 384)

        Returns:
            scalar L1-norm loss, mean reduction across all dims, multiplied
            by ``self.gamma_tf``. ``self.gamma_roll == 0`` for Push-T so the
            rollout-loss branch is skipped.
        """
        predicted = info['predicted_emb_l2']                     # (B, N-1, P, 384)
        target = info['emb_l2'][:, 1:].detach()                  # (B, N-1, P, 384)

        # Paper §2.5 Eq. 1 / §B.1 Eq. 2 — L1-norm, mean reduction.
        loss_tf = (predicted - target).abs().mean()              # scalar

        loss = self.gamma_tf * loss_tf
        # gamma_roll == 0 for Push-T (paper Table 7) -> skip rollout branch.
        return loss

    def criterion_low(self, info: dict) -> Tensor:
        """L1 loss — thin wrapper around the frozen L1's own criterion.

        Used as eval/diagnostic only: the L1 chain is frozen so this loss
        does not backprop through L1 weights. Provided for API parity with
        the ``Costable`` Protocol; downstream callers may still invoke it
        for monitoring purposes.
        """
        # PreJEPA.criterion takes (info_dict, action_candidates) but uses
        # action_candidates only as an unused argument; we mirror that
        # signature by passing an action tensor inferred from info if
        # available. For the no-arg eval-only path we fall back to a
        # zero scalar (matches the architecture doc §5 spec for this method).
        return self.l1.criterion(info, info.get('action'))

    # -------------------------------------------------------------------------
    # Costable Protocol surface (consumed by LOW sub-solver of HierarchicalSolver)
    # -------------------------------------------------------------------------

    def get_cost(
        self,
        info_dict: dict,                  # has 'pixels' + 'z_subgoal' (B, S, P, 384)
        action_candidates: Tensor,        # (B, S, h, A=10)
    ) -> Tensor:                          # (B, S)
        """End-to-end LOW-level cost (architecture doc §5.1, choice (b)).

        Steps:
          1. Roll out the frozen L1 with ``action_candidates`` from the
             current observation -> predicted L1 patch latents (B, S, h+T, P, 384).
          2. Take the *terminal* predicted L1 latent. The L2 latent space IS
             the frozen 384-d L1 latent (no projector), so no lift is needed.
          3. Compute L1-norm against ``info_dict['z_subgoal']`` (provided by
             the HierarchicalSolver as the L2-predicted subgoal in 384-d).
             Terminal-only cost (paper §3.1 wording).

        Args:
            info_dict: dict with at least:
                ``'pixels'``     : current observations (B, S, T, 3, H, W) or
                                   the canonical PreJEPA layout for rollout.
                ``'z_subgoal'``  : (B, S, P, 384) — L2-predicted subgoal.
            action_candidates: (B, S, h, A) primitive action sequences.

        Returns:
            ``(B, S)`` tensor of terminal L1-norm costs.

        Note:
            The HIGH-level cost is computed inline in HierarchicalSolver,
            NOT through this method (architecture doc §5.3).
        """
        assert 'z_subgoal' in info_dict, (
            "info_dict must carry 'z_subgoal' (B, S, P, 384) — populated by "
            'HierarchicalSolver before calling LOW-level CEM.'
        )

        # === 1. L1 rollout in 384-d. PreJEPA.rollout writes
        # 'predicted_pixels_emb' (the visual stream) into info_dict.
        info_dict = self.rollout_low(info_dict, action_candidates)
        predicted_l1 = info_dict['predicted_pixels_emb']         # (B, S, T_full, P, 384)

        # === 2. Terminal predicted L1 latent. The L2 latent space IS the
        # frozen 384-d L1 latent (no projector), so no lift is needed.
        terminal_l2 = predicted_l1[:, :, -1]                     # (B, S, P, 384)

        # === 3. L1-norm cost against the L2-predicted subgoal (384-d).
        z_subgoal = info_dict['z_subgoal']                       # (B, S, P, 384)
        cost = (terminal_l2 - z_subgoal).abs().sum(
            dim=tuple(range(2, terminal_l2.ndim))
        )                                                        # (B, S)
        return cost


__all__ = ['HWM']
