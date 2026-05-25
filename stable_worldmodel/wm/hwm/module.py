"""Submodules for the Hierarchical World Model (HWM).

Defines:
    ActionEncoder (A_psi)  : transformer + CLS + MLP head producing the
                             latent macro-action z of dim ``z_dim``.
    HighLevelPredictor     : 75M ViT predicting next-waypoint patch latents
                             auto-regressively, conditioned on z. Predicts in
                             the FROZEN L1 latent dim (``in_dim``); the wider
                             ``emb_dim`` is the ViT's internal width only.

Paper fidelity note (2026-05-21):
    The L2 predicts ``z = E(s)`` — the frozen shared L1 encoder output
    (paper §2.5 Eq. 1; ``hwm_paper_notes.md`` §3). An earlier port added a
    separate trainable ``L2VisualProjector`` (384→768) and predicted that
    projected space; it concentrated 72% of variance into 5 dims and caused
    the predictor copy-collapse. Removed — the 384↔768 mapping now lives
    inside ``HighLevelPredictor`` (``in_embed`` / ``out_head``). See
    ``docs/diagnosis/hwm_planner_rootcause.md`` §13.

Paper reference: Zhang et al. 2026, "Hierarchical Planning with Latent World
Models", §B.3 (Push-T architecture) + Table 7 (hyperparameters).

Decisions reference (paper-silent values):
    docs/hwm_dino_wm_decisions_outside_paper.md
        §1.1 z_dim = 8
        §1.2 ActionEncoder dims (depth=2, heads=8, emb_dim=384, mlp_dim=1024)
        §1.5 L2 ViT dim_head = 64, z_emb_hidden = 768, max_chunk_len = 14
        §1.6 query-frame action zero-padding

Algorithmic ground truth:
    baselines/dino_wm/models/hwm_posterior.py:ActionChunkPosterior  (ActionEncoder)
    baselines/dino_wm/models/hwm_l2_predictor.py:L2Predictor        (HighLevelPredictor)
    (deprecated prototype, re-derived here for the SWM port).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor


# -----------------------------------------------------------------------------
# ActionEncoder  (A_psi)
# -----------------------------------------------------------------------------


class ActionEncoder(nn.Module):
    """A_psi : variable-length primitive-action chunk -> z (latent macro-action).

    Paper §B.3 (Push-T) specifies a transformer-based action encoder with a
    CLS token whose final hidden state is passed through an MLP head. Paper
    is silent on depth, heads, embedding dim, MLP dim — Decisions §1.2 pins:

        depth = 2
        heads = 8
        emb_dim = 384
        mlp_dim = 1024
        dropout = 0.1
        head_hidden = 1024  (2-layer MLP head: emb_dim -> head_hidden -> z_dim)

    Per-step action dim ``A`` for Push-T = 5 frameskip * 2-D primitive = 10
    (paper §B.3). z_dim = 8 (Decisions §1.1).

    Variable-length chunks (5..14 dwm-steps, paper §B.3) are right-padded to
    L_max = 14 and a boolean mask is consumed by attention so CLS does not
    see padded positions (Decisions §1.4 chooses pad-and-mask over resample).

    Architecture (ASCII):

        action_chunks : (B, N-1, L_max, A)
        pad_mask      : (B, N-1, L_max)   bool  True = real, False = pad

           ┌── flatten (B, N-1) -> M = B*(N-1) ─────────────────────────────┐
           │                                                                │
           │ tokens = Linear(A, emb_dim)(actions)         (M, L_max, E)     │
           │ cls    = learned param                       (1, 1, E)         │
           │ x      = concat([cls, tokens]) + pos_embed   (M, 1+L_max, E)   │
           │                                                                │
           │ for _ in range(depth):                                         │
           │     x = TransformerEncoderLayer(                                │
           │             x, src_key_padding_mask=~mask_with_cls)            │
           │                                                                │
           │ z_cls = LayerNorm(x[:, 0])                   (M, E)            │
           │ z     = LayerNorm(MLP_head(z_cls))           (M, z_dim)        │
           │                                                                │
           └── unflatten -> (B, N-1, z_dim) ────────────────────────────────┘

    Notes:
      * No KL term and no prior network: per paper §2.5 Eq. 1, z is
        deterministic and the only signal flowing into A_psi is the L2
        prediction loss (paper §B.3 / Decisions doc §1.2 prose).
      * A final ``LayerNorm(z_dim)`` is applied to the macro-action output
        (not just the CLS hidden state) so z_macro stays at a bounded
        ~N(0,1) scale — matching the HWM_PLDM reference and the HIGH-CEM
        sampling prior. See ``__init__`` for the full rationale.
      * CLS attends to all real positions and is itself never masked.
      * The deprecated prototype lives at
        ``baselines/dino_wm/models/hwm_posterior.py:ActionChunkPosterior``;
        this is its re-derivation in the SWM style.
    """

    def __init__(
        self,
        action_dim: int = 10,        # paper §B.3 (5 frameskip * 2-D primitives)
        max_chunk_len: int = 14,     # Decisions §1.5 (= 70 / 5)
        emb_dim: int = 384,          # Decisions §1.2
        depth: int = 2,              # Decisions §1.2
        heads: int = 8,              # Decisions §1.2
        mlp_dim: int = 1024,         # Decisions §1.2
        z_dim: int = 8,              # Decisions §1.1
        head_hidden: int = 1024,     # Decisions §1.2 (2-layer MLP head)
        dropout: float = 0.1,        # Decisions §1.2
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.max_chunk_len = max_chunk_len
        self.emb_dim = emb_dim
        self.z_dim = z_dim

        # Per-step action token projection  (A -> emb_dim).
        self.token_proj = nn.Linear(action_dim, emb_dim)

        # Learned CLS token (paper §B.3: "CLS token through MLP head").
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Learned positional embedding for [CLS, t_0, ..., t_{L_max-1}].
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 1 + max_chunk_len, emb_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Pre-LN transformer stack. Pre-LN ("norm_first=True") matches the
        # PreJEPA/lewm Block convention in
        # stable_worldmodel/wm/lewm/module.py:Block (norm-then-attn order).
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=depth
        )
        # Final LayerNorm on the CLS hidden state before the MLP head.
        # Pre-LN transformers normally end without a final LN; we add one to
        # stabilize the CLS representation that drives the MLP head, matching
        # the deprecated prototype.
        self.final_ln = nn.LayerNorm(emb_dim)

        # 2-layer MLP head: emb_dim -> head_hidden -> z_dim.
        self.head = nn.Sequential(
            nn.Linear(emb_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, z_dim),
        )

        # LayerNorm on the macro-action OUTPUT (z_dim). Keeps z_macro at a
        # bounded ~N(0,1)-per-coordinate scale so the HIGH-CEM cold-start
        # prior N(0, var_scale) matches the trained distribution by
        # construction. Without it the unconstrained MLP-head output drifted
        # to per-dim std ~46 / mean ±112 -> CEM searched a region ~90x too
        # small (root-cause wall #1). Mirrors the HWM_PLDM reference
        # PosteriorContinuous.mu_ln (`misc.py:148,178` — nn.LayerNorm(z_dim)
        # applied to the posterior mean).
        self.z_ln = nn.LayerNorm(z_dim)

    def forward(
        self,
        action_chunks: Tensor,        # (B, N-1, L_max, A)
        pad_mask: Tensor,             # (B, N-1, L_max), bool, True = real
    ) -> Tensor:                      # (B, N-1, z_dim)
        """Encode a batched set of variable-length action chunks.

        Args:
            action_chunks: padded primitive-action chunks, shape
                ``(B, N-1, L_max, A)``. Padded entries can be arbitrary
                values (they are masked from attention).
            pad_mask: boolean mask of shape ``(B, N-1, L_max)`` with True at
                real positions and False at padded positions.

        Returns:
            z: latent macro-actions of shape ``(B, N-1, z_dim)``.
        """
        # === Shape bookkeeping ===
        B, Nm1, L, A = action_chunks.shape
        assert L <= self.max_chunk_len, (
            f'chunk length {L} exceeds max_chunk_len {self.max_chunk_len}'
        )
        assert pad_mask.shape == (B, Nm1, L), (
            f'pad_mask shape {tuple(pad_mask.shape)} != ({B}, {Nm1}, {L})'
        )

        # === Flatten the (B, N-1) batch axes so the transformer sees one
        # chunk per row of size (1 + L, emb_dim). ===
        M = B * Nm1
        x = rearrange(action_chunks, 'b n l a -> (b n) l a')   # (M, L, A)
        mask_flat = rearrange(pad_mask, 'b n l -> (b n) l')    # (M, L)

        # === Token embed + CLS + positional embed. ===
        x = self.token_proj(x)                                  # (M, L, E)
        cls = self.cls_token.expand(M, -1, -1)                  # (M, 1, E)
        x = torch.cat([cls, x], dim=1)                          # (M, 1+L, E)
        x = x + self.pos_embed[:, : 1 + L]                      # (M, 1+L, E)

        # === Build src_key_padding_mask. PyTorch's TransformerEncoder
        # interprets True as "ignore this key". CLS is always real.
        cls_keep = torch.zeros(M, 1, dtype=torch.bool, device=x.device)
        ignore_actions = ~mask_flat.bool()                      # (M, L)
        key_pad = torch.cat([cls_keep, ignore_actions], dim=1)  # (M, 1+L)

        # === Transformer + final LN on CLS. ===
        x = self.transformer(x, src_key_padding_mask=key_pad)   # (M, 1+L, E)
        z_cls = self.final_ln(x[:, 0])                          # (M, E)

        # === MLP head -> z_dim, then LayerNorm the macro-action output. ===
        # The output LayerNorm bounds z_macro to ~N(0,1) per coordinate so
        # the HIGH-CEM N(0, var_scale) prior matches by construction.
        z_flat = self.z_ln(self.head(z_cls))                    # (M, z_dim)

        # === Unflatten back to (B, N-1, z_dim). ===
        z = rearrange(z_flat, '(b n) d -> b n d', b=B, n=Nm1)   # (B, N-1, z)
        return z


# -----------------------------------------------------------------------------
# HighLevelPredictor (P^(2))
# -----------------------------------------------------------------------------


def _patch_causal_mask(num_patches: int, num_frames: int) -> Tensor:
    """Build a (1, 1, T*P, T*P) lower-triangular block mask.

    Identical pattern to ``swm.wm.prejepa.module.Attention.generate_mask_matrix``
    and to the deprecated prototype's
    ``baselines/dino_wm/models/hwm_l2_predictor.py:_patch_causal_mask``. Each
    timestep block is a P×P all-ones; blocks below/on the diagonal are
    all-ones, blocks above are all-zeros — i.e. patches at time k can attend
    to ALL patches at times <= k (not just to the same patch index).

    Args:
        num_patches: P
        num_frames:  T

    Returns:
        mask: ``(1, 1, T*P, T*P)`` with 1 at allowed positions, 0 elsewhere.
    """
    zeros = torch.zeros(num_patches, num_patches)
    ones = torch.ones(num_patches, num_patches)
    rows = []
    for i in range(num_frames):
        row = torch.cat(
            [ones] * (i + 1) + [zeros] * (num_frames - i - 1), dim=1
        )
        rows.append(row)
    mask = torch.cat(rows, dim=0).unsqueeze(0).unsqueeze(0)
    return mask                                                  # (1, 1, T*P, T*P)


class _FeedForward(nn.Module):
    """Pre-LN MLP block — mirrors ``prejepa.module.FeedForward``."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class _CausalAttention(nn.Module):
    """Pre-LN multi-head attention with a precomputed patch-level causal mask.

    Mirrors ``prejepa.module.Attention`` but takes the mask as an instance
    buffer rather than depending on module-level globals — so multiple HWM
    instances at different (P, N) shapes can coexist safely. This matches
    the deprecated prototype's ``_CausalAttention`` (1:1).
    """

    def __init__(
        self,
        dim: int,
        num_patches: int,
        num_frames: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.dropout_p = dropout

        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )
        # Pre-compute boolean attention mask (True = attend, False = mask).
        # Shape (1, 1, T*P, T*P) — broadcast over (B, H).
        # Boolean (vs float additive bias) lets SDPA dispatch to the flash /
        # memory-efficient backend when q/k/v are bf16; a float bias forces the
        # math backend regardless of dtype.
        binary = _patch_causal_mask(num_patches, num_frames)     # (1,1,T*P,T*P), 1=keep
        self.register_buffer(
            'attn_mask_bool', binary.bool(), persistent=False
        )

    def forward(self, x: Tensor) -> Tensor:                      # (B, T*P, D) -> (B, T*P, D)
        B, N, _ = x.shape
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=-1)                    # 3 x (B, T*P, inner_dim)
        q, k, v = (
            rearrange(t, 'b n (h d) -> b h n d', h=self.heads) for t in qkv
        )                                                        # (B, H, T*P, dim_head)

        # F.scaled_dot_product_attention dispatches to Flash-Attention or
        # xFormers memory-efficient attention (PyTorch 2.x), which avoids
        # materialising the full (B, H, N, N) attention matrix — critical for
        # N = T*P = 1280 at batch=128. Boolean mask (vs float bias) keeps
        # flash/mem-eff backends accessible under bf16 autocast.
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=self.attn_mask_bool[:, :, :N, :N],
            dropout_p=self.dropout_p if self.training else 0.0,
        )                                                        # (B, H, T*P, dim_head)
        out = rearrange(out, 'b h n d -> b n (h d)')              # (B, T*P, inner_dim)
        return self.to_out(out)                                   # (B, T*P, D)


class _Transformer(nn.Module):
    """Stack of (CausalAttention + FeedForward) with residuals.

    Mirrors ``prejepa.module.Transformer`` but parameterizes the (P, T) at
    construction time so multiple instances coexist (HWM L2 may use a
    different (P, N) than the L1 ViT).
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_patches: int,
        num_frames: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _CausalAttention(
                            dim=dim,
                            num_patches=num_patches,
                            num_frames=num_frames,
                            heads=heads,
                            dim_head=dim_head,
                            dropout=dropout,
                        ),
                        _FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:                      # (B, T*P, D) -> (B, T*P, D)
        for attn, ff in self.layers:
            x = attn(x) + x                                      # residual
            x = ff(x) + x                                        # residual
        return self.norm(x)


class HighLevelPredictor(nn.Module):
    """P^(2) : 75M ViT for waypoint-latent prediction (paper §B.3, Table 7).

    Paper-pinned dims (Table 7, Push-T row):
        depth = 10
        emb_dim = 768
        mlp_dim = 3072
        heads = 12
        dim_head = 64               (Decisions §1.5: 768 / 12 = 64)
        context_T = 5 waypoints     (paper §B.3, query-inclusive)

    Sequence layout. Per the deprecated prototype
    (``baselines/dino_wm/models/hwm_l2_predictor.py:L2Predictor``) the action
    is **NOT** a separate token; instead it is MLP-embedded then
    **concatenated to every patch vector at the corresponding timestep** and
    the resulting (D + z_emb) channels are projected back to D. The
    transformer therefore operates on a flat (B, T*P, D) sequence — the same
    layout as the L1 :class:`prejepa.CausalPredictor`.

    Causal pattern. ``_patch_causal_mask`` builds a (T*P, T*P) lower-triangular
    block-mask: each P×P block on/below the diagonal is all-ones, blocks
    above are all-zeros. So a patch at time k attends to ALL patches at
    times <= k (not just to the same patch index over time). This matches
    ``prejepa.module.Attention.generate_mask_matrix`` exactly.

    Action token convention. The forward pass receives ``z_macro`` of shape
    ``(B, N-1, z_dim)`` (one macro-action per transition). To match the
    predictor's expected ``num_frames = N`` slot count we right-pad with
    one zero step (Decisions §1.6); the causal mask makes the prediction
    at the padded slot loss-irrelevant downstream.

    Output convention. We return predictions at positions 0..N-2 (the N-1
    transitions). Position k predicts the next-waypoint latent at k+1.
    Matches the prototype's ``z_pred_seq = z_pred_full[:, :T2]``.

    Optional residual + final LN follow the L1 ViT idiom (paper Table 7
    "predictor_ln=true", residual=true; Decisions §2.3).
    """

    def __init__(
        self,
        num_waypoints: int = 5,        # paper §B.3 (N=5; same as num_frames)
        num_patches: int = 256,        # 224 / 14 squared
        in_dim: int = 384,             # FROZEN L1 latent dim (DINOv2-S/14) — predict/target dim
        emb_dim: int = 768,            # paper §B.3 — L2 ViT INTERNAL width only
        depth: int = 10,               # paper Table 7
        heads: int = 12,               # paper Table 7
        mlp_dim: int = 3072,           # paper Table 7
        dim_head: int = 64,            # Decisions §1.5
        z_dim: int = 8,                # Decisions §1.1
        z_emb_hidden: int = 768,       # Decisions §1.5
        dropout: float = 0.0,          # Decisions §2.3 (paper silent; L1 default)
        residual: bool = True,         # paper Table 7 (predictor residual)
        predictor_ln: bool = True,     # paper Table 7 (predictor_ln=true)
    ) -> None:
        super().__init__()
        self.num_waypoints = num_waypoints
        self.num_patches = num_patches
        self.in_dim = in_dim
        self.emb_dim = emb_dim
        self.z_dim = z_dim
        self.residual = residual

        # Input embed (in_dim -> emb_dim) and output head (emb_dim -> in_dim).
        # Paper §B.3 "L2 = scaled-up DINO-WM ViT, embed dim 384->768" means
        # the ViT BODY is 768-wide; the prediction TARGET is the frozen L1
        # latent z = E(s) at in_dim=384 (paper §2.5 Eq. 1). So we embed the
        # 384-d latent into the 768-d body and project back to 384-d to
        # predict — the 384<->768 mapping is INTERNAL to the predictor (it
        # cannot shape a free target, unlike the removed L2VisualProjector).
        self.in_embed = nn.Linear(in_dim, emb_dim)
        self.out_head = nn.Linear(emb_dim, in_dim)

        # Action MLP (Decisions §1.5): paper §B.3 says actions are first
        # MLP-embedded; we pin hidden=output=emb_dim.
        # Layout: Linear(z_dim -> z_emb_hidden) -> GELU -> Linear(z_emb_hidden -> emb_dim).
        # Output dim is emb_dim so the per-patch concat doubles channels.
        self.z_to_emb = nn.Sequential(
            nn.Linear(z_dim, z_emb_hidden),
            nn.GELU(),
            nn.Linear(z_emb_hidden, emb_dim),
        )

        # After concat we have (D + emb_dim); project back to D for the body.
        self.proj_in = nn.Linear(emb_dim + emb_dim, emb_dim)

        # Learned positional embedding over flattened (T*P) sequence —
        # mirrors prejepa.CausalPredictor.pos_embedding shape.
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_waypoints * num_patches, emb_dim)
        )
        self.dropout = nn.Dropout(dropout)

        # Transformer body with patch-level causal attention.
        self.transformer = _Transformer(
            dim=emb_dim,
            depth=depth,
            num_patches=num_patches,
            num_frames=num_waypoints,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )

        self.final_ln = (
            nn.LayerNorm(emb_dim) if predictor_ln else nn.Identity()
        )

    def forward(
        self,
        z: Tensor,                     # (B, N, P, in_dim)  frozen L1 latents
        l: Tensor,                     # (B, N-1, z_dim)
    ) -> Tensor:                       # (B, N-1, P, in_dim)
        """Teacher-forced one-step prediction (paper §2.5 Eq. 1).

        Predicts the FROZEN L1 latent ``z = E(s)`` (dim ``in_dim``). The
        wider ``emb_dim`` is the ViT body width only — applied internally
        via ``in_embed`` (in_dim->emb_dim) and ``out_head`` (emb_dim->in_dim).

        Args:
            z: frozen L1 patch latents at the N waypoint frames, shape
                ``(B, N, P, in_dim)``. Frame k is the latent at the k-th
                waypoint; frame N-1 is the query frame.
            l: latent macro-actions for transitions k=0..N-2, shape
                ``(B, N-1, z_dim)``. The rightmost slot (k=N-1) is
                zero-padded internally (Decisions §1.6); causal masking
                drops its prediction from the loss.

        Returns:
            Predicted patch latents at waypoints k+1 for k=0..N-2, shape
            ``(B, N-1, P, in_dim)``.
        """
        B, N, P, D = z.shape
        assert N == self.num_waypoints, (
            f'HighLevelPredictor was built for num_waypoints={self.num_waypoints} '
            f'but got N={N}'
        )
        assert P == self.num_patches, (
            f'HighLevelPredictor was built for num_patches={self.num_patches} '
            f'but got P={P}'
        )
        assert D == self.in_dim, (
            f'HighLevelPredictor was built for in_dim={self.in_dim} '
            f'but got D={D}'
        )
        assert l.shape == (B, N - 1, self.z_dim), (
            f'macro-action shape {tuple(l.shape)} != ({B}, {N - 1}, {self.z_dim})'
        )

        # === Right-pad l with one zero step to length N (Decisions §1.6).
        # The causal mask drops this slot's prediction from any downstream loss.
        z_pad = torch.zeros(
            B, 1, self.z_dim, dtype=l.dtype, device=l.device
        )
        l_padded = torch.cat([l, z_pad], dim=1)                  # (B, N, z_dim)

        # === Embed the macro-action and broadcast to every patch.
        l_emb = self.z_to_emb(l_padded)                          # (B, N, emb_dim)
        l_emb = l_emb.unsqueeze(2).expand(-1, -1, P, -1)         # (B, N, P, emb_dim)

        # === Lift the frozen in_dim latent into the emb_dim ViT body.
        z_emb = self.in_embed(z)                                 # (B, N, P, emb_dim)

        # === Concat macro-action per patch (paper §B.3) and project to emb_dim.
        x = torch.cat([z_emb, l_emb], dim=-1)                    # (B, N, P, 2*emb_dim)
        x = self.proj_in(x)                                      # (B, N, P, emb_dim)

        # === Flatten to (B, N*P, emb_dim) for the transformer body.
        x = rearrange(x, 'b n p d -> b (n p) d')                 # (B, N*P, emb_dim)
        x = x + self.pos_embedding[:, : N * P]                   # (B, N*P, emb_dim)
        x = self.dropout(x)
        x = self.transformer(x)                                  # (B, N*P, emb_dim)

        # === Restore (B, N, P, emb_dim) and project back to in_dim.
        x = rearrange(x, 'b (n p) d -> b n p d', n=N)            # (B, N, P, emb_dim)
        x = self.final_ln(x)                                     # (B, N, P, emb_dim)
        delta = self.out_head(x)                                 # (B, N, P, in_dim)

        # === Residual in the in_dim (frozen-latent) space: predict z + delta.
        if self.residual:
            delta = z + delta                                    # (B, N, P, in_dim)

        # === Take predictions at positions 0..N-2 (the N-1 transitions).
        # Position k predicts the next-waypoint latent at frame k+1.
        return delta[:, : N - 1]                                 # (B, N-1, P, in_dim)


__all__ = [
    'ActionEncoder',
    'HighLevelPredictor',
]
