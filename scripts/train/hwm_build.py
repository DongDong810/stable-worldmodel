"""HWM model construction (mirror of ``dinowm_build.py``).

Used by both:
  - ``scripts/train/hwm.py``     (training)
  - ``scripts/plan/eval_wm.py``  (eval — once cfg.model_kind == 'hwm' is wired)

Like ``dinowm_build`` for the same reasons:
  - ``swm.wm.utils.load_pretrained`` is broken for non-``_target_`` configs.
  - We round-trip a *full hydra training config* via this builder.

The HWM-specific extra is that L1 weights come from a *separate* run dir
(``cfg.pretrained_l1_run``); only the trainable HWM modules (A_psi + P^(2))
are saved/loaded here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
from omegaconf import OmegaConf
from torch import nn

from stable_worldmodel.solver.hierarchical import HierarchicalSolver  # noqa: F401
from stable_worldmodel.wm.hwm import (
    HWM,
    ActionEncoder,
    HighLevelPredictor,
)

# Sibling-script import workaround (same as hwm.py / eval_wm.py).
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from dinowm_build import load_dinowm_from_run  # noqa: E402


def build_hwm(cfg) -> HWM:
    """Construct an ``HWM`` from a training config.

    Steps:
      1. ``l1 = load_dinowm_from_run(cfg.pretrained_l1_run, cfg.l1_epoch)``
         then ``l1.requires_grad_(False).eval()``.
      2. Build ``ActionEncoder`` and ``HighLevelPredictor`` from cfg fields.
      3. Assemble and return the bare ``HWM`` module (NOT wrapped in spt.Module).

    Args:
        cfg: OmegaConf DictConfig with at least the fields listed in
            ``scripts/train/config/hwm.yaml``.

    Returns:
        an ``HWM`` instance with L1 frozen.
    """
    # --- 1. Load and freeze the pretrained DINO-WM L1.
    l1 = load_dinowm_from_run(cfg.pretrained_l1_run, epoch=cfg.get('l1_epoch'))
    l1.requires_grad_(False)
    l1.eval()

    # --- 2. Build the trainable submodules from cfg.
    # The L2 predicts the FROZEN L1 latent z = E(s) directly (paper §2.5
    # Eq. 1). `l1_latent_dim` (DINOv2 ViT-S/14 patch dim = 384) is the
    # predict/target dim; HighLevelPredictor maps 384<->768 internally
    # (in_embed / out_head). The separate trainable L2VisualProjector was
    # removed — see docs/diagnosis/hwm_planner_rootcause.md §13.
    l1_latent_dim = int(cfg.l2_projector.get('in_dim', 384))

    action_encoder = ActionEncoder(
        action_dim=int(cfg.action_encoder.action_dim),
        max_chunk_len=int(cfg.action_encoder.max_chunk_len),
        emb_dim=int(cfg.action_encoder.emb_dim),
        depth=int(cfg.action_encoder.depth),
        heads=int(cfg.action_encoder.heads),
        mlp_dim=int(cfg.action_encoder.mlp_dim),
        z_dim=int(cfg.z_dim),
        head_hidden=int(cfg.action_encoder.head_hidden),
        dropout=float(cfg.action_encoder.dropout),
    )

    l2_predictor = HighLevelPredictor(
        num_waypoints=int(cfg.num_waypoints),
        num_patches=int(cfg.num_patches),
        in_dim=l1_latent_dim,            # frozen L1 latent dim (predict/target)
        emb_dim=int(cfg.l2.emb_dim),     # L2 ViT internal width (paper §B.3)
        depth=int(cfg.l2.depth),
        heads=int(cfg.l2.heads),
        mlp_dim=int(cfg.l2.mlp_dim),
        dim_head=int(cfg.l2.dim_head),
        z_dim=int(cfg.z_dim),
        z_emb_hidden=int(cfg.l2.get('z_emb_hidden', cfg.l2.emb_dim)),
        dropout=float(cfg.l2.get('dropout', 0.0)),
    )

    # --- 3. Assemble HWM.
    hwm = HWM(
        l1=l1,
        action_encoder=action_encoder,
        l2_predictor=l2_predictor,
        history_size=int(cfg.wm.history_size),
        num_waypoints=int(cfg.num_waypoints),
        max_chunk_dwm_steps=int(cfg.max_chunk_dwm_steps),
        z_dim=int(cfg.z_dim),
        gamma_tf=float(cfg.loss.gamma_tf),
        gamma_roll=float(cfg.loss.gamma_roll),
    )
    return hwm


def load_hwm_from_run(
    run_dir: Path | str,
    epoch: Optional[int | str] = None,
    map_location: str = 'cpu',
) -> HWM:
    """Load an HWM-trained run dir into a fresh ``HWM`` instance.

    Reads ``config.yaml`` from ``run_dir``, calls :func:`build_hwm` (which in
    turn loads the frozen L1 from ``cfg.pretrained_l1_run``), then loads
    only the *trainable* state dict (projector + A_psi + P^(2)) from
    ``weights_epoch_<N>.pt``.

    Args:
        run_dir: ``$STABLEWM_HOME/checkpoints/<DATE>__<RUN_NAME>/``
        epoch: which weights_epoch_<N>.pt to load. ``None`` -> highest N.
            Use ``'best'`` (string) for ``weights_best.pt``.
        map_location: torch.load device.

    Returns:
        an ``HWM`` instance with L1 frozen and trainable weights restored.
    """
    from stable_worldmodel.wm.utils import _resolve_folder

    run_dir = Path(run_dir)
    if epoch is None:
        prefer = 'latest'
    elif isinstance(epoch, int) or str(epoch).isdigit():
        prefer = str(epoch)
    else:
        prefer = str(epoch)
    ckpt_path, cfg_dict = _resolve_folder(run_dir, prefer=prefer)

    cfg = OmegaConf.create(cfg_dict)
    model = build_hwm(cfg)
    state_dict = torch.load(str(ckpt_path), map_location=map_location)

    # Some saves wrap the dict (e.g., spt.Module saves it under nested key).
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        if 'state_dict' in state_dict and isinstance(state_dict['state_dict'], dict):
            inner = state_dict['state_dict']
            inner = {k.removeprefix('model.'): v for k, v in inner.items()}
            missing, unexpected = model.load_state_dict(inner, strict=False)

    # We expect L1 keys in `missing` (since L1 weights load from a separate run).
    # Filter L1 keys out of the warning set.
    if missing:
        non_l1_missing = [k for k in missing if not k.startswith('l1.')]
        if non_l1_missing:
            print(
                f'[load_hwm_from_run] missing keys ({len(non_l1_missing)}): '
                f'{non_l1_missing[:5]}'
                f'{"..." if len(non_l1_missing) > 5 else ""}'
            )
    if unexpected:
        print(
            f'[load_hwm_from_run] unexpected keys ({len(unexpected)}): '
            f'{unexpected[:5]}{"..." if len(unexpected) > 5 else ""}'
        )
    return model


def compute_z_macro_prior(
    run_dir: Path | str,
    model: HWM,
    num_batches: int = 32,
    batch_size: int = 32,
    device: str | torch.device = 'cuda',
    verbose: bool = True,
) -> dict:
    """Empirical per-dim z_macro statistics for HWM CEM cold-start.

    Rebuilds the *exact* training-time data pipeline (HDF5Dataset +
    action normalizer + HWMTrajSlicerDataset) using the training config
    saved with the checkpoint, runs the trained ActionEncoder over
    ``num_batches`` validation batches, and returns the marginal mean /
    std of z_macro per coordinate.

    These are the values the HIGH CEMSolver should sample from at
    cold-start instead of N(0, 1). The recurring root cause of HWM
    Push-T planning failures (CLAUDE.md §8 2026-05-12 and the 2026-05-24
    re-incident) is exactly this prior mismatch: trained posterior
    marginal std is 0.2~0.6 while CEM samples from N(0, var=1).

    HWM_PLDM reference does the same thing under the name
    ``compute_l2_latent_bounds`` (``pldm_envs/utils/normalizer.py:448``);
    the values feed ``normalizer.l2_latent_mean / l2_latent_std`` which
    MPPIPlanner reads at construction.

    Args:
        run_dir: HWM checkpoint dir (contains config.yaml).
        model: trained HWM instance (frozen L1 + trained A_psi + P^(2)).
        num_batches: how many val batches to consume. 32 batches x 32 BS
            x ~4 (N-1) waypoints = ~4k z_macro samples, enough for stable
            per-dim mean / std.
        batch_size: dataloader batch size. Larger = fewer dataloader hits.
        device: where to run the encoder.
        verbose: print per-dim stats to stdout.

    Returns:
        dict with keys:
            'mean'      : list[float] of length z_dim
            'std'       : list[float] of length z_dim
            'n_samples' : int — total z_macro vectors collected
            'amax'      : list[float] — per-dim abs.max (diagnostic)
    """
    # Lazy imports: this module is imported in many places that don't need
    # dataset machinery; keep the import cost off the cold path.
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from stable_worldmodel.wm.hwm import HWMTrajSlicerDataset
    from torch.utils.data import DataLoader

    # These live in scripts/train/ next to this file — already on sys.path.
    from prejepa import get_column_normalizer, get_img_preprocessor
    from hwm import _EpisodeDataset, _hwm_collate, _hwm_worker_init_fn

    run_dir = Path(run_dir)
    train_cfg = OmegaConf.load(run_dir / 'config.yaml')

    # --- Reproduce the training data pipeline (mirrors hwm.py:189-229).
    encoding_keys = (
        list(train_cfg.wm.get('encoding', {}).keys())
        if train_cfg.wm.get('encoding') else []
    )
    keys_to_load = ['pixels'] + encoding_keys + ['action']

    base_dataset = swm.data.HDF5Dataset(
        train_cfg.dataset_name,
        num_steps=1,
        frameskip=1,
        transform=None,
        cache_dir=train_cfg.get('cache_dir', None),
        keys_to_load=keys_to_load,
    )
    action_normalizer = get_column_normalizer(
        base_dataset, 'action', 'action'
    )
    base_dataset.transform = spt.data.transforms.Compose(
        get_img_preprocessor('pixels', 'pixels', img_size=224),
        action_normalizer,
    )
    ep_dataset = _EpisodeDataset(base_dataset)
    sliced = HWMTrajSlicerDataset(
        ep_dataset,
        l2_n_waypoints=int(train_cfg.num_waypoints),
        seg_min_raw=int(train_cfg.seg_min_raw),
        seg_max_raw=int(train_cfg.seg_max_raw),
        frameskip=int(train_cfg.frameskip),
        max_chunk_len_dwm=int(train_cfg.max_chunk_dwm_steps),
        seed=int(train_cfg.seed),
    )
    # Use the SAME train/val split as training so the prior reflects val-set
    # marginal stats (closer to held-out behaviour). Both are drawn from the
    # same distribution so this is mostly cosmetic — but keeps the prior
    # estimate disjoint from the gradient-fitted samples.
    rnd_gen = torch.Generator().manual_seed(int(train_cfg.seed))
    _, val_set = spt.data.random_split(
        sliced,
        [train_cfg.train_split, 1 - train_cfg.train_split],
        generator=rnd_gen,
    )
    loader = DataLoader(
        val_set,
        batch_size=int(batch_size),
        num_workers=0,
        pin_memory=False,
        collate_fn=_hwm_collate,
        worker_init_fn=_hwm_worker_init_fn,
    )

    # --- Run ActionEncoder only (skip the predictor — wasted compute here).
    model = model.to(device).eval()
    zs = []
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            if i >= num_batches:
                break
            act = batch['act_chunked'].to(device)            # (B, N-1, L, A)
            mask = batch['action_mask'].to(device)           # (B, N-1, L)
            z = model.action_encoder(act, mask)              # (B, N-1, z_dim)
            zs.append(z.detach().float().cpu())
    if not zs:
        raise RuntimeError(
            'compute_z_macro_prior: no batches produced from val_set. '
            'Check that the eval ckpt config.yaml has dataset_name + '
            'split params consistent with the trained dataset.'
        )
    z_all = torch.cat(zs, dim=0).reshape(-1, zs[0].shape[-1])  # (M, z_dim)
    mean = z_all.mean(dim=0).tolist()
    std = z_all.std(dim=0).tolist()
    amax = z_all.abs().max(dim=0).values.tolist()

    if verbose:
        print(
            f'[auto_z_prior] collected {z_all.shape[0]} z_macro samples from '
            f'{len(zs)} batches of {train_cfg.dataset_name}'
        )
        print(
            '[auto_z_prior] per-dim mean: '
            + '  '.join(f'{m:+.4f}' for m in mean)
        )
        print(
            '[auto_z_prior] per-dim std : '
            + '  '.join(f'{s:.4f}' for s in std)
        )
        print(
            '[auto_z_prior] per-dim amax: '
            + '  '.join(f'{a:.4f}' for a in amax)
        )

    return {
        'mean': mean,
        'std': std,
        'n_samples': int(z_all.shape[0]),
        'amax': amax,
    }


__all__ = ['build_hwm', 'load_hwm_from_run', 'compute_z_macro_prior']
