"""HWM (Zhang et al. 2026) training script for Push-T on top of frozen DINO-WM.

Hydra entry point that:
  1. Loads a pretrained DINO-WM (PreJEPA) checkpoint via
     ``hwm_build.load_dinowm_from_run`` and freezes it (architecture doc §5.5).
  2. Instantiates the new modules (ActionEncoder, HighLevelPredictor) from cfg.
  3. Wraps everything in an ``HWM`` and a Lightning ``spt.Module``.
  4. Trains with the high-level teacher-forced L1 loss (paper §2.5 Eq. 1,
     Table 7: gamma_tf = 1, gamma_roll = 0).

Mirrors ``scripts/train/prejepa.py`` (via ``hwm_build.build_hwm``); see that
file for the SaveCkptCallback and run-dir layout conventions.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from loguru import logger as logging
from omegaconf import OmegaConf, open_dict
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader

from stable_worldmodel.wm.hwm import HWMTrajSlicerDataset
from stable_worldmodel.wm.utils import save_pretrained

# Sibling-script imports: when this file is invoked as
# `python scripts/train/hwm.py` (Hydra @main), it runs as `__main__` and
# relative imports break. Same workaround as eval_wm.py — inject our
# directory onto sys.path so we can `import hwm_build` / `import prejepa`
# as plain modules.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from hwm_build import build_hwm  # noqa: E402
from prejepa import (  # noqa: E402
    SaveCkptCallback,
    get_column_normalizer,
    get_img_preprocessor,
)

torch.set_float32_matmul_precision('high')


class _SaveBestCkptCallback(pl.Callback):
    """Save weights_best.pt whenever validate/loss improves."""

    def __init__(self, run_name, cfg):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self._best = float('inf')

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        val_loss = trainer.callback_metrics.get('validate/loss')
        if val_loss is None:
            return
        if float(val_loss) < self._best:
            self._best = float(val_loss)
            save_pretrained(
                pl_module.model,
                run_name=self.run_name,
                config=self.cfg,
                filename='weights_best.pt',
            )


class _EpisodeDataset:
    """Expose full raw episodes from HDF5Dataset to HWMTrajSlicerDataset.

    HWMTrajSlicerDataset expects dataset[i] to return a full trajectory with
    raw-frame resolution so that seg_min/max_raw are in raw-frame units.
    HDF5Dataset returns fixed-length clips; this bypasses clip indexing and
    uses load_episode instead.
    """

    def __init__(self, ds):
        self._ds = ds

    def __len__(self):
        return len(self._ds.lengths)

    def __getitem__(self, i):
        return self._ds.load_episode(i)

    def get_seq_length(self, i):
        return int(self._ds.lengths[i])


def hwm_forward(self, batch, stage, cfg):
    """Per-batch HWM forward (Lightning ``spt.Module.forward``).

    Receives a batch from :class:`HWMTrajSlicerDataset` whose item dict is:

        ``pixels``       : (B, N=5, C, H, W)
        ``proprio``      : (B, N=5, P_dim)               (optional)
        ``act_chunked``  : (B, N-1=4, L_max=14, A_dwm=10)
        ``action_mask``  : (B, N-1=4, L_max=14)          bool

    Steps:
        1. Encode (frozen L1 + projector to 768).
        2. ActionEncoder over chunked actions -> z_macro (B, N-1, z_dim).
        3. HighLevelPredictor (teacher-forced) -> predicted (B, N-1, P, 768).
        4. ``criterion_high`` (paper Eq. 1, gamma_tf=1, gamma_roll=0).

    Returns:
        the (mutated) ``batch`` dict including ``batch['loss']`` (scalar).
    """
    # 1-3: rollout_high handles encode + action_encoder + predict_high.
    batch = self.model.rollout_high(
        batch,
        action_chunks_seq=batch['act_chunked'],
        action_pad_mask=batch['action_mask'],
    )

    # 4: teacher-forced loss.
    loss = self.model.criterion_high(batch)
    if loss.isnan():
        raise ValueError('NaN loss encountered in HWM training.')

    batch['loss'] = loss
    self.log_dict(
        {f'{stage}/loss': loss.detach()},
        on_step=True,
        sync_dist=True,
    )
    return batch


def _hwm_worker_init_fn(worker_id):
    """Re-seed each DataLoader worker's HWMTrajSlicerDataset RNG.

    Without this, ``num_workers > 1`` results in workers inheriting the
    same ``np.random.default_rng`` state (forked from the parent), so two
    workers sampling the same trajectory return identical waypoint offsets
    and inflate the effective batch via correlated samples (review I-3).
    """
    import numpy as _np
    import torch as _torch

    info = _torch.utils.data.get_worker_info()
    if info is None:
        return
    seed = int(info.seed) % (2**32)
    # Walk through Subset/random_split wrappers to reach HWMTrajSlicerDataset.
    ds = info.dataset
    while hasattr(ds, 'dataset') and not hasattr(ds, '_rng'):
        ds = ds.dataset
    if hasattr(ds, '_rng'):
        ds._rng = _np.random.default_rng(seed)


def _hwm_collate(items):
    """Variable-length-friendly collate for HWMTrajSlicerDataset items.

    All fields produced by ``HWMTrajSlicerDataset`` are already padded to
    fixed shape per item (waypoints fixed at N=5; chunks fixed at L_max=14
    with mask). So default stacking works.
    """
    out: dict = {}
    keys = items[0].keys()
    for k in keys:
        try:
            out[k] = torch.stack([it[k] for it in items], dim=0)
        except RuntimeError:
            # Mixed-shape — leave as a list (caller will deal with it).
            out[k] = [it[k] for it in items]
    return out


@hydra.main(version_base=None, config_path='./config', config_name='hwm')
def run(cfg):
    """HWM training entry point.

    Hydra config: ``scripts/train/config/hwm.yaml``.
    """
    # --- Build dataset (raw trajectory-level) and wrap with the slicer. ---
    encoding_keys = list(cfg.wm.get('encoding', {}).keys()) if cfg.wm.get('encoding') else []
    # H5 key is 'action' (no trailing s); HWMTrajSlicerDataset handles both spellings.
    keys_to_load = ['pixels'] + encoding_keys + ['action']

    # num_steps=1, frameskip=1: _EpisodeDataset uses load_episode (not clip indexing),
    # so these values only affect clip_indices construction (which we bypass).
    # HWMTrajSlicerDataset slices raw frames internally; pre-frameskipping here
    # would misalign seg_min/max_raw (raw-frame units) with the returned T dimension.
    base_dataset = swm.data.HDF5Dataset(
        cfg.dataset_name,
        num_steps=1,
        frameskip=1,
        transform=None,
        cache_dir=cfg.get('cache_dir', None),
        keys_to_load=keys_to_load,
    )

    # Mirror prejepa.py's action normalizer. Without this, ActionEncoder
    # consumes raw env-coord actions (Push-T pixel coords ~0–512) and
    # converges to outputting z_macro of norm O(10^4). CEM at eval samples
    # from N(0, 1), causing a ~5000x distribution mismatch → planning fails.
    # Reference: prejepa.py:255–273; CLAUDE.md §8 (2026-05-12 entry).
    action_normalizer = get_column_normalizer(base_dataset, 'action', 'action')

    transform = spt.data.transforms.Compose(
        get_img_preprocessor('pixels', 'pixels', img_size=224),
        action_normalizer,
    )
    base_dataset.transform = transform
    ep_dataset = _EpisodeDataset(base_dataset)

    sliced = HWMTrajSlicerDataset(
        ep_dataset,
        l2_n_waypoints=int(cfg.num_waypoints),
        seg_min_raw=int(cfg.seg_min_raw),
        seg_max_raw=int(cfg.seg_max_raw),
        frameskip=int(cfg.frameskip),
        max_chunk_len_dwm=int(cfg.max_chunk_dwm_steps),
        seed=int(cfg.seed),
    )

    rnd_gen = torch.Generator().manual_seed(int(cfg.seed))
    train_set, val_set = spt.data.random_split(
        sliced, [cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train_loader = DataLoader(
        train_set,
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.num_workers),
        drop_last=True,
        persistent_workers=int(cfg.num_workers) > 0,
        pin_memory=True,
        shuffle=True,
        generator=rnd_gen,
        collate_fn=_hwm_collate,
        worker_init_fn=_hwm_worker_init_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.num_workers),
        pin_memory=True,
        collate_fn=_hwm_collate,
        worker_init_fn=_hwm_worker_init_fn,
    )

    # --- Build HWM (loads + freezes pretrained L1 internally). ---
    hwm = build_hwm(cfg)

    # Optimizer: only over trainable params (architecture doc §5.5,
    # third defence). build_hwm already set requires_grad=False on L1.
    opt_cfg = dict(cfg.optimizer)
    world_model = spt.Module(
        model=hwm,
        forward=partial(hwm_forward, cfg=cfg),
        optim={'hwm_opt': {
            'modules': r'model\.(action_encoder|l2_predictor)',
            'optimizer': opt_cfg,
            # Decisions §2.3: no LR schedule. spt.Module defaults to CosineAnnealingLR
            # when 'scheduler' key is absent, so explicitly use ConstantLR (no decay).
            'scheduler': {'type': 'ConstantLR', 'factor': 1.0, 'total_iters': 100000},
        }},
    )

    # --- Run-dir layout (matches prejepa.py convention). ---
    raw_name = cfg.get('subdir') or cfg.wandb.get('name') or cfg.get('output_model_name') or 'unnamed_hwm'
    run_id = cfg.get('run_id') or (
        f"{datetime.now().strftime('%Y-%m-%d__%H-%M-%S')}__{raw_name}"
    )
    run_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f'Run ID: {run_id}')
    logging.info(f'Run dir: {run_dir}')

    with open(run_dir / 'config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(OmegaConf.to_container(cfg, resolve=True), f, indent=2)

    logger = None
    if cfg.wandb.enable:
        logger = WandbLogger(
            name=cfg.wandb.get('name', 'hwm'),
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            save_dir=str(run_dir),
            resume='allow',
            id=run_id,
            log_model=False,
        )
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    with open_dict(cfg):
        every_n = int(cfg.trainer.pop('checkpoint_every_n_epochs', 5))
    callbacks = [
        SaveCkptCallback(
            run_name=run_id, cfg=cfg, epoch_interval=every_n
        ),
        pl.pytorch.callbacks.ModelCheckpoint(
            dirpath=str(run_dir),
            filename='full_state',
            every_n_epochs=every_n,
            save_top_k=1,
            save_last=False,
        ),
        pl.pytorch.callbacks.LearningRateMonitor(logging_interval='step'),
        _SaveBestCkptCallback(run_name=run_id, cfg=cfg),
        # Early stopping on validate/loss — the prior HWM run overfit badly
        # (best val loss at epoch 13 of 500). Stops once validate/loss has
        # not improved for `early_stop_patience` epochs; weights_best.pt
        # (saved by _SaveBestCkptCallback) keeps the best checkpoint.
        pl.pytorch.callbacks.EarlyStopping(
            monitor='validate/loss',
            mode='min',
            patience=int(cfg.get('early_stop_patience', 30)),
        ),
    ]

    trainer = pl.Trainer(
        **cfg.trainer,
        default_root_dir=str(run_dir),
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=spt.data.DataModule(train=train_loader, val=val_loader),
        ckpt_path=run_dir / 'full_state.ckpt',
    )
    manager()


if __name__ == '__main__':
    run()
