"""Reusable DINO-WM (PreJEPA) model construction.

Used by both:
  - ``scripts/train/prejepa.py``        (training)
  - ``scripts/plan/eval_wm.py``         (eval — replaces load_pretrained's
                                         instantiate path, which is broken
                                         for self-trained ckpts)

The framework's ``swm.wm.utils.load_pretrained`` calls
``hydra.utils.instantiate(config)``, which only works when the saved config
has ``_target_`` at root + recursively instantiable specs. Our train scripts
save the *full hydra training config* (no ``_target_`` at root), so
``instantiate`` returns the dict as-is and ``model.load_state_dict`` fails.

This module provides ``build_dinowm(cfg)`` that *re-runs the same construction
logic as prejepa.py:run()* using a saved config. As long as the saved config
has the same fields (verified by ``cfg.extra_dims`` being saved), this round-
trips correctly.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch import nn
from transformers import (
    AutoModel,
    AutoModelForImageClassification,
)


# Mirror of prejepa.py:ENCODER_CONFIGS — kept here so eval doesn't import
# the heavyweight prejepa.py (which pulls in a lot of training-only deps).
ENCODER_CONFIGS = {
    'resnet': {
        'prefix': 'microsoft/resnet-',
        'model_class': AutoModelForImageClassification,
        'embedding_attr': lambda m: m.config.hidden_sizes[-1],
        'post_init': lambda m: setattr(
            m.classifier, '1', nn.LayerNorm(m.config.hidden_sizes[-1])
        ),
        'interpolate_pos_encoding': False,
    },
    'vit':    {'prefix': 'google/vit-'},
    'dino':   {'prefix': 'facebook/dino-'},
    'dinov2': {'prefix': 'facebook/dinov2-'},
    'dinov3': {'prefix': 'facebook/dinov3-'},
    'webssl': {'prefix': 'facebook/webssl-'},
    'mae':    {'prefix': 'facebook/vit-mae-'},
    'ijepa':  {'prefix': 'facebook/ijepa'},
    'vjepa2': {'prefix': 'facebook/vjepa2-vit'},
    'siglip2': {'prefix': 'google/siglip2-'},
}


def get_encoder(cfg):
    """Load a pretrained vision encoder; return (backbone, embed_dim, num_patches, interp_pos_enc)."""
    encoder_cfg = next(
        (c for c in ENCODER_CONFIGS.values()
         if cfg.backbone.name.startswith(c['prefix'])),
        None,
    )
    if encoder_cfg is None:
        raise ValueError(f'Unsupported backbone: {cfg.backbone.name}')

    backbone = encoder_cfg.get('model_class', AutoModel).from_pretrained(
        cfg.backbone.name
    )
    if hasattr(backbone, 'vision_model'):
        backbone = backbone.vision_model
    if 'post_init' in encoder_cfg:
        encoder_cfg['post_init'](backbone)

    embed_dim = encoder_cfg.get(
        'embedding_attr', lambda m: m.config.hidden_size
    )(backbone)
    is_cnn = cfg.backbone.name.startswith('microsoft/resnet-')
    num_patches = 1 if is_cnn else (cfg.image_size // cfg.patch_size) ** 2
    interp_pos_enc = encoder_cfg.get('interpolate_pos_encoding', True)

    return backbone, embed_dim, num_patches, interp_pos_enc


def build_dinowm(cfg) -> nn.Module:
    """Construct a DINO-WM (PreJEPA) model from a saved/training config.

    Requires ``cfg.extra_dims`` to be present (set during training in
    ``prejepa.py:run()`` and serialized into ``config.json/yaml``). At eval
    time we read it back instead of re-inspecting the dataset.

    Returns the bare ``swm.wm.PreJEPA`` instance (NOT wrapped in spt.Module).
    """
    encoder, embed_dim, num_patches, interp_pos_enc = get_encoder(cfg)
    embed_dim += sum(cfg.wm.get('encoding', {}).values())

    if cfg.backbone.get('is_video_encoder', False):
        n_steps = int(cfg.get('n_steps') or
                      cfg.wm.num_preds + cfg.wm.history_size)
        num_patches += num_patches * (n_steps // 4)

    predictor_kwargs = {k: v for k, v in cfg.predictor.items() if k != 'size'}
    predictor = swm.wm.prejepa.CausalPredictor(
        num_patches=num_patches,
        num_frames=cfg.wm.history_size,
        dim=embed_dim,
        **predictor_kwargs,
    )

    if 'extra_dims' not in cfg:
        raise KeyError(
            "Saved config missing 'extra_dims' — was the model trained with "
            "the new prejepa.py? extra_dims is needed to size the per-encoding "
            "Embedder modules."
        )
    extra_encoders = nn.ModuleDict(
        OrderedDict(
            (
                key,
                swm.wm.prejepa.Embedder(
                    in_chans=cfg.extra_dims[key], emb_dim=emb_dim
                ),
            )
            for key, emb_dim in cfg.wm.get('encoding', {}).items()
        )
    )

    return swm.wm.PreJEPA(
        encoder=spt.backbone.EvalOnly(encoder),
        predictor=predictor,
        extra_encoders=extra_encoders,
        history_size=cfg.wm.history_size,
        num_pred=cfg.wm.num_preds,
        interpolate_pos_encoding=interp_pos_enc,
    )


def load_dinowm_from_run(
    run_dir,
    epoch: Optional[int] = None,
    map_location: str = 'cpu',
) -> nn.Module:
    """Load a DINO-WM model from a training run dir.

    Args:
        run_dir: ``$STABLEWM_HOME/checkpoints/<DATE>__<RUN_NAME>/``
        epoch: which weights_epoch_<N>.pt to load. ``None`` → highest N.
            Use ``'best'`` (string) for ``weights_best.pt``.
        map_location: torch.load device.
    """
    from pathlib import Path
    from omegaconf import OmegaConf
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
    model = build_dinowm(cfg)
    state_dict = torch.load(str(ckpt_path), map_location=map_location)
    # Some saves wrap the dict (e.g., spt.Module saves it under nested key).
    # If keys don't match, try common unwraps.
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        # Try unwrapping in case state_dict is nested (e.g. {'state_dict': {...}}).
        if 'state_dict' in state_dict and isinstance(state_dict['state_dict'], dict):
            inner = state_dict['state_dict']
            # Strip "model." prefix if present (Lightning convention).
            inner = {k.removeprefix('model.'): v for k, v in inner.items()}
            missing, unexpected = model.load_state_dict(inner, strict=False)
    if missing:
        print(f'[load_dinowm_from_run] missing keys ({len(missing)}): '
              f'{missing[:5]}{"..." if len(missing) > 5 else ""}')
    if unexpected:
        print(f'[load_dinowm_from_run] unexpected keys ({len(unexpected)}): '
              f'{unexpected[:5]}{"..." if len(unexpected) > 5 else ""}')
    return model
