"""H-JEPA model construction + checkpoint loader for planning/eval.

Mirrors ``hwm_build.py`` but for the trainable patch-level H-JEPA model
(no frozen L1; all 4 modules trainable: ViT-tiny encoder + L1Predictor +
L2Predictor + ActionEncoder_high).

Used by:
  - ``scripts/plan/eval_wm.py`` when ``cfg.model_kind == 'hjepa'``
  - any tooling that needs to re-instantiate H-JEPA from a saved run dir

Conventions matched with ``src/ours/training/train_hjepa.build_hjepa``:
  - encoder: ``spt.backbone.utils.vit_hf("tiny", patch_size=14, image_size=224)``
  - L1Predictor: ``HighLevelPredictor(num_waypoints=Tᴸ¹=4, z_dim=A_eff=10)``
  - L2Predictor: ``HighLevelPredictor(num_waypoints=N=5, z_dim=Z=8)``
  - ActionEncoder_high: HWM ``ActionEncoder`` (z_dim=8, depth=2)
  - SIGReg: ``stable_worldmodel.wm.loss.SIGReg``

NOTE on weights:
  Unlike HWM (which loads L1 from a SEPARATE pretrained ckpt), H-JEPA saves
  ALL trainable weights (encoder included) in the same ``weights_epoch_<N>.pt`` /
  ``weights_best.pt``. So strict=True loading is expected to succeed; we use
  strict=False only as a defensive fallback for spt.Module-wrapped saves.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
from omegaconf import OmegaConf

# Make src/ours importable so we can pull HJEPA + build_hjepa.
_REPO_ROOT = Path('/home/kdyun01/workspace/WM')
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ours.models.hjepa import HJEPA
from src.ours.training.train_hjepa import build_hjepa as _build_hjepa


def build_hjepa(cfg) -> HJEPA:
    """Construct an HJEPA from a training config.

    Thin re-export of ``src.ours.training.train_hjepa.build_hjepa`` so that
    the swm ``scripts/plan/eval_wm.py`` only needs to import from this file
    (and stays inside the swm package conventions like ``hwm_build``).
    """
    return _build_hjepa(cfg)


def load_hjepa_from_run(
    run_dir: Path | str,
    epoch: Optional[int | str] = None,
    map_location: str = 'cpu',
) -> HJEPA:
    """Load an H-JEPA trained run dir into a fresh ``HJEPA`` instance.

    Reads ``config.yaml`` from ``run_dir``, calls :func:`build_hjepa`, then
    loads the trainable state dict (all 4 modules) from the chosen
    ``weights_*.pt``.

    Args:
        run_dir: ``$STABLEWM_HOME/checkpoints/<DATE>__<RUN_NAME>/``
        epoch: which weights file to load.
            - ``None`` or ``'latest'``: highest ``weights_epoch_<N>.pt``
            - ``'best'``: ``weights_best.pt``
            - ``int`` (or numeric str): exact epoch ``weights_epoch_<N>.pt``
        map_location: torch.load device.

    Returns:
        an ``HJEPA`` instance with weights restored (eval mode is NOT set here —
        caller's responsibility, e.g., via ``model.eval()``).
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
    model = build_hjepa(cfg)
    state_dict = torch.load(str(ckpt_path), map_location=map_location)

    # Try direct load first (state_dict is just the model's state_dict).
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    # Fallback: spt.Module saves often nest under 'state_dict' with 'model.' prefix.
    if missing or unexpected:
        if isinstance(state_dict, dict) and 'state_dict' in state_dict and \
                isinstance(state_dict['state_dict'], dict):
            inner = state_dict['state_dict']
            inner = {k.removeprefix('model.'): v for k, v in inner.items()}
            missing, unexpected = model.load_state_dict(inner, strict=False)

    # H-JEPA: all 4 modules trainable → expect EMPTY missing. Warn loudly if not.
    if missing:
        # SIGReg modules have registered buffers (t, phi, weights) which may
        # appear in missing if state_dict didn't save buffers. Filter those out
        # since they're deterministic from config.
        non_buf_missing = [
            k for k in missing
            if not (k.startswith('sigreg_state.') or k.startswith('sigreg_action.'))
        ]
        if non_buf_missing:
            print(
                f'[load_hjepa_from_run] missing keys ({len(non_buf_missing)}): '
                f'{non_buf_missing[:5]}'
                f'{"..." if len(non_buf_missing) > 5 else ""}'
            )
    if unexpected:
        # Sometimes the saved ckpt has extra keys from callback param tracking
        # — non-fatal.
        print(
            f'[load_hjepa_from_run] unexpected keys ({len(unexpected)}): '
            f'{unexpected[:5]}{"..." if len(unexpected) > 5 else ""}'
        )

    print(
        f'[load_hjepa_from_run] loaded from {ckpt_path.name}'
        f' (run={run_dir.name}, epoch_spec={prefer!r})'
    )
    return model


__all__ = ['build_hjepa', 'load_hjepa_from_run']
