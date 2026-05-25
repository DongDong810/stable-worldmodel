"""Hierarchical World Model (Zhang et al. 2026).

Plug-in hierarchical planning abstraction layered on top of an existing
latent world model (DINO-WM / PreJEPA in this port). Targets Push-T only.

Module map:
    hwm.HWM                    : top-level wrapper around frozen L1 + new L2
    module.ActionEncoder       : A_psi (transformer + CLS + MLP head)
    module.HighLevelPredictor  : P^(2) (75M ViT, paper Table 7) — predicts the
                                 frozen L1 latent E(s); 384<->768 mapping is
                                 internal (in_embed / out_head)

References:
    Paper: Zhang et al. 2026, "Hierarchical Planning with Latent World Models"
    Architecture doc: docs/architecture_hwm_swm.md
    Decisions doc:    docs/hwm_dino_wm_decisions_outside_paper.md
"""

from .dataset import HWMTrajSlicerDataset
from .hwm import HWM
from .module import ActionEncoder, HighLevelPredictor

__all__ = [
    'HWM',
    'ActionEncoder',
    'HighLevelPredictor',
    'HWMTrajSlicerDataset',
]
