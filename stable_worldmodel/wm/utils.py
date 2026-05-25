import json
import urllib.request
from pathlib import Path
import torch

from loguru import logger as logging
from tqdm import tqdm

from stable_worldmodel.utils import HF_BASE_URL
from stable_worldmodel.data import get_cache_dir, ensure_dir_exists


def save_pretrained(
    model: torch.nn.Module,
    run_name: str,
    config: dict | None = None,
    config_key: str | None = None,
    filename: str = 'weights.pt',
    cache_dir: str = None,
):
    from omegaconf import OmegaConf

    ckpt_dir = get_cache_dir(cache_dir, sub_folder='checkpoints') / run_name
    ensure_dir_exists(ckpt_dir)

    checkpoint_path = ckpt_dir / filename
    torch.save(model.state_dict(), checkpoint_path)

    if config is None:
        logging.warning('No config! Loading will have to be done manually.')
        return

    if config_key is not None and config_key in config:
        config = config[config_key]

    config_path = ckpt_dir / 'config.json'

    config = OmegaConf.to_container(config, resolve=True)
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    logging.info(f'📦📦📦 Model saved to {checkpoint_path} 📦📦📦')

    return


def load_pretrained(name: str, cache_dir: str = None, extra_args=None):
    """Load a model from a local checkpoint or a HuggingFace repository.

    Supported formats for `name`:

    1. **`.pt` file** — path to a specific checkpoint file.
       A `config.json` must live in the same directory.

        ```python
        model = load_pretrained('my_run/weights_epoch_10.pt')
        ```

    2. **Folder** — path to a directory containing exactly one `.pt` file
       and a `config.json`.

        ```python
        model = load_pretrained('my_run/')
        ```

    3. **HuggingFace repo** (`<user>/<repo>`) — loaded from the local cache
       if already present, otherwise fetched from HF.

        ```python
        model = load_pretrained('nice-user/my-worldmodel')
        ```

    All local paths are resolved relative to `<cache_dir>/checkpoints/`.
    """
    from hydra.utils import instantiate

    cache_dir = get_cache_dir(cache_dir, sub_folder='checkpoints')
    ensure_dir_exists(cache_dir)
    checkpoint_path, config = _resolve(name, cache_dir)
    state_dict = torch.load(checkpoint_path, map_location='cpu')

    # assume keys with the dotted notation
    if extra_args is not None:
        for key, value in extra_args.items():
            parts = key.split('.')
            d = config
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = value

    model = instantiate(config)
    model.load_state_dict(state_dict)
    return model


def _resolve(name: str, cache_dir: Path) -> tuple[Path, dict]:
    """Return ``(checkpoint_path, config_dict)`` for *name*.

    Resolution order:
      1. ``<cache_dir>/<name>``  as a ``.pt`` file
      2. ``<cache_dir>/<name>``  as a folder
      3. HuggingFace repo (cached locally under ``<cache_dir>/<user>/<repo>/``)

    Optional ``@<spec>`` suffix to pin a specific checkpoint within a folder:
      - ``my_run@latest``  → highest epoch (default)
      - ``my_run@best``    → ``weights_best.pt``
      - ``my_run@15``      → ``weights_epoch_15.pt``
    """
    # Parse @<spec> suffix
    prefer = 'latest'
    if '@' in name and not name.endswith('.pt'):
        name, prefer = name.rsplit('@', 1)

    local = cache_dir / name

    # format 1: explicit .pt file
    if local.suffix == '.pt':
        if not local.exists():
            raise FileNotFoundError(f'Checkpoint not found: {local}')
        return local, _load_config(local.parent)

    # format 2: folder containing a .pt and config.json
    if local.is_dir():
        return _resolve_folder(local, prefer=prefer)

    # format 3: HuggingFace repo (<user>/<repo>)
    if '/' in name:
        return _resolve_hf(name, cache_dir)

    raise ValueError(
        f"Cannot resolve '{name}': not a .pt file, a folder, or a HF repo id."
    )


def _resolve_folder(folder: Path, prefer: str = 'latest') -> tuple[Path, dict]:
    """Load from a folder containing checkpoint files + a config.

    Supports the new run-folder layout (one folder per training run):
        <folder>/
        ├── config.{json,yaml}
        ├── full_state.ckpt              (Lightning resume — optional)
        ├── weights_epoch_{5,10,15,20}.pt  (per-epoch model weights)
        └── weights_best.pt               (optional — symlink to "best" epoch)

    Args:
        folder: The run folder.
        prefer: Selection policy.
            - ``'latest'`` (default): highest-numbered ``weights_epoch_<N>.pt``.
            - ``'best'``:   ``weights_best.pt``.
            - ``<int>`` (or its string form): ``weights_epoch_<int>.pt``.

    Falls back through the priority list if the preferred option is missing.
    Backward compatible with the old "one .pt per folder" layout.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f'Folder not found: {folder}')

    # Explicit epoch selection takes precedence.
    spec = str(prefer).lower()
    if spec.isdigit():
        target = folder / f'weights_epoch_{spec}.pt'
        if target.exists():
            logging.info(f'Loading {target.name} from {folder}')
            return target, _load_config(folder)
        raise FileNotFoundError(
            f'Requested epoch {spec} not found in {folder} '
            f'(weights_epoch_{spec}.pt missing).'
        )

    # 'best' takes weights_best.pt
    if spec == 'best':
        best = folder / 'weights_best.pt'
        if best.exists():
            logging.info(f'Loading weights_best.pt from {folder}')
            return best, _load_config(folder)
        raise FileNotFoundError(f'weights_best.pt not found in {folder}')

    # 'latest' (default) — auto-priority chain
    # 1. weights_best.pt wins
    best = folder / 'weights_best.pt'
    if best.exists():
        logging.info(f'Loading weights_best.pt from {folder}')
        return best, _load_config(folder)

    # 2. weights_epoch_<N>.pt — pick highest N
    epoch_pts = sorted(
        folder.glob('weights_epoch_*.pt'),
        key=lambda p: int(p.stem.rsplit('_', 1)[-1]),
    )
    if epoch_pts:
        chosen = epoch_pts[-1]
        logging.info(f'Loading {chosen.name} from {folder}')
        return chosen, _load_config(folder)

    # 3. Any single .pt
    pt_files = list(folder.glob('*.pt'))
    if len(pt_files) == 1:
        logging.info(f'Loading {pt_files[0].name} from {folder}')
        return pt_files[0], _load_config(folder)
    if len(pt_files) > 1:
        raise ValueError(
            f'Ambiguous checkpoint: multiple .pt files in {folder} '
            f'and none match the expected naming. Found: '
            f'{[p.name for p in pt_files]}'
        )

    # 4. Lightning .ckpt (full state) — not directly loadable by load_pretrained
    #    because state_dict is nested under "state_dict" key, but at least
    #    surface a clearer error.
    ckpt_files = list(folder.glob('*.ckpt'))
    if ckpt_files:
        raise FileNotFoundError(
            f'No model-weights .pt in {folder}, only .ckpt: '
            f'{[p.name for p in ckpt_files]}. The .ckpt is a Lightning '
            'full-state checkpoint (model + optimizer); extract the model '
            'state_dict to a .pt before loading via this API.'
        )

    raise FileNotFoundError(f'No checkpoint file found in {folder}')


def _resolve_hf(repo_id: str, cache_dir: Path) -> tuple[Path, dict]:
    """Resolve a HuggingFace repo id, using a local cache when available.

    Local layout: ``<cache_dir>/models--<user>--<repo>/``
    """
    local_dir = cache_dir / f'models--{repo_id.replace("/", "--")}'

    if local_dir.is_dir():
        logging.info(f'Loading {repo_id} from local cache...')
        return _resolve_folder(local_dir)

    logging.info(f'Downloading {repo_id} from HuggingFace...')
    local_dir.mkdir(parents=True, exist_ok=True)
    for filename in ('config.json', 'weights.pt'):
        url = f'{HF_BASE_URL}/{repo_id}/resolve/main/{filename}'
        dest = local_dir / filename
        logging.info(f'Fetching {url}')
        _download(url, dest)

    return _resolve_folder(local_dir)


def _download(url: str, dest: Path) -> None:
    """Download *url* to *dest* with a tqdm progress bar."""
    response = urllib.request.urlopen(url)
    total = int(response.headers.get('Content-Length', 0)) or None
    with (
        open(dest, 'wb') as f,
        tqdm(total=total, unit='B', unit_scale=True, desc=dest.name) as bar,
    ):
        while chunk := response.read(8192):
            f.write(chunk)
            bar.update(len(chunk))


def _load_config(folder: Path) -> dict:
    """Load config.json (preferred). Fall back to config.yaml for runs trained
    by the new prejepa.py layout (which writes both).

    Note: config.yaml may contain Hydra interpolations like ``${eval:...}``
    that require resolvers registered at training time. We try ``resolve=True``
    first; on resolver failure (e.g., legacy training run), fall back to
    ``resolve=False`` so callers at least get the literal config dict.
    """
    json_path = folder / 'config.json'
    if json_path.exists():
        with open(json_path) as f:
            return json.load(f)
    yaml_path = folder / 'config.yaml'
    if yaml_path.exists():
        from omegaconf import OmegaConf
        cfg_oc = OmegaConf.load(str(yaml_path))
        try:
            return OmegaConf.to_container(cfg_oc, resolve=True)
        except Exception as e:
            logging.warning(
                f'Failed to resolve interpolations in {yaml_path}: {e}. '
                'Returning unresolved dict.'
            )
            return OmegaConf.to_container(cfg_oc, resolve=False)
    raise FileNotFoundError(f'config.{{json,yaml}} not found in {folder}')


__all__ = ['load_pretrained', 'save_pretrained']
