"""Script to evaluate a World Model using MPC on a dataset of episodes."""

import os

os.environ['MUJOCO_GL'] = 'egl'

import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm


def img_transform(cfg, dtype=torch.float32):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(dtype, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = (
        'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    )

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data('step_idx')
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


@hydra.main(version_base=None, config_path='./config', config_name='pusht')
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    # TF32 matmul on Ampere+ tensor cores (10-bit mantissa) + cuDNN autotune.
    # Free: roughly 8x for fp32 matmul vs pure fp32, no precision drift
    # observed in attention-heavy workloads. When cfg.bf16=true the autocast
    # ctx wraps ops in bf16, but TF32 still kicks in on any fp32 fallback.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block
        <= cfg.eval.eval_budget
    ), 'Planning horizon must be smaller than or equal to eval_budget'

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    # ``cfg.world`` carries some keys (``history_size``, ``frame_skip``) that
    # are vestigial — they are not consumed anywhere and get forwarded into
    # ``gym.make`` via ``World``'s ``**kwargs``, where the underlying env
    # rejects them (e.g. ``PushT.__init__()`` doesn't accept ``history_size``).
    # Strip them out before forwarding.
    world_kwargs = OmegaConf.to_container(cfg.world, resolve=True)
    for stale in ('history_size', 'frame_skip'):
        world_kwargs.pop(stale, None)
    world = swm.World(**world_kwargs, image_shape=(224, 224))

    # create the transform
    img_dtype = torch.bfloat16 if cfg.get('bf16', False) else torch.float32
    transform = {
        'pixels': img_transform(cfg, img_dtype),
        'goal': img_transform(cfg, img_dtype),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = (
        'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    )
    ep_indices, _ = np.unique(
        stats_dataset.get_col_data(col_name), return_index=True
    )

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ['pixels']:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != 'action':
            process[f'goal_{col}'] = process[col]

    # -- run evaluation
    policy = cfg.get('policy', 'random')

    if policy != 'random':
        # We don't use ``load_pretrained`` here because that path calls
        # ``hydra.utils.instantiate(config)`` which only works for HF-style
        # configs with ``_target_`` at root. Self-trained DINO-WM ckpts save
        # the full Hydra training config (no ``_target_`` at root), so we
        # invoke the explicit DINO-WM constructor instead.
        from pathlib import Path as _Path
        import sys as _sys
        # Make scripts/train importable so we can use dinowm_build.
        _train_scripts = _Path(__file__).parent.parent / 'train'
        if str(_train_scripts) not in _sys.path:
            _sys.path.insert(0, str(_train_scripts))
        from dinowm_build import load_dinowm_from_run

        epoch_spec = cfg.get('policy_epoch', 'latest')
        run_dir = _Path(
            swm.data.utils.get_cache_dir(sub_folder='checkpoints')
        ) / cfg.policy
        print(f'[load] run={run_dir}  epoch={epoch_spec}')

        # NEW (2026-05-01): cfg.model_kind switches between DINO-WM (PreJEPA)
        # and HWM. Default is 'dinowm' for backward compat. HWM eval uses
        # load_hwm_from_run, which internally loads + freezes the L1 from
        # cfg.pretrained_l1_run referenced inside the saved HWM config.
        model_kind = cfg.get('model_kind', 'dinowm')
        if model_kind == 'hwm':
            from hwm_build import load_hwm_from_run
            model = load_hwm_from_run(run_dir, epoch=epoch_spec)
        elif model_kind == 'hjepa':
            # H-JEPA (LeWM-refactor base + HWM-style L2, all trainable).
            # Compatible with HierarchicalSolver: HJEPA.encode writes
            # info['emb_l2'] alias; l2_projector = nn.Identity (D=192 unified).
            from hjepa_build import load_hjepa_from_run
            model = load_hjepa_from_run(run_dir, epoch=epoch_spec)
        elif model_kind == 'lewm_hwm':
            # LeWM-HWM (frozen LeWM L1 + trainable HWM-style L2). CLS-as-patch
            # (P=1); ``l2_projector = nn.Identity`` (D=192). Lives in
            # src/ours/training/lewm_hwm_build.py — needs project src on path.
            from pathlib import Path as _PPath
            import sys as _ssys
            _ours_src = _PPath(__file__).resolve().parents[4] / 'src'
            if str(_ours_src) not in _ssys.path:
                _ssys.path.insert(0, str(_ours_src))
            from ours.training.lewm_hwm_build import load_lewm_hwm_from_run
            model = load_lewm_hwm_from_run(run_dir, epoch=epoch_spec)
        elif model_kind == 'dinowm':
            model = load_dinowm_from_run(run_dir, epoch=epoch_spec)
        else:
            raise ValueError(
                f"Unknown cfg.model_kind={model_kind!r}; expected 'dinowm', 'hwm', 'hjepa', or 'lewm_hwm'."
            )
        # NOTE: do NOT cast model to bf16 here. ``prejepa.py:encode`` forces
        # ``info[...].float()`` on extra-encoder inputs which then hits
        # ``Conv1d`` with bf16 weights → "Input type (float) and bias type
        # (BFloat16) should be the same". Keep the model in fp32 and let the
        # autocast context (set up below from cfg.bf16) handle precision
        # conversion at op time. Net effect: same speed, no dtype mismatch.
        model = model.to('cuda')
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        if cfg.get('compile', False):
            encoder_attr = (
                'backbone' if hasattr(model, 'backbone') else 'encoder'
            )
            setattr(
                model,
                encoder_attr,
                torch.compile(getattr(model, encoder_attr)),
            )
            model.predictor = torch.compile(model.predictor)
        config = swm.PlanConfig(**cfg.plan_config)

        # --- Optional: empirical CEM cold-start prior for HWM-class planners.
        # The recurring root cause of HWM Push-T planning failure is the
        # CEM N(0, var_scale=1) cold start being out of distribution vs the
        # trained ActionEncoder posterior (whose marginal std is typically
        # 0.2~0.6, mean offset up to ±0.5). When auto_z_prior.enabled, we
        # run ActionEncoder over a slice of the eval dataset, compute per-dim
        # mean/std of z_macro, and overwrite solver.high_solver.prior_mean /
        # prior_std before instantiate. See pusht_hwm.yaml header for refs.
        auto_prior_cfg = cfg.get('auto_z_prior')
        if (
            auto_prior_cfg is not None
            and bool(auto_prior_cfg.get('enabled', False))
            and model_kind in ('hwm', 'lewm_hwm')
        ):
            from hwm_build import compute_z_macro_prior
            print('[eval] auto_z_prior enabled -> computing empirical z_macro '
                  'cold-start prior for HIGH CEM ...')
            prior_stats = compute_z_macro_prior(
                run_dir=run_dir,
                model=model,
                num_batches=int(auto_prior_cfg.get('num_batches', 32)),
                batch_size=int(auto_prior_cfg.get('batch_size', 32)),
                device='cuda',
                verbose=True,
            )
            # Inject into solver config (lewm_hwm and hwm both use the
            # `solver.high_solver.{prior_mean,prior_std}` field surface that
            # HierarchicalSolver -> CEMSolver consumes).
            if 'high_solver' not in cfg.solver:
                raise KeyError(
                    "auto_z_prior.enabled=True but cfg.solver has no "
                    "'high_solver' field. This flag only applies to "
                    "HierarchicalSolver-style configs (pusht_hwm, "
                    "pusht_lewm_hwm). Disable it for flat-CEM configs."
                )
            cfg.solver.high_solver.prior_mean = prior_stats['mean']
            cfg.solver.high_solver.prior_std = prior_stats['std']
            print(
                f'[eval] auto_z_prior -> prior_mean / prior_std injected into '
                f'cfg.solver.high_solver (n={prior_stats["n_samples"]} samples).'
            )

        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        policy = swm.policy.RandomPolicy()

    # Eval results go in <STABLEWM_HOME>/eval/<DATE>__<EVAL_NAME>/, parallel to
    # checkpoints/. EVAL_NAME defaults to "<policy>__<dataset>" if not given.
    # Override via Hydra CLI: ``+eval_name=my_custom_name``.
    from datetime import datetime as _dt
    eval_name = cfg.get('eval_name')
    if not eval_name:
        policy_str = cfg.policy if cfg.policy != 'random' else 'random'
        # Replace path-unfriendly chars in policy id (it may be "runs/2026-..__name").
        policy_safe = str(policy_str).replace('/', '_')
        eval_name = f'{policy_safe}__{cfg.eval.dataset_name}'
    # Folder name: <DATE>__<HH-MM-SS>__<eval_name> — timestamp included so
    # repeated eval runs of the same policy/dataset don't overwrite each other.
    eval_run_id = (
        f"{_dt.now().strftime('%Y-%m-%d__%H-%M-%S')}__{eval_name}"
    )
    results_path = Path(
        swm.data.utils.get_cache_dir(), 'eval', eval_run_id
    )
    results_path.mkdir(parents=True, exist_ok=True)
    print(f'[eval] writing results to: {results_path}')

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {
        ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)
    }
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = (
        'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    )
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data('step_idx') <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), 'valid starting points found for evaluation.')

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)['step_idx']

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError(
            'Not enough episodes with sufficient length for evaluation.'
        )

    world.set_policy(policy)

    autocast_ctx = torch.autocast(
        device_type='cuda',
        dtype=torch.bfloat16,
        enabled=cfg.get('bf16', False),
    )

    if cfg.get('compile', False):
        print('Warming up compiled model...')
        warmup_autocast_ctx = torch.autocast(
            device_type='cuda',
            dtype=torch.bfloat16,
            enabled=cfg.get('bf16', False),
        )
        with warmup_autocast_ctx:
            n = world.num_envs
            # API: world.evaluate(dataset=...) — there is no `evaluate_from_dataset`
            # in current world.py. Param names also changed:
            #   goal_offset_steps → goal_offset
            #   video_path        → video
            world.evaluate(
                dataset=dataset,
                start_steps=eval_start_idx.tolist()[:n],
                goal_offset=cfg.eval.goal_offset_steps,
                eval_budget=cfg.eval.eval_budget,
                episodes_idx=eval_episodes.tolist()[:n],
                callables=OmegaConf.to_container(
                    cfg.eval.get('callables'), resolve=True
                ),
                # No videos during warmup — only the real eval below.
            )
        print('Warmup done.')

    # Where to save per-episode mp4 videos. Disable by setting cfg.save_videos=false.
    video_dir = results_path / 'videos' if cfg.get('save_videos', True) else None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    with autocast_ctx:
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=eval_start_idx.tolist(),
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget,
            episodes_idx=eval_episodes.tolist(),
            callables=OmegaConf.to_container(
                cfg.eval.get('callables'), resolve=True
            ),
            video=str(video_dir) if video_dir is not None else None,
        )
    end_time = time.time()

    # ─── Pretty per-episode result table ───────────────────────────────────
    # Concise table — env idx + status only. ep_idx/start are kept in the
    # mp4 filename for reproducibility / debugging (you can map a video back
    # to its dataset scenario from the filename alone).
    n_ep = len(eval_episodes)
    successes = metrics.get('episode_successes', np.zeros(n_ep, dtype=bool))
    sr = metrics.get('success_rate', 0.0)
    print('\n' + '=' * 40)
    print(f'  Per-episode results  ({sr:.1f}% = '
          f'{int(np.sum(successes))}/{n_ep})')
    print('=' * 40)
    print(f'  {"env":>4}   status')
    print('  ' + '-' * 16)
    for i, ok in enumerate(successes.tolist()):
        mark = 'success' if ok else ' fail  '
        print(f'  {i:>4d}   [{mark}]')
    print('=' * 40)
    print(f'  Total wallclock: {end_time - start_time:.1f}s')
    print('=' * 40)

    # ─── Per-frame overlay video + per-episode metric plot ─────────────────
    # See scripts/plan/_eval_viz.py — uses world.py's new ``frames`` and
    # ``trajectories`` outputs to render annotated mp4 (border + pos/ang text)
    # and matplotlib plot (joint pos / decomposed / angle, with thresholds).
    if video_dir is not None:
        from _eval_viz import render_per_episode_artifacts
        render_per_episode_artifacts(
            results_path,
            metrics,
            eval_episodes.tolist(),
        )

    print(metrics)

    # ─── Persist results to disk ───────────────────────────────────────────
    # Dispatch on cfg.output.save_mode:
    #   'end'         — one aggregate file at output.filename (current
    #                   behavior; all episodes appended in a single block).
    #   'per_episode' — one file per episode under episodes/, plus a single
    #                   config.yaml dump at the run root. Lets per-ep results
    #                   be inspected (or recovered) without parsing one big
    #                   file. The aggregate is still printed to stdout.
    save_mode = cfg.output.get('save_mode', 'end')
    assert save_mode in ('end', 'per_episode'), (
        f"output.save_mode must be 'end' or 'per_episode', got {save_mode!r}"
    )
    wallclock = end_time - start_time

    if save_mode == 'end':
        results_file = results_path / cfg.output.filename
        results_file.parent.mkdir(parents=True, exist_ok=True)
        with results_file.open('a') as f:
            f.write('\n')  # separate from previous runs

            f.write('==== CONFIG ====\n')
            f.write(OmegaConf.to_yaml(cfg))
            f.write('\n')

            f.write('==== RESULTS ====\n')
            f.write(f'success_rate: {sr:.2f}%  '
                    f'({int(np.sum(successes))}/{n_ep})\n')
            f.write(f'evaluation_time: {wallclock:.1f} seconds\n\n')

            f.write('==== PER-EPISODE ====\n')
            f.write(f'  {"env":>4} {"ep_idx":>8} {"start":>6}   status\n')
            f.write('  ' + '-' * 36 + '\n')
            for i, (ep_id, st, ok) in enumerate(zip(
                    eval_episodes.tolist(),
                    eval_start_idx.tolist(),
                    successes.tolist())):
                mark = 'success' if ok else ' fail  '
                f.write(f'  {i:>4d} {ep_id:>8d} {st:>6d}   [{mark}]\n')
            f.write('\n')

            # Raw metrics dict (numpy arrays) for downstream parsing.
            f.write('==== RAW METRICS ====\n')
            f.write(f'metrics: {metrics}\n')
    else:  # 'per_episode'
        # Single shared config — avoids duplicating ~hundreds of lines per ep.
        (results_path / 'config.yaml').write_text(OmegaConf.to_yaml(cfg))
        ep_dir = results_path / 'episodes'
        ep_dir.mkdir(parents=True, exist_ok=True)

        traj_dict = metrics.get('trajectories', {})
        goal_offset = cfg.eval.goal_offset_steps
        for i, (ep_id, st, ok) in enumerate(zip(
                eval_episodes.tolist(),
                eval_start_idx.tolist(),
                successes.tolist())):
            tag = 'success' if ok else 'fail'
            # success_step is recorded once on the first terminated step
            # inside world.py:_evaluate_from_dataset (see on_step).
            sstep = traj_dict.get(i, {}).get('success_step', -1) if isinstance(
                traj_dict.get(i), dict) else -1
            if isinstance(sstep, np.ndarray):
                sstep = int(sstep.item())
            success_step = int(sstep) if sstep is not None else -1

            path = ep_dir / (
                f'ep_{i:02d}__epidx_{ep_id}__start_{st}__{tag}.txt'
            )
            path.write_text(
                '==== EPISODE ====\n'
                f'env_idx: {i}\n'
                f'ep_idx: {ep_id}\n'
                f'start_step: {st}\n'
                f'goal_offset: {goal_offset}\n'
                '\n'
                '==== RESULT ====\n'
                f'status: {tag}\n'
                f'success_step: {success_step}\n'
            )


if __name__ == '__main__':
    run()
