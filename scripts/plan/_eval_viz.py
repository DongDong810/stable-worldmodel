"""Post-eval visualization: per-frame text overlay + per-episode metric plot.

Used by ``eval_wm.py`` after ``world.evaluate(...)`` returns. Consumes the
``frames`` and ``trajectories`` arrays it now exposes (see
``world.py:_evaluate_from_dataset``) so we don't need to re-run the env.

Per PushT (``stable_worldmodel/envs/pusht/env.py:eval_state``) the success
criterion is BOTH:

    pos_diff   = ||goal_state[:4] - cur_state[:4]||₂  < 20    (px in 512²)
    angle_diff = |goal_state[4]   - cur_state[4]|     < π/9   (= 20°)

cur_state is the 7-dim PushT obs ``[ax, ay, bx, by, bθ, vx, vy]``. We
reconstruct ``cur_state[:5]`` per frame from ``trajectories[env_idx]`` keys
``pos_agent`` (2,) and ``block_pose`` (3 = block xy + angle).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


# PushT thresholds (env.py:eval_state)
POS_THRESH = 20.0
ANG_THRESH = np.pi / 9


def _compute_per_step_metrics(
    traj: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute pos_diff / angle_diff arrays from a single env's trajectory.

    These MUST match ``env.py:eval_state()`` exactly so the overlay's
    threshold crossings match the env's actual ``terminated`` flag.

    Args:
        traj: dict with at least
            'pos_agent'  (T, 2)
            'block_pose' (T, 3)   = (bx, by, angle_RAW — *not* mod 2π)
            'goal_state' (T, 7)   = [ax, ay, bx, by, bθ, vx, vy]
                                     (note bθ is also stored raw here)
            (constant over t — value at each step is the same goal)

    Note: env.eval_state uses ``cur_state`` from ``_get_obs()`` which applies
    ``block.angle % (2 * pi)``, but info['block_pose'] (which we receive
    here) stores the RAW angle. We re-apply the modulo to match.

    Returns:
        {
            'pos_diff':   (T,)    joint 4D L2 norm (agent_xy + block_xy)
            'pos_agent':  (T,)    ||agent_xy_diff||
            'pos_block':  (T,)    ||block_xy_diff||
            'ang_diff':   (T,)    |block_angle_diff|, wrapped to [0, π]
            'pos_ok':     (T,)    bool: pos_diff < threshold
            'ang_ok':     (T,)    bool: ang_diff < threshold
            'succ':       (T,)    bool: both ok
        }
    """
    if 'goal_state' not in traj or traj['goal_state'].size == 0:
        return {}
    goal = traj['goal_state'][0]                 # (7,) — constant over t
    pos_agent = traj['pos_agent']                # (T, 2)
    block_pose = traj['block_pose']              # (T, 3)  — raw angle in [2]

    # Match env._get_obs(): block.angle in [0, 2π).
    cur_block_xy = block_pose[:, :2]
    cur_block_ang = block_pose[:, 2] % (2 * np.pi)
    goal_block_ang = goal[4] % (2 * np.pi)       # also force-mod for safety

    cur_state = np.concatenate(
        [pos_agent, cur_block_xy], axis=1
    )                                            # (T, 4) = [ax, ay, bx, by]

    pos_diff_4d = np.linalg.norm(
        goal[:4] - cur_state, axis=1
    )                                            # joint 4D — exact env metric
    pos_agent_d = np.linalg.norm(
        goal[:2] - cur_state[:, :2], axis=1
    )                                            # decomposed: agent only
    pos_block_d = np.linalg.norm(
        goal[2:4] - cur_state[:, 2:4], axis=1
    )                                            # decomposed: block only
    ang_raw = np.abs(goal_block_ang - cur_block_ang)
    ang_diff = np.minimum(ang_raw, 2 * np.pi - ang_raw)

    pos_ok = pos_diff_4d < POS_THRESH
    ang_ok = ang_diff < ANG_THRESH
    return {
        'pos_diff':  pos_diff_4d,
        'pos_agent': pos_agent_d,
        'pos_block': pos_block_d,
        'ang_diff':  ang_diff,
        'pos_ok':    pos_ok,
        'ang_ok':    ang_ok,
        'succ':      pos_ok & ang_ok,
    }


# ────────────────────────────────────────────────────────────────────────────
# (A) Per-frame text overlay → re-saved video with status badge
# ────────────────────────────────────────────────────────────────────────────

def _put_text(img, text, org, color, font_scale=0.32, thickness=1):
    """putText with a 1-px black shadow for legibility on light bg."""
    import cv2
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = org
    # shadow
    cv2.putText(img, text, (x + 1, y + 1), font, font_scale,
                (0, 0, 0), thickness + 1, cv2.LINE_AA)
    # foreground
    cv2.putText(img, text, (x, y), font, font_scale,
                color, thickness, cv2.LINE_AA)


def _overlay_frame(
    frame: np.ndarray,
    step: int,
    n_steps: int,
    m: dict[str, float],
    success_step: int | None,
) -> np.ndarray:
    """Add small metric text + thin colored border to a single frame."""
    import cv2

    img = frame.copy()
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    h, w = img.shape[:2]

    # Thin border: green if both criteria pass, red otherwise.
    border = (0, 200, 0) if bool(m['succ']) else (200, 0, 0)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), border, 1)

    # Compact text (no background panel) with shadow for legibility.
    pos_color = (0, 220, 0) if m['pos_ok'] else (0, 110, 255)
    ang_color = (0, 220, 0) if m['ang_ok'] else (0, 110, 255)

    # Units:
    #   pos = ||(agent_xy_diff, block_xy_diff)||₂ in PIXELS (512² window).
    #         Joint metric — agent and block are BOTH in the L2 norm.
    #   ang = |block angle diff| in DEGREES (block rotation only).
    line_h = 12
    y = 12
    _put_text(img, f'step {step:>3d} / {n_steps - 1}', (4, y), (255, 255, 255))
    y += line_h
    _put_text(
        img,
        f'pos  {m["pos_diff"]:5.1f} / {POS_THRESH:.0f} (px)',
        (4, y), pos_color,
    )
    y += line_h
    _put_text(
        img,
        f'ang  {np.degrees(m["ang_diff"]):5.1f} / {np.degrees(ANG_THRESH):.0f} (deg)',
        (4, y), ang_color,
    )
    if success_step is not None and step >= success_step:
        y += line_h
        _put_text(img, f'success @ {success_step}', (4, y), (0, 220, 0))
    return img


def overlay_video(
    out_path: Path,
    frames: np.ndarray,
    metrics: dict[str, np.ndarray],
    success_step: int | None,
    fps: int = 15,
) -> None:
    """Re-encode a video with per-frame overlay using imageio + cv2."""
    import imageio

    n = frames.shape[0]
    out = imageio.get_writer(str(out_path), fps=fps, codec='libx264')
    try:
        for t in range(n):
            m_t = {k: v[t] for k, v in metrics.items() if v.ndim > 0}
            out.append_data(
                _overlay_frame(frames[t], t, n, m_t, success_step)
            )
    finally:
        out.close()


# ────────────────────────────────────────────────────────────────────────────
# (B) Per-episode plot (matplotlib): pos / angle metrics over time
# ────────────────────────────────────────────────────────────────────────────

def plot_episode(
    out_path: Path,
    metrics: dict[str, np.ndarray],
    success_step: int | None,
    title: str = '',
) -> None:
    """3-panel plot:  pos_diff (joint 4D), pos decomposed (agent+block), angle.
    Horizontal lines = thresholds. Vertical line = success step (if any).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = metrics['pos_diff'].shape[0]
    t = np.arange(n)

    fig, axes = plt.subplots(3, 1, figsize=(7, 6.5), sharex=True)
    fig.suptitle(title, fontsize=10)

    # 1) Joint 4D pos_diff (the actual success metric)
    ax = axes[0]
    ax.plot(t, metrics['pos_diff'], color='tab:blue', lw=1.6,
            label='|| state[:4] − goal[:4] ||')
    ax.axhline(POS_THRESH, color='gray', ls='--', lw=0.8, label=f'thresh={POS_THRESH:.0f}')
    ax.fill_between(t, 0, POS_THRESH, color='tab:green', alpha=0.07)
    ax.set_ylabel('pos_diff (px)')
    ax.set_title('Joint 4D position diff (success criterion)', fontsize=9)
    ax.legend(loc='upper right', fontsize=7)
    ax.grid(True, alpha=0.3)

    # 2) Decomposed agent vs block (informational)
    ax = axes[1]
    ax.plot(t, metrics['pos_agent'], color='tab:orange', lw=1.2, label='|| agent_xy ||')
    ax.plot(t, metrics['pos_block'], color='tab:purple', lw=1.2, label='|| block_xy ||')
    ax.set_ylabel('pos_diff (px)')
    ax.set_title('Decomposed: agent vs block', fontsize=9)
    ax.legend(loc='upper right', fontsize=7)
    ax.grid(True, alpha=0.3)

    # 3) Block angle diff
    ax = axes[2]
    ax.plot(t, np.degrees(metrics['ang_diff']), color='tab:red', lw=1.6,
            label='|block angle diff|')
    deg_thresh = np.degrees(ANG_THRESH)
    ax.axhline(deg_thresh, color='gray', ls='--', lw=0.8, label=f'thresh={deg_thresh:.0f}°')
    ax.fill_between(t, 0, deg_thresh, color='tab:green', alpha=0.07)
    ax.set_ylabel('angle (°)')
    ax.set_xlabel('step')
    ax.set_title('Block angle diff (success criterion)', fontsize=9)
    ax.legend(loc='upper right', fontsize=7)
    ax.grid(True, alpha=0.3)

    if success_step is not None:
        for ax in axes:
            ax.axvline(success_step, color='tab:green', ls='-', lw=1.2,
                       alpha=0.7, label=f'success @ {success_step}')

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(str(out_path), dpi=110, bbox_inches='tight')
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Top-level driver — called from eval_wm.py
# ────────────────────────────────────────────────────────────────────────────

def render_per_episode_artifacts(
    eval_run_dir: Path,
    metrics_dict: dict[str, Any],
    eval_episodes: list[int],
) -> None:
    """Generate annotated mp4s + per-ep plots from world.evaluate output.

    Inputs (everything optional; gracefully no-ops if frames absent):
        eval_run_dir : <STABLEWM_HOME>/eval/<DATE>__<NAME>/
        metrics_dict : world.evaluate() return — needs 'frames',
                       'trajectories', 'episode_successes'.
        eval_episodes: list of dataset episode ids (one per env).

    Writes:
        videos/env_<i>__success.mp4   (or __fail)  — overlay-annotated
        plots/env_<i>__success.png    (or __fail)  — metric curves
    """
    frames_dict = metrics_dict.get('frames')
    traj_dict = metrics_dict.get('trajectories')
    successes = metrics_dict.get('episode_successes')
    if frames_dict is None or traj_dict is None or successes is None:
        print('[viz] world.evaluate did not return frames/trajectories — '
              'skipping per-frame overlay & per-ep plots.')
        return

    video_dir = eval_run_dir / 'videos'
    plot_dir = eval_run_dir / 'plots'
    video_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    n_envs = len(successes)
    for i in range(n_envs):
        ok = bool(successes[i])
        tag = 'success' if ok else 'fail'
        traj = traj_dict.get(i, {})
        per_step = _compute_per_step_metrics(traj)
        if not per_step:
            continue
        success_step = traj.get('success_step')
        if isinstance(success_step, np.ndarray):
            success_step = int(success_step.item())

        # Overlay video
        frames = frames_dict.get(i)
        if frames is not None and len(frames) > 0:
            video_path = video_dir / f'env_{i:02d}__{tag}.mp4'
            try:
                overlay_video(video_path, frames, per_step, success_step)
            except Exception as e:
                print(f'[viz] overlay_video failed for env {i}: {e}')

        # Per-episode plot
        try:
            plot_episode(
                plot_dir / f'env_{i:02d}__{tag}.png',
                per_step,
                success_step,
                title=(
                    f'env {i}  |  ep_idx={int(eval_episodes[i])}'
                    f'  |  result: {tag}'
                    + (f' @ step {success_step}'
                       if (ok and success_step is not None) else '')
                ),
            )
        except Exception as e:
            print(f'[viz] plot_episode failed for env {i}: {e}')

    print(f'[viz] wrote {n_envs} overlay videos → {video_dir}')
    print(f'[viz] wrote {n_envs} per-ep plots  → {plot_dir}')
