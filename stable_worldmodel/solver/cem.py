"""Cross Entropy Method solver for model-based planning."""

import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box
from loguru import logger as logging

from .solver import Costable


class CEMSolver:
    """Cross Entropy Method solver for action optimization.

    Args:
        model: World model implementing the Costable protocol.
        batch_size: Number of environments to process in parallel.
        num_samples: Number of action candidates to sample per iteration.
        var_scale: Initial variance scale for the action distribution.
        n_steps: Number of CEM iterations.
        topk: Number of elite samples to keep for distribution update.
        prior_mean: optional per-coordinate cold-start mean (length =
            action_dim). When given, ``init_action_distrib`` seeds the
            distribution mean from this empirical vector instead of zeros.
        prior_std: optional per-coordinate cold-start std (length =
            action_dim). When given, the cold-start std is this empirical
            vector instead of the isotropic ``var_scale`` — and
            ``var_scale`` is then ignored for the cold start.
        device: Device for tensor computations.
        seed: Random seed for reproducibility.
        tag: Optional label prefixed to stdout progress lines so callers
            can tell solvers apart (e.g. 'HIGH' / 'LOW' for the two child
            solvers of HierarchicalSolver). Diagnostic only.
        log_every: Print a progress line every N CEM iterations. 0 means
            auto (~10 lines spread across ``n_steps``). Diagnostic only;
            no effect on the optimization result.
    """

    def __init__(
        self,
        model: Costable,
        batch_size: int = 1,
        num_samples: int = 300,
        var_scale: float = 1,
        n_steps: int = 30,
        topk: int = 30,
        var_ema: float = 0.0,
        prior_mean: list[float] | None = None,
        prior_std: list[float] | None = None,
        device: str | torch.device = 'cpu',
        seed: int = 1234,
        tag: str = '',
        log_every: int = 0,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.var_scale = var_scale
        self.num_samples = num_samples
        self.n_steps = n_steps
        self.topk = topk
        # var_ema: EMA smoothing on the variance update across CEM iterations.
        # 0.0 = pure sample std (default, prior behavior). > 0 = mix old var
        # with new sample std. Paper Table 10 (Push-T HWM): HIGH=0.9, LOW=0.8.
        self.var_ema = float(var_ema)
        # prior_mean / prior_std: optional per-coordinate empirical cold-start
        # prior for `init_action_distrib`. Default None -> behaviour is
        # byte-identical to the upstream solver (zero mean, isotropic
        # var_scale). When set, the CEM cold start samples from
        # N(prior_mean, prior_std) per dim so the search begins on the
        # trained latent manifold (HWM LeWM-HWM Push-T: z_macro is neither
        # zero-mean nor isotropic). Lengths are validated against action_dim
        # in init_action_distrib (action_dim is unknown until configure()).
        self.prior_mean = (
            None if prior_mean is None
            else torch.as_tensor(list(prior_mean), dtype=torch.float32)
        )
        self.prior_std = (
            None if prior_std is None
            else torch.as_tensor(list(prior_std), dtype=torch.float32)
        )
        if self.prior_mean is not None or self.prior_std is not None:
            logging.info(
                f"[CEM:{tag or '?'}] empirical cold-start prior active "
                f"(prior_mean={'set' if self.prior_mean is not None else 'none'}, "
                f"prior_std={'set' if self.prior_std is not None else 'none'})"
            )
        self.device = device
        # Diagnostic progress logging (no effect on the optimization).
        # ``tag`` labels the solver in stdout; ``log_every`` throttles the
        # per-iteration heartbeat (0 -> auto).
        self.tag = tag
        self.log_every = int(log_every)
        self.torch_gen = torch.Generator(device=device).manual_seed(seed)
        try:
            self._dtype = next(model.parameters()).dtype
        except (AttributeError, StopIteration):
            self._dtype = torch.float32

    def configure(
        self, *, action_space: gym.Space, n_envs: int, config: Any
    ) -> None:
        """Configure the solver with environment specifications."""
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        self._configured = True

        if not isinstance(action_space, Box):
            logging.warning(
                f'Action space is discrete, got {type(action_space)}. CEMSolver may not work as expected.'
            )

    @property
    def n_envs(self) -> int:
        """Number of parallel environments."""
        return self._n_envs

    @property
    def action_dim(self) -> int:
        """Flattened action dimension including action_block grouping."""
        return self._action_dim * self._config.action_block

    @property
    def horizon(self) -> int:
        """Planning horizon in timesteps."""
        return self._config.horizon

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        """Make solver callable, forwarding to solve()."""
        return self.solve(*args, **kwargs)

    def init_action_distrib(
        self, n_envs: int, actions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize the action distribution parameters (mean and variance).

        Cold-start positions use the empirical per-coordinate prior
        (``prior_mean`` / ``prior_std``) when it was supplied at
        construction; otherwise they fall back to the upstream default
        (zero mean, isotropic ``var_scale``). Warm-started positions
        carried in ``actions`` are left untouched either way.
        """
        # --- Cold-start std: empirical per-dim prior, or isotropic var_scale.
        if self.prior_std is not None:
            assert self.prior_std.numel() == self.action_dim, (
                f'prior_std has {self.prior_std.numel()} entries but '
                f'action_dim={self.action_dim}'
            )
            var = (
                self.prior_std.to(dtype=self.dtype)
                .reshape(1, 1, -1)
                .expand(n_envs, self.horizon, self.action_dim)
                .contiguous()
            )
        else:
            var = self.var_scale * torch.ones(
                [n_envs, self.horizon, self.action_dim], dtype=self.dtype
            )

        mean = (
            torch.zeros([n_envs, 0, self.action_dim], dtype=self.dtype)
            if actions is None
            else actions
        )

        remaining = self.horizon - mean.shape[1]
        if remaining > 0:
            device = mean.device
            # --- Cold-start mean: empirical per-dim prior, or zeros.
            if self.prior_mean is not None:
                assert self.prior_mean.numel() == self.action_dim, (
                    f'prior_mean has {self.prior_mean.numel()} entries but '
                    f'action_dim={self.action_dim}'
                )
                new_mean = (
                    self.prior_mean.to(dtype=self.dtype)
                    .reshape(1, 1, -1)
                    .expand(n_envs, remaining, self.action_dim)
                    .contiguous()
                )
            else:
                new_mean = torch.zeros(
                    [n_envs, remaining, self.action_dim], dtype=self.dtype
                )
            mean = torch.cat([mean, new_mean], dim=1).to(device)

        return mean, var

    @torch.inference_mode()
    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        """Solve the planning problem using Cross Entropy Method."""
        start_time = time.time()
        outputs = {
            'costs': [],
            'mean': [],  # History of means
            'var': [],  # History of vars
        }

        # Batch size is taken from info_dict so callers can solve for a subset of envs
        total_envs = len(next(iter(info_dict.values())))

        # -- initialize the action distribution globally
        mean, var = self.init_action_distrib(total_envs, init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)

        # -- diagnostic heartbeat. With batch_size=1 the outer loop runs once
        # per env, each iteration doing n_steps CEM iterations; without these
        # prints the solver is silent for the whole solve (hours at paper
        # scale), making "slow" indistinguishable from "deadlocked".
        n_batches = (total_envs + self.batch_size - 1) // self.batch_size
        log_every = self.log_every or max(1, self.n_steps // 10)
        tag = f"[CEM{':' + self.tag if self.tag else ''}]"
        print(
            f'{tag} solve start: {total_envs} env(s), '
            f'batch_size={self.batch_size} -> {n_batches} batch(es); '
            f'n_steps={self.n_steps}, num_samples={self.num_samples}, '
            f'horizon={self.horizon}',
            flush=True,
        )

        # --- Iterate over batches ---
        for batch_i, start_idx in enumerate(
            range(0, total_envs, self.batch_size)
        ):
            end_idx = min(start_idx + self.batch_size, total_envs)
            current_bs = end_idx - start_idx
            batch_t0 = time.time()
            print(
                f'{tag}  batch {batch_i + 1}/{n_batches} '
                f'(env {start_idx}..{end_idx - 1}) | '
                f'elapsed {time.time() - start_time:.0f}s',
                flush=True,
            )

            # Slice Distribution Parameters for current batch
            batch_mean = mean[start_idx:end_idx]
            batch_var = var[start_idx:end_idx]

            # Expand Info Dict for current batch
            expanded_infos = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    target_dtype = (
                        self.dtype if v_batch.is_floating_point() else None
                    )
                    v_batch = (
                        v_batch.to(device=self.device, dtype=target_dtype)
                        .unsqueeze(1)
                        .expand(
                            current_bs,
                            self.num_samples,
                            *v_batch.shape[1:],
                        )
                    )
                elif isinstance(v, np.ndarray):
                    v_batch = np.repeat(
                        v_batch[:, None, ...], self.num_samples, axis=1
                    )
                expanded_infos[k] = v_batch

            # Optimization Loop
            final_batch_cost = None

            for step in range(self.n_steps):
                # Sample action sequences: (Batch, Num_Samples, Horizon, Dim)
                candidates = torch.randn(
                    current_bs,
                    self.num_samples,
                    self.horizon,
                    self.action_dim,
                    generator=self.torch_gen,
                    device=self.device,
                    dtype=self.dtype,
                )

                # Scale and shift: (Batch, N, H, D) * (Batch, 1, H, D) + (Batch, 1, H, D)
                candidates = candidates * batch_var.unsqueeze(
                    1
                ) + batch_mean.unsqueeze(1)

                # Force the first sample to be the current mean
                candidates[:, 0] = batch_mean

                # Evaluate candidates
                costs = self.model.get_cost(expanded_infos, candidates)

                assert isinstance(costs, torch.Tensor), (
                    f'Expected cost to be a torch.Tensor, got {type(costs)}'
                )
                assert (
                    costs.ndim == 2
                    and costs.shape[0] == current_bs
                    and costs.shape[1] == self.num_samples
                ), (
                    f'Expected cost to be of shape ({current_bs}, {self.num_samples}), got {costs.shape}'
                )

                # Select Top-K
                # topk_vals: (Batch, K), topk_inds: (Batch, K)
                topk_vals, topk_inds = torch.topk(
                    costs, k=self.topk, dim=1, largest=False
                )

                # Gather Top-K Candidates
                # We need to select the specific candidates corresponding to topk_inds
                batch_indices = (
                    torch.arange(current_bs, device=self.device)
                    .unsqueeze(1)
                    .expand(-1, self.topk)
                )

                # Indexing: candidates[batch_idx, sample_idx]
                # Result shape: (Batch, K, Horizon, Dim)
                topk_candidates = candidates[batch_indices, topk_inds]

                # Update Mean and Variance based on Top-K.
                # Variance gets an EMA blend with the previous-iter variance
                # (paper Table 10 HWM: var_ema=0.9 HIGH / 0.8 LOW for Push-T
                # d=50). var_ema=0 reduces to the prior pure-elites-std update.
                batch_mean = topk_candidates.mean(dim=1)
                new_var = topk_candidates.std(dim=1)
                if self.var_ema > 0.0:
                    batch_var = (
                        (1.0 - self.var_ema) * new_var
                        + self.var_ema * batch_var
                    )
                else:
                    batch_var = new_var

                # Update final cost for logging
                # We average the cost of the top elites
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

                # Heartbeat: print iteration progress + current elite cost.
                # Reuses final_batch_cost (already synced to CPU above) so it
                # adds no extra GPU sync.
                if (
                    step == 0
                    or (step + 1) % log_every == 0
                    or step + 1 == self.n_steps
                ):
                    mean_cost = sum(final_batch_cost) / len(final_batch_cost)
                    print(
                        f'{tag}    step {step + 1}/{self.n_steps} '
                        f'elite_cost={mean_cost:.4f} | '
                        f'batch {time.time() - batch_t0:.0f}s '
                        f'total {time.time() - start_time:.0f}s',
                        flush=True,
                    )

            # Write results back to global storage
            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx] = batch_var

            # Store history/metadata
            outputs['costs'].extend(final_batch_cost)

        outputs['actions'] = mean.detach().cpu()
        outputs['mean'] = [mean.detach().cpu()]
        outputs['var'] = [var.detach().cpu()]

        print(f'CEM solve time: {time.time() - start_time:.4f} seconds')
        return outputs
