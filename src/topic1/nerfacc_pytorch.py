"""
Pure PyTorch implementations of core nerfacc functions.
Monkey-patches into nerfacc to avoid CUDA JIT compilation requiring MSVC.
"""

import torch
import torch.nn as nn
from typing import Callable, Optional, Tuple


# ============================================================
# Core volume rendering functions
# ============================================================


def render_weight_from_density(
    t_starts: torch.Tensor,
    t_ends: torch.Tensor,
    sigmas: torch.Tensor,
    ray_indices: Optional[torch.Tensor] = None,
    n_rays: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch implementation of nerfacc.render_weight_from_density.

    Computes alpha-compositing weights from density values along rays.

    Args:
        t_starts: (N,) start of each segment
        t_ends: (N,) end of each segment
        sigmas: (N,) density at each segment
        ray_indices: (N,) which ray each sample belongs to
        n_rays: total number of rays

    Returns:
        weights: (N,) alpha-compositing weights
        trans: (N,) transmittance at each segment
        alphas: (N,) alpha at each segment
    """
    deltas = t_ends - t_starts
    alphas = 1.0 - torch.exp(-sigmas * deltas)

    if ray_indices is None:
        return _render_weight_batched(t_starts, t_ends, sigmas)
    if n_rays is None:
        n_rays = int(ray_indices.max().item()) + 1

    n = t_starts.shape[0]
    device = t_starts.device
    T = 1.0 - alphas + 1e-10

    # Sort by ray_indices so samples from each ray are contiguous
    sort_idx = ray_indices.argsort()
    unsort_idx = sort_idx.argsort()

    alphas_sorted = alphas[sort_idx]
    ray_indices_sorted = ray_indices[sort_idx]
    T_sorted = T[sort_idx]

    # Vectorized exclusive cumprod per ray (no Python loops)
    cum_T = torch.cumprod(T_sorted, dim=0)
    trans_sorted = torch.ones(n, device=device)
    trans_sorted[1:] = cum_T[:-1]

    # Reset transmittance to 1.0 at ray boundaries
    ray_diff = ray_indices_sorted[1:] != ray_indices_sorted[:-1]
    boundary_mask = torch.cat(
        [torch.tensor([True], device=device), ray_diff]
    )
    trans_sorted[boundary_mask] = 1.0

    # Unsort back to original order
    trans = trans_sorted[unsort_idx]
    weights = trans * alphas

    return weights, trans, alphas


def _render_weight_batched(t_starts, t_ends, sigmas):
    """Handle batched input (n_rays, n_samples)."""
    deltas = t_ends - t_starts
    alphas = 1.0 - torch.exp(-sigmas * deltas)
    T = torch.cumprod(1.0 - alphas + 1e-10, dim=-1)
    trans = torch.cat(
        [torch.ones_like(T[..., :1]), T[..., :-1]], dim=-1
    )
    weights = trans * alphas
    return weights, trans, alphas


def accumulate_along_rays(
    weights: torch.Tensor,
    values: Optional[torch.Tensor] = None,
    ray_indices: Optional[torch.Tensor] = None,
    n_rays: Optional[int] = None,
) -> torch.Tensor:
    """Pure PyTorch implementation of nerfacc.accumulate_along_rays.

    Accumulates values along rays according to alpha-compositing weights.

    Args:
        weights: (N,) alpha-compositing weights
        values: (N, C) values to accumulate, or None to accumulate weights only
        ray_indices: (N,) which ray each sample belongs to
        n_rays: total number of rays

    Returns:
        (n_rays, C) or (n_rays, 1) accumulated result
    """
    if ray_indices is None or n_rays is None:
        raise ValueError("ray_indices and n_rays are required for packed input")

    device = weights.device

    if values is None:
        values = torch.ones(weights.shape[0], 1, device=device)
    if values.dim() == 1:
        values = values.unsqueeze(-1)

    weighted = weights.unsqueeze(-1) * values
    output = torch.zeros(n_rays, weighted.shape[-1], device=device)
    ray_indices_long = ray_indices.long()
    output.scatter_add_(0, ray_indices_long.unsqueeze(-1).expand_as(weighted), weighted)
    return output


def render_transmittance_from_density(
    t_starts: torch.Tensor,
    t_ends: torch.Tensor,
    sigmas: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch implementation of nerfacc.render_transmittance_from_density.

    For batched input: (n_rays, n_samples).

    Returns:
        trans: (n_rays, n_samples) transmittance at each segment start
        alphas: (n_rays, n_samples) alpha at each segment
    """
    deltas = t_ends - t_starts
    alphas = 1.0 - torch.exp(-sigmas * deltas)
    T = torch.cumprod(1.0 - alphas + 1e-10, dim=-1)
    trans = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], dim=-1)
    return trans, alphas


# ============================================================
# CDF-based importance sampling
# ============================================================


def importance_sampling(
    intervals,
    cdfs: torch.Tensor,
    n_samples: int,
    stratified: bool = False,
) -> Tuple:
    """Pure PyTorch implementation of nerfacc.importance_sampling.

    Draw samples from a CDF using inverse CDF sampling.

    Args:
        intervals: RayIntervals object with .vals attribute
        cdfs: (n_rays, n_edges) CDF values at interval edges
        n_samples: number of new samples to draw
        stratified: whether to use stratified sampling

    Returns:
        new_intervals: RayIntervals with new samples
        sample_indices: indices for debugging
    """
    from nerfacc.data_specs import RayIntervals

    device = cdfs.device
    n_rays = cdfs.shape[0]

    if stratified:
        samples = torch.rand(n_rays, n_samples, device=device)
        samples = (samples + torch.arange(n_samples, device=device).float()) / n_samples
    else:
        samples = torch.rand(n_rays, n_samples, device=device)

    # Find which interval each sample falls into using searchsorted
    # cdfs shape: (n_rays, n_edges), sorted along last dim
    idx = torch.searchsorted(cdfs, samples, right=False)
    idx = torch.clamp(idx, 1, cdfs.shape[-1] - 1)

    # Linear interpolation within the interval
    cdf_lo = torch.gather(cdfs, -1, idx - 1)
    cdf_hi = torch.gather(cdfs, -1, idx)
    t_lo = torch.gather(intervals.vals, -1, idx - 1)
    t_hi = torch.gather(intervals.vals, -1, idx)

    frac = (samples - cdf_lo) / (cdf_hi - cdf_lo + 1e-10)
    t_new = t_lo + frac * (t_hi - t_lo)

    new_intervals = RayIntervals(vals=t_new)
    return new_intervals, None


# ============================================================
# searchsorted (used by some nerfacc code paths)
# ============================================================


def searchsorted(sorted_sequence, values, **kwargs):
    """Pure PyTorch fallback for nerfacc.searchsorted."""
    return torch.searchsorted(sorted_sequence, values, **kwargs)


# ============================================================
# OCC grid estimator (simplified, without CUDA)
# ============================================================


class OccGridEstimator(nn.Module):
    """Pure PyTorch occupancy grid estimator (replaces nerfacc.OccGridEstimator).

    Uses a simple uniform grid to track occupancy. Does NOT use CUDA.
    """

    def __init__(self, roi_aabb, resolution=128, levels=1):
        super().__init__()
        roi_aabb = torch.as_tensor(roi_aabb, dtype=torch.float32).reshape(2, 3)
        self.register_buffer("roi_aabb", roi_aabb)
        if isinstance(resolution, int):
            resolution = [resolution] * 3
        self.resolution = list(resolution)
        self.levels = levels

        self.register_buffer(
            "occs",
            torch.ones([levels] + self.resolution, dtype=torch.bool),
        )
        self.register_buffer(
            "binaries",
            torch.ones([levels] + self.resolution + [1], dtype=torch.bool),
        )

    @torch.no_grad()
    def update_every_n_steps(self, step, occ_eval_fn=None, occ_thre=1e-2, ema_decay=0.95, warmup_steps=256, n=16):
        """No-op update (spatial skipping is disabled in pure PyTorch fallback)."""
        pass

    @torch.no_grad()
    def sampling(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        sigma_fn=None,
        alpha_fn=None,
        near_plane: float = 0.0,
        far_plane: float = 1e10,
        t_min: Optional[torch.Tensor] = None,
        t_max: Optional[torch.Tensor] = None,
        render_step_size: float = 0.001,
        early_stop_eps: float = 1e-4,
        alpha_thre: float = 0.0,
        stratified: bool = False,
        cone_angle: float = 0.0,
    ):
        """Uniform sampling along rays (no spatial skipping without CUDA)."""
        n_rays = rays_o.shape[0]
        device = rays_o.device

        near = (
            torch.full((n_rays,), near_plane, device=device)
            if t_min is None
            else torch.clamp(t_min, min=near_plane)
        )
        far = (
            torch.full((n_rays,), far_plane, device=device)
            if t_max is None
            else torch.clamp(t_max, max=far_plane)
        )

        # Compute AABB intersection for each ray
        t0, t1 = _ray_aabb_intersect_pytorch(rays_o, rays_d, self.roi_aabb)
        t0 = t0.to(device)
        t1 = t1.to(device)

        near = torch.max(near, t0)
        far = torch.min(far, t1)

        # Uniform sampling (reduced max for performance without occupancy pruning)
        n_samples = max(1, int(2.0 * self.resolution[0] / render_step_size))
        n_samples = min(n_samples, 256)

        t_vals = torch.linspace(0.0, 1.0, n_samples + 1, device=device)
        if stratified:
            t_vals = t_vals + torch.rand(n_rays, 1, device=device) / n_samples
        t_vals = near.unsqueeze(-1) + (far - near).unsqueeze(-1) * t_vals

        t_starts = t_vals[:, :-1].reshape(-1)
        t_ends = t_vals[:, 1:].reshape(-1)
        ray_indices = (
            torch.arange(n_rays, device=device)
            .unsqueeze(-1)
            .expand(-1, n_samples)
            .reshape(-1)
        )

        return ray_indices, t_starts, t_ends


def _ray_aabb_intersect_pytorch(rays_o, rays_d, aabb):
    """Pure PyTorch ray-AABB intersection."""
    t_min = (aabb[0] - rays_o) / (rays_d + 1e-10)
    t_max = (aabb[1] - rays_o) / (rays_d + 1e-10)
    t1 = torch.min(t_min, t_max)
    t2 = torch.max(t_min, t_max)
    near = t1.max(dim=-1).values
    far = t2.min(dim=-1).values
    near = torch.clamp(near, min=0.0)
    return near, far


# ============================================================
# Monkey-patch into nerfacc
# ============================================================


def patch_nerfacc():
    """Replace nerfacc CUDA functions with pure PyTorch implementations."""
    import nerfacc
    import nerfacc.cuda

    # Replace core volume rendering functions
    nerfacc.render_weight_from_density = render_weight_from_density
    nerfacc.accumulate_along_rays = accumulate_along_rays
    nerfacc.render_transmittance_from_density = render_transmittance_from_density

    # Replace OccGridEstimator
    nerfacc.OccGridEstimator = OccGridEstimator

    # Replace CUDA functions that are imported by other modules
    import nerfacc.volrend
    nerfacc.volrend.render_weight_from_density = render_weight_from_density
    nerfacc.volrend.accumulate_along_rays = accumulate_along_rays
    nerfacc.volrend.render_transmittance_from_density = render_transmittance_from_density

    import nerfacc.pdf
    nerfacc.pdf.importance_sampling = importance_sampling
    nerfacc.pdf.searchsorted = searchsorted

    import nerfacc.estimators.occ_grid
    if hasattr(nerfacc.estimators.occ_grid, "OccGridEstimator"):
        nerfacc.estimators.occ_grid.OccGridEstimator = OccGridEstimator

    print("[nerfacc_pytorch] Successfully patched nerfacc with pure PyTorch implementations.")
    return nerfacc
