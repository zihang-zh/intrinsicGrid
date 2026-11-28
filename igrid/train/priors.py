"""Losses and priors of the decomposition: the opacity and Cauchy density losses, the observed-colour cache of the
surface voxels, the local (LIV) priors on R and S, black protection and sparse total variation."""

from __future__ import annotations

import itertools
import math
from typing import Dict, Mapping

import numpy as np
import torch
from tqdm import tqdm

from igrid.model import Rays, SparseGrid
from igrid.model.utils import OBSERVED_INTENSITY_CHANNEL_WEIGHTS, OBSERVED_INTENSITY_RELIABILITY_STRENGTH

# --- losses ---

# Local (LIV) edge priors on log reflectance rho and log shading ell over the detached positive-axis surface graph.
LIV_CHROMA_ALPHA = 15.0
LIV_REFLECTANCE_P = 0.8
LIV_REFLECTANCE_EPS = 1.0e-3
LIV_PRIOR_DENOM_EPS = 1.0e-8

_DIRECT_GRAD_DUMMIES = {}
_EMPTY_PAYLOAD = {}


def beta_opacity_loss(opacity: torch.Tensor, eps: float = 1e-3):
    """Neural Volumes beta prior that commits ray opacity toward 0 or 1."""
    if opacity.numel() == 0:
        return opacity.new_zeros(())
    alpha = opacity.reshape(-1).clamp(0.0, 1.0)
    return (torch.log(alpha + eps) + torch.log(1.0 - alpha + eps)).mean()


def _direct_grad_buffer(parameter: torch.Tensor, write: bool):
    """The gradient buffer of parameter (allocated when missing), or a shared empty tensor when nothing is written."""
    if not write:
        key = (str(parameter.device), parameter.dtype)
        dummy = _DIRECT_GRAD_DUMMIES.get(key)
        if dummy is None:
            dummy = torch.empty((0,), device=parameter.device, dtype=parameter.dtype)
            _DIRECT_GRAD_DUMMIES[key] = dummy
        return dummy
    if parameter.grad is None:
        parameter.grad = torch.zeros_like(parameter, memory_format=torch.contiguous_format)
    return parameter.grad


def cuda_liv_priors_forward_backward(
    grid: SparseGrid,
    surface_graph: dict,
    *,
    lambda_reflectance: float,
    lambda_shading: float,
    lambda_chroma: float = 0.0,
    loss_scale: float = 1.0,
    chroma_alpha: float = LIV_CHROMA_ALPHA,
    reflectance_p: float = LIV_REFLECTANCE_P,
    reflectance_eps: float = LIV_REFLECTANCE_EPS,
    denom_eps: float = LIV_PRIOR_DENOM_EPS,
):
    """Add the gradients of the local priors on the sampled surface edges to the R and S gradients (one kernel);
    returns the three detached loss terms."""
    for name, value in (
        ("lambda_reflectance", lambda_reflectance),
        ("lambda_shading", lambda_shading),
        ("lambda_chroma", lambda_chroma),
        ("loss_scale", loss_scale),
        ("chroma_alpha", chroma_alpha),
        ("reflectance_p", reflectance_p),
        ("reflectance_eps", reflectance_eps),
        ("denom_eps", denom_eps),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"LIV prior {name} must be finite and non-negative")
    from igrid.model import cuda_ops

    with torch.no_grad():
        write_rho = bool(
            loss_scale != 0.0 and (lambda_reflectance != 0.0 or lambda_chroma != 0.0) and grid.albedo_data.requires_grad
        )
        write_ell = bool(loss_scale != 0.0 and lambda_shading != 0.0 and grid.shading_data.requires_grad)
        grad_rho = _direct_grad_buffer(grid.albedo_data, write_rho)
        grad_ell = _direct_grad_buffer(grid.shading_data, write_ell)
        # The kernel's palette term is unused: empty payload and weight 0.
        device = grid.albedo_data.device
        for dtype in (torch.int32, torch.float32):
            if (str(device), dtype) not in _EMPTY_PAYLOAD:
                _EMPTY_PAYLOAD[(str(device), dtype)] = torch.empty(0, dtype=dtype, device=device)
        empty_int, empty_float = (
            _EMPTY_PAYLOAD[(str(device), torch.int32)],
            _EMPTY_PAYLOAD[(str(device), torch.float32)],
        )
        terms, _ = cuda_ops.liv_voxel_priors_forward_backward(
            grid.albedo_data,
            grid.shading_data,
            grid.obs_rgb_sum,
            grid.obs_weight_data,
            grid.obs_iw_sum,
            surface_graph["edge_u"],
            surface_graph["edge_v"],
            surface_graph["edge_confidence"],
            surface_graph["eligible_rows"],
            surface_graph["q_hat"],
            empty_int,
            empty_float,
            empty_float,
            grad_rho,
            grad_ell,
            loss_scale,
            lambda_reflectance,
            lambda_shading,
            lambda_chroma,
            chroma_alpha,
            reflectance_p,
            reflectance_eps,
            denom_eps,
            0.0,
            1.0e-3,
            False,
            write_rho,
            write_ell,
        )
        return terms[:3].detach()


def cuda_cauchy_forward_backward(grid: SparseGrid, *, loss_scale: float):
    """Add the exact gradient of the Plenoxels Cauchy density prior log(1 + 2 sigma^2) (mean over voxels, ReLU
    density) to the density gradient after the autograd backward; returns the detached loss."""
    from igrid.model import cuda_ops

    with torch.no_grad():
        write_gradient = bool(loss_scale != 0.0 and grid.density_data.requires_grad)
        grad_sigma = _direct_grad_buffer(grid.density_data, write_gradient)
        return (
            cuda_ops.voxel_cauchy_forward_backward(grid.density_data, grad_sigma, loss_scale, write_gradient)
            .reshape(())
            .detach()
        )


# --- observed-colour cache ---

_COUNTER = itertools.count(1)


def next_version():
    """Version number of the next cache or graph build (the graph version seeds the LIV voxel order)."""
    return next(_COUNTER)


def observed_intensity_reliability(
    rgb: torch.Tensor,
    strength: float = OBSERVED_INTENSITY_RELIABILITY_STRENGTH,
) -> torch.Tensor:
    """Return the detached LIV dark-pixel reliability for native-sRGB rays."""
    channel_weights = rgb.new_tensor(OBSERVED_INTENSITY_CHANNEL_WEIGHTS)
    intensity = torch.sum(rgb.detach() * channel_weights, dim=-1, keepdim=True)
    return 1.0 - strength * (1.0 - intensity)


@torch.no_grad()
def _accumulate_batch_cuda(
    grid: SparseGrid,
    origins_world: torch.Tensor,
    dirs_world: torch.Tensor,
    ray_feature: torch.Tensor,
    ray_confidence: torch.Tensor,
    ray_iw: torch.Tensor,
    feature_sum: torch.Tensor,
    weight_sum: torch.Tensor,
    iw_sum: torch.Tensor,
    view_count: torch.Tensor,
    min_sample_weight: float,
    valid_basis_mass_min: float,
):
    """March one ray batch (observed_chroma_cache_forward): the dominant sample of every ray adds its colour,
    confidence-weighted, to the sums of its valid trilinear corners."""
    from igrid.model.cuda_ops import observed_chroma_cache_forward

    origins = grid.world2grid(origins_world)
    viewdirs = dirs_world / torch.norm(dirs_world, dim=-1, keepdim=True)
    gsz = grid._grid_size()
    dirs_grid = viewdirs * grid._const(grid._scaling * gsz, viewdirs.device)
    n = origins_world.size(0)
    device = origins_world.device
    dominant_rows = torch.full((n,), -1, dtype=torch.int32, device=device)
    dominant_confidence = torch.zeros((n, 1), dtype=torch.float32, device=device)
    observed_chroma_cache_forward(
        origins.contiguous(),
        dirs_grid.contiguous(),
        ray_feature.contiguous(),
        ray_confidence.contiguous(),
        ray_iw.contiguous(),
        grid.links,
        grid.density_data.detach(),
        feature_sum,
        weight_sum,
        iw_sum,
        view_count,
        dominant_rows,
        dominant_confidence,
        torch.full_like(dominant_rows, -1),  # dominant sample index
        torch.zeros_like(dominant_confidence),  # dominant weight
        torch.full((n, 8), -1, dtype=torch.int32, device=device),  # corner rows
        torch.zeros((n, 8), dtype=torch.float32, device=device),  # corner basis
        torch.zeros_like(dominant_confidence),  # valid basis mass
        float(grid.opt.step_size),
        float(grid.stop_thresh),
        float(grid.opt.near_clip),
        float(min_sample_weight),
        float(valid_basis_mass_min),
        True,  # all valid trilinear corners
    )


@torch.no_grad()
def build_observed_chroma_cache(
    grid: SparseGrid,
    rays: Rays,
    foreground_rgb: torch.Tensor,
    confidence: torch.Tensor,
    *,
    batch_size: int = 65536,
    min_sample_weight: float = 0.0,
    color_space: str = "working",
    valid_basis_mass_min: float = 0.0,
    intensity_reliability_strength: float = OBSERVED_INTENSITY_RELIABILITY_STRENGTH,
    q_scale_sigma_thresh: float = 0.1,
    progress: bool = True,
) -> Dict[str, object]:
    """Build the detached observed-RGB statistics of the stored voxels (sums of colour, confidence, intensity
    reliability and view count) from the foreground colours of rays and their per-ray confidence; installs them on
    grid with the confidence scale q_scale (median weight of the dense voxels)."""
    device = grid.links.device
    origins = rays.origins.to(device=device).contiguous()
    dirs = rays.dirs.to(device=device).contiguous()
    rgb = foreground_rgb.to(device=device).contiguous().to(device=device, dtype=torch.float32)
    confidence = confidence.to(device=device, dtype=torch.float32).contiguous()
    iw = observed_intensity_reliability(rgb, strength=intensity_reliability_strength).to(
        device=device, dtype=torch.float32
    )

    feature_sum = torch.zeros(grid.capacity, 3, dtype=torch.float32, device=device)
    weight_sum = torch.zeros(grid.capacity, 1, dtype=torch.float32, device=device)
    iw_sum = torch.zeros(grid.capacity, 1, dtype=torch.float32, device=device)
    view_count = torch.zeros(grid.capacity, 1, dtype=torch.int32, device=device)
    n_rays = int(origins.shape[0])
    iterator = range(0, n_rays, batch_size)
    if progress:
        iterator = tqdm(iterator, desc="Observed rgb", leave=False)
    for start in iterator:
        end = min(start + batch_size, n_rays)
        _accumulate_batch_cuda(
            grid,
            origins[start:end],
            dirs[start:end],
            rgb[start:end],
            confidence[start:end],
            iw[start:end],
            feature_sum,
            weight_sum,
            iw_sum,
            view_count,
            min_sample_weight,
            valid_basis_mass_min,
        )

    buffer = torch.zeros_like(feature_sum)
    active = weight_sum.squeeze(-1) > 0.0
    buffer[active] = feature_sum[active] / weight_sum[active]
    activated_density = grid.act_fn(grid.density_data.detach()).reshape(-1)
    q_values = weight_sum.reshape(-1)
    q_support = (activated_density > q_scale_sigma_thresh) & (q_values > 0.0)
    q_scale = float(torch.median(q_values[q_support]).item()) if torch.any(q_support) else 0.0
    cache_version = next_version()
    grid.set_observed_chroma(
        buffer,
        weight_sum,
        rgb_sum=feature_sum,
        iw_sum=iw_sum,
        view_count=view_count,
        buffer_mode="rgb",
        color_space=color_space,
        valid_basis_mass_min=valid_basis_mass_min,
        intensity_reliability_strength=intensity_reliability_strength,
        q_scale_sigma_thresh=q_scale_sigma_thresh,
        q_scale=q_scale,
        version=cache_version,
    )
    return dict(used_rays=n_rays, q_scale=q_scale, cache_version=cache_version)


# --- priors ---

SURFACE_GRAPH_OFFSETS = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
)
SURFACE_SIGMA_THRESH = 0.1
SURFACE_Q_MIN = 1.0e-2
SURFACE_Q_SCALE_EPS = 1.0e-8


def build_surface_graph(
    grid,
    *,
    sigma_thresh: float = SURFACE_SIGMA_THRESH,
    q_min: float = SURFACE_Q_MIN,
    q_scale_eps: float = SURFACE_Q_SCALE_EPS,
) -> Dict[str, object]:
    """The positive-axis graph of the surface voxels (activated density > sigma_thresh, observed weight > q_min),
    from the detached cache. Edges are listed once in (+x, +y, +z) axis-major order; their confidence is the geometric
    mean of the normalised weights q_hat = 1 - exp(-q / q_scale). A zero q_scale yields an empty graph."""
    for name, value in (
        ("sigma_thresh", sigma_thresh),
        ("q_min", q_min),
        ("q_scale_eps", q_scale_eps),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")

    links = grid.links
    density = grid.act_fn(grid.density_data.detach()).reshape(-1)
    q_value = grid.obs_weight_data.detach().reshape(-1)

    q_scale = float(getattr(grid, "observed_q_scale", 0.0))
    q_hat = torch.zeros_like(q_value, dtype=torch.float32)
    if q_scale > 0.0:
        q_float = q_value.to(dtype=torch.float32)
        denominator = max(q_scale, q_scale_eps)
        q_hat = (-torch.expm1(-q_float / denominator)).clamp_(0.0, 1.0)
        row_eligible = (density > sigma_thresh) & (q_value > q_min)
    else:
        row_eligible = torch.zeros_like(q_value, dtype=torch.bool)

    stored_coords = torch.nonzero(links >= 0, as_tuple=False)
    stored_rows = links[stored_coords[:, 0], stored_coords[:, 1], stored_coords[:, 2]].long()
    keep = row_eligible[stored_rows]
    eligible_coords = stored_coords[keep]
    eligible_rows = stored_rows[keep]

    edge_u_parts = []
    edge_v_parts = []
    edge_axis_parts = []
    edge_confidence_parts = []
    shape = links.shape
    for axis, offset in enumerate(SURFACE_GRAPH_OFFSETS):
        neighbor_coords = eligible_coords + torch.tensor(offset, dtype=torch.long, device=links.device)
        inbounds = (
            (neighbor_coords[:, 0] >= 0)
            & (neighbor_coords[:, 0] < shape[0])
            & (neighbor_coords[:, 1] >= 0)
            & (neighbor_coords[:, 1] < shape[1])
            & (neighbor_coords[:, 2] >= 0)
            & (neighbor_coords[:, 2] < shape[2])
        )
        safe = neighbor_coords.clamp_min(0)
        if safe.numel() > 0:
            safe[:, 0].clamp_max_(shape[0] - 1)
            safe[:, 1].clamp_max_(shape[1] - 1)
            safe[:, 2].clamp_max_(shape[2] - 1)
        neighbor_rows = links[safe[:, 0], safe[:, 1], safe[:, 2]].long()
        valid = inbounds & (neighbor_rows >= 0)
        valid = valid & row_eligible[neighbor_rows.clamp_min(0)]
        u_rows = eligible_rows[valid]
        v_rows = neighbor_rows[valid]
        confidence = torch.sqrt(q_hat[u_rows] * q_hat[v_rows])
        edge_u_parts.append(u_rows.to(torch.int32))
        edge_v_parts.append(v_rows.to(torch.int32))
        edge_axis_parts.append(torch.full((u_rows.numel(),), axis, dtype=torch.int8, device=links.device))
        edge_confidence_parts.append(confidence)

    return {
        "eligible_rows": eligible_rows.to(torch.int32),
        "eligible_coords": eligible_coords,
        "q_hat": q_hat,
        "edge_u": torch.cat(edge_u_parts),
        "edge_v": torch.cat(edge_v_parts),
        "edge_axis": torch.cat(edge_axis_parts),
        "edge_confidence": torch.cat(edge_confidence_parts),
        "version": next_version(),
    }


_SEED_MODULUS = (1 << 63) - 1


def ring_sampling_seed(training_seed: int, graph_version: int) -> int:
    """Seed of the voxel order for one surface graph: the training seed combined with the graph version."""
    return (int(training_seed) * 1_000_003 + int(graph_version)) % _SEED_MODULUS


class LivVoxelSampler:
    """Sample a fraction of the surface voxels per step with their positive-axis edges: a seeded permutation of the
    eligible voxels is cut into round(1 / fraction) slices, visited cyclically (every voxel once per cycle)."""

    def __init__(self, surface_graph: Mapping[str, object], *, fraction: float, training_seed: int) -> None:
        self.graph = surface_graph
        self.graph_version = int(surface_graph.get("version", 0))
        self.fraction = float(fraction)
        self.training_seed = int(training_seed)
        self.cycle_length = round(1.0 / self.fraction)

        eligible_rows = surface_graph["eligible_rows"]
        q_hat = surface_graph["q_hat"]
        edge_u = surface_graph["edge_u"]
        edge_axis = surface_graph["edge_axis"]
        device = eligible_rows.device

        eligible_count = int(eligible_rows.numel())
        anchor_position = torch.full((int(q_hat.numel()),), -1, dtype=torch.long, device=device)
        if eligible_count:
            anchor_position[eligible_rows.long()] = torch.arange(eligible_count, dtype=torch.long, device=device)
        edge_anchor_position = anchor_position[edge_u.long()]
        edge_table = torch.full((eligible_count, 3), -1, dtype=torch.long, device=device)
        if edge_u.numel():
            edge_table[edge_anchor_position, edge_axis.long()] = torch.arange(
                edge_u.numel(), dtype=torch.long, device=device
            )
        self._edge_table = edge_table.contiguous()
        self.ring_seed = ring_sampling_seed(self.training_seed, self.graph_version)
        if eligible_count:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.ring_seed)
            self._ring = (
                torch.randperm(eligible_count, generator=generator, device="cpu").to(device=device).contiguous()
            )
        else:
            self._ring = torch.empty((0,), dtype=torch.long, device=device)
        self._slots = {}

    def sample(self, global_step: int) -> dict[str, object]:
        """The surface graph restricted to the voxels of the slice of global_step and their edges."""
        eligible_rows = self.graph["eligible_rows"]
        eligible_count = int(eligible_rows.numel())
        cycle_slot = global_step % self.cycle_length
        # The selection depends only on (graph, slot): build it once per slot (host syncs only then), reuse afterwards.
        cached = self._slots.get(cycle_slot)
        if cached is None:
            begin = (cycle_slot * eligible_count) // self.cycle_length
            end = ((cycle_slot + 1) * eligible_count) // self.cycle_length
            positions = torch.sort(self._ring[begin:end]).values
            edge_indices = self._edge_table[positions].transpose(0, 1).reshape(-1)
            edge_indices = edge_indices[edge_indices >= 0].contiguous()
            cached = {
                "eligible_rows": eligible_rows.index_select(0, positions).contiguous(),
                **{
                    name: self.graph[name].index_select(0, edge_indices).contiguous()
                    for name in ("edge_u", "edge_v", "edge_axis", "edge_confidence")
                },
            }
            self._slots[cycle_slot] = cached
        return dict(self.graph, **cached)


def tags(rgb, support, eligible, cfg):
    """Dark-neutral (2) and, when enabled, bright-neutral (1) tags of the eligible voxels from their observed colour."""
    chroma = rgb / rgb.sum(1, keepdim=True).clamp_min(1e-8)
    valid = eligible & (support.reshape(-1) > 0) & torch.isfinite(rgb).all(1) & (rgb >= 0).all(1)
    spread = chroma.max(1).values - chroma.min(1).values
    neutral = valid & (spread <= cfg['chroma_range_max'])
    intensity = rgb.mean(1)
    result = torch.zeros(len(rgb), dtype=torch.int8, device=rgb.device)
    if cfg.get('white_enabled', True):
        result[neutral & (intensity >= cfg['white_min'])] = 1
    if cfg.get('black_enabled', True):
        result[neutral & (intensity <= cfg['black_max'])] = 2
    return result


class Buffer:
    """The dark-neutral prior of the prefix: voxels observed dark and neutral are pulled towards the black target
    reflectance (black/white rule of igrid.config.buffer_rule)."""

    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.selection = None

    @torch.no_grad()
    def rebuild(self, grid, graph, step):
        """Tag the surface voxels of graph from the current observed-colour cache."""
        rgb = grid.obs_rgb_sum / grid.obs_weight_data.reshape(-1, 1).clamp_min(1e-30)
        eligible = torch.zeros(grid.capacity, dtype=torch.bool, device=grid.device)
        eligible[graph['eligible_rows'].long()] = True
        self.selection = tags(rgb, grid.obs_weight_data, eligible, self.cfg)
        counts = torch.stack([(self.selection == 1).sum(), (self.selection == 2).sum(), eligible.sum()]).cpu().tolist()
        self.log('buffer_selection', dict(step=step, white=counts[0], black=counts[1], eligible=counts[2]))

    @torch.no_grad()
    def backward(self, grid, sample, coefficient, eps):
        from igrid.model.cuda_ops import _C

        if grid.albedo_data.grad is None:
            grid.albedo_data.grad = torch.zeros_like(grid.albedo_data)
        _C.chroma_buffer_backward(
            grid.albedo_data,
            grid.obs_rgb_sum,
            grid.obs_weight_data,
            grid.obs_iw_sum,
            sample['q_hat'],
            sample['eligible_rows'],
            self.selection,
            grid.albedo_data.grad,
            self.cfg['white_target'],
            self.cfg['black_target'],
            coefficient,
            eps,
        )


def sparse_tv_cuda(
    links,
    density,
    density_grad,
    lambda_density,
    frac,
    color=None,
    color_grad=None,
    lambda_color=0.0,
    touch=None,
    start=None,
):
    """Density TV (+ optional colour-field TV) on one contiguous block of max(int(frac * N), 1) cells. start: block
    start (default random); returns it so further fields can use the same block."""
    total = links.numel()
    n = max(int(frac * total), 1)
    start = np.random.randint(0, total) if start is None else int(start)
    empty = density.new_empty((0, 0))
    use_color = color is not None and lambda_color != 0
    from igrid.model.cuda_ops import _C

    _C.sparse_tv(
        links,
        start,
        n,
        density,
        density_grad,
        float(lambda_density),
        color if use_color else empty,
        color_grad if use_color else empty,
        float(lambda_color if use_color else 0.0),
        touch if touch is not None else torch.empty(0, dtype=torch.bool, device=links.device),
    )
    return start
