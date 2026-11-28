"""The decomposition training loop (Trainer): prefix, fit and residual stage on one grid, with CUDA-graph replay of the
steady forward/backward part of a step; the optimizers (Adam with row-local updates and moment transfer across
upsamplings) and the prefix overview figure."""

from __future__ import annotations

import contextlib
import functools
import gc
import random
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from igrid.config import (
    PROGRESS,
    RUN_IMAGES,
    DecompositionLearningRates,
    apply_decomposition_learning_rates,
    apply_density_weight_decay,
    shape3,
)
from igrid.data import camera, set_event_log
from igrid.render import components, mosaic, overview_panels
from igrid.model import (
    LOG_INTRINSIC_COMPONENT_REPRESENTATION,
    LOG_INTRINSIC_RESIDUAL_FULL_COMPONENT_REPRESENTATION,
    Camera,
    Rays,
    SparseGrid,
)
from igrid.model.grid import TRILINEAR_CACHE
from igrid.model.utils import MODE_LOG_INTRINSIC_RESIDUAL
from igrid.train import priors as losses
from igrid.train.priors import LivVoxelSampler, build_observed_chroma_cache, build_surface_graph

# --- optimizers ---


def _optimizer_state_holder(optimizer, name: str):
    """The state dict of the optimizer of field name inside a DensitySplitOptimizer."""
    if name == "density_data":
        return optimizer._density_adamw_optimizer.state
    if name == "residual_data" and optimizer._residual_optimizer is not None:
        return optimizer._residual_optimizer.state
    return optimizer._field_optimizer.state


@torch.no_grad()
def capture_optimizer_moments(optimizer, grid) -> dict[str, object]:
    """Capture live pre-transition Adam state without copying field tensors."""
    states: dict[str, dict[str, torch.Tensor]] = {}
    for name, parameter in grid.named_parameters():
        state = optimizer.state.get(parameter, {})
        if "exp_avg" not in state or "exp_avg_sq" not in state:
            continue
        captured = {
            key: value.detach()
            for key, value in state.items()
            if key in ("step", "exp_avg", "exp_avg_sq") and torch.is_tensor(value)
        }
        states[name] = captured
    return {
        "source_links": grid.links.detach(),
        # world box of the source grid (the resample may crop it, igrid.model resample(bounds=...)).
        "source_box": ((grid.center - grid.radius).double(), (2 * grid.radius).double()),
        "states": states,
    }


@torch.no_grad()
def resample_sparse_state_rows(
    source_links: torch.Tensor,
    source_values: torch.Tensor,
    target_links: torch.Tensor,
    *,
    target_capacity: int,
    batch_size: int = 262144,
    split=None,
    dtypes=None,
    clamp=None,
    boxes=None,
):
    """Trilinearly move sparse row state with SparseGrid.resample geometry.

    boxes: ((source_lo, source_extent), (target_lo, target_extent)) world boxes when the resample changed the
    grid box (igrid.model resample(bounds=...)); None = the same box (the original mapping, unchanged).

    split: column counts; the result is then a tuple of separate [target_capacity, n] tensors filled
    batch by batch (same values as slicing the packed result, without the packed tensor and its sliced copies). dtypes and
    clamp (per split part): storage type of each output and whether it is clamped at 0 before the cast (same values as
    clamping/casting the float32 result afterwards)."""
    device = target_links.device
    active_coords = torch.nonzero(target_links >= 0, as_tuple=False)
    trailing_shape = tuple(source_values.shape[1:])
    flat_values = source_values.reshape(source_values.size(0), -1)
    widths = (flat_values.size(1),) if split is None else tuple(int(n) for n in split)
    dtypes = dtypes or (source_values.dtype,) * len(widths)
    clamp = clamp or (False,) * len(widths)
    outputs = [torch.zeros((target_capacity, n), dtype=t, device=device) for n, t in zip(widths, dtypes)]
    bounds = [sum(widths[:i]) for i in range(len(widths) + 1)]
    offsets = torch.tensor(list(product((0, 1), repeat=3)), dtype=torch.long, device=device)
    source_shape = torch.tensor(source_links.shape, dtype=torch.float32, device=device)
    target_shape = torch.tensor(target_links.shape, dtype=torch.float32, device=device)
    for start in range(0, active_coords.size(0), batch_size):
        coords = active_coords[start : start + batch_size]
        target_rows = target_links[coords[:, 0], coords[:, 1], coords[:, 2]].long()
        if boxes is None:
            points = (coords.float() + 0.5) * source_shape / target_shape - 0.5
        else:
            (source_lo, source_extent), (target_lo, target_extent) = (
                tuple(t.to(device=device, dtype=torch.float64) for t in box) for box in boxes
            )
            world = target_lo + (coords.double() + 0.5) * target_extent / target_shape.double()
            points = ((world - source_lo) / source_extent * source_shape.double() - 0.5).float()
        points.clamp_min_(0.0)
        points = torch.minimum(points, source_shape - 1.0)
        lower = points.long()
        lower = torch.minimum(lower, source_shape.long() - 2)
        fraction = points - lower.float()
        corners = lower[:, None, :] + offsets[None, :, :]
        source_rows = source_links[corners[..., 0], corners[..., 1], corners[..., 2]].long()
        valid = source_rows >= 0
        gathered = flat_values.index_select(0, source_rows.clamp_min(0).reshape(-1))
        gathered = gathered.view(coords.size(0), 8, -1)
        gathered = gathered * valid.unsqueeze(-1)
        axis_weights = torch.where(
            offsets[None, :, :].bool(),
            fraction[:, None, :],
            1.0 - fraction[:, None, :],
        )
        weights = axis_weights.prod(dim=-1)
        values = (gathered * weights.unsqueeze(-1)).sum(dim=1)
        for output, lo, hi, floor in zip(outputs, bounds[:-1], bounds[1:], clamp):
            part = values[:, lo:hi] if split is not None else values
            if floor:
                part = part.clamp_min(0.0)
            output.index_copy_(0, target_rows, part.to(output.dtype))
    if split is not None:
        return tuple(outputs)
    return outputs[0].reshape((target_capacity,) + trailing_shape)


@torch.no_grad()
def restore_optimizer_moments(
    optimizer,
    grid,
    snapshot: dict[str, object],
) -> list:
    """Restore migrated moments into a newly built post-resample optimizer; returns the migrated field names."""
    target_parameters = dict(grid.named_parameters())
    for name, source_state in snapshot["states"].items():
        parameter = target_parameters[name]
        # Drop the freshly built optimizer's placeholder state before migrating into its place.
        _optimizer_state_holder(optimizer, name).pop(parameter, None)
        packed = torch.cat((source_state["exp_avg"].float(), source_state["exp_avg_sq"].float()), dim=-1)
        row_step = source_state.get("step")
        has_row_step = row_step is not None and row_step.ndim == 1
        if has_row_step:
            packed = torch.cat((packed, row_step[:, None]), dim=-1)
        channels = source_state["exp_avg"].size(-1)
        moment_dtype = source_state["exp_avg"].dtype  # float32 or bfloat16 (ADAM_STATE_DTYPE)
        source_box = snapshot.get("source_box")
        target_box = ((grid.center - grid.radius).double(), (2 * grid.radius).double())
        boxes = (
            None
            if source_box is None or all(torch.equal(a, b) for a, b in zip(source_box, target_box))
            else (source_box, target_box)
        )
        migrated = resample_sparse_state_rows(
            snapshot["source_links"],
            packed,
            grid.links,
            target_capacity=int(grid.capacity),
            split=(channels, channels, 1) if has_row_step else (channels, channels),
            dtypes=(moment_dtype, moment_dtype, torch.float32)[: 3 if has_row_step else 2],
            clamp=(False, True, True)[: 3 if has_row_step else 2],
            boxes=boxes,
        )
        del packed
        restored = {"exp_avg": migrated[0], "exp_avg_sq": migrated[1]}
        if has_row_step:
            restored["step"] = migrated[2].view(-1)
        elif row_step is not None:
            uses_row_step = name == "density_data" and optimizer.active_density_optimizer == "density_adamw"
            if uses_row_step:
                restored["step"] = (
                    row_step.detach().to(device=parameter.device).reshape(()).expand(parameter.size(0)).clone()
                )
            else:
                restored["step"] = row_step.detach().clone()
        _optimizer_state_holder(optimizer, name)[parameter] = restored
    return list(snapshot["states"])


@torch.no_grad()
def project_density_floor_(density, floor=-12.0, touch_mask=None):
    """Clamp the raw density at floor: every row, or only the ray-touched rows (no host synchronisation)."""
    if touch_mask is None:
        density.clamp_min_(floor)
        return
    mask = touch_mask.view(-1, *([1] * (density.dim() - 1)))
    density.copy_(torch.where(mask, density.clamp_min(floor), density))


def build_grid_param_groups(
    grid,
    density_lr,
    field_lr,
    weight_decay,
    density_weight_decay=None,
    albedo_weight_decay=None,
    shading_weight_decay=None,
    residual_weight_decay=None,
):
    """Build named grid optimizer groups with per-field decay controls."""
    param_groups = []
    density_decay = weight_decay if density_weight_decay is None else density_weight_decay
    field_decays = {
        "albedo_data": (weight_decay if albedo_weight_decay is None else albedo_weight_decay),
        "shading_data": (weight_decay if shading_weight_decay is None else shading_weight_decay),
        "residual_data": (weight_decay if residual_weight_decay is None else residual_weight_decay),
    }
    for name, param in grid.named_parameters():
        if not param.requires_grad:
            continue
        is_density = name == "density_data"
        lr = density_lr if is_density else field_lr
        decay = density_decay if is_density else field_decays.get(name, weight_decay)
        param_groups.append(
            {
                "name": name,
                "params": [param],
                "lr": lr,
                "weight_decay": decay,
            }
        )
    return param_groups


class DensityAdamW(torch.optim.Optimizer):
    """Row-local AdamW state of the density from resolution 256 on (one bias-correction step per stored row, no
    weight decay): untouched rows keep their parameter, moments and step. The update runs in the fused row-local pass
    of DensitySplitOptimizer; step() only checks that no density gradient is left for it."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))
        self._density_touch_mask = None

    def set_density_touch_mask(self, mask):
        self._density_touch_mask = None if mask is None else mask.detach()

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    raise RuntimeError("density rows are updated by the fused row-local optimizer pass")


class ResidualAdamW(torch.optim.Optimizer):
    """Row-local AdamW state of the 24/27-channel residual (ray-touched rows, one bias-correction step per row); the
    update runs in the fused row-local pass of DensitySplitOptimizer."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self._touch_mask = None

    def set_touch_mask(self, mask):
        self._touch_mask = None if mask is None else mask.detach()

    def initialize_state(self):
        for group in self.param_groups:
            for parameter in group["params"]:
                state = self.state[parameter]
                if "step" not in state:
                    state["step"] = torch.zeros(parameter.size(0), device=parameter.device, dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)


def _clone_param_group(group):
    """Copy a parameter group so separate optimizers do not share group dicts."""
    cloned = dict(group)
    cloned["params"] = list(group["params"])
    return cloned


def _adamw(param_groups, args):
    return torch.optim.AdamW(
        param_groups,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
        lr=0.0,
    )


class DensitySplitOptimizer:
    """The optimizer of the grid fields. Resolution 128: dense AdamW on the density ('same'); from 256 on
    ('density_adamw') and for log R, log S and the residual: row-local AdamW on the ray-touched rows (log R and log S
    rows with a nonzero gradient count as touched), one bias-correction step per row, so untouched rows do not drift
    with their Adam momentum. The row-local updates of all fields run in one sync-free CUDA pass."""

    def __init__(self, density_group, field_groups, residual_group, args):
        self._field_optimizer = _adamw([_clone_param_group(group) for group in field_groups], args)
        self._density_same_optimizer = _adamw([_clone_param_group(density_group)], args)
        adamw_group = _clone_param_group(density_group)
        adamw_group["weight_decay"] = 0.0
        self._density_adamw_optimizer = DensityAdamW(
            [adamw_group],
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps,
            lr=0.0,
        )
        self._residual_optimizer = None
        if residual_group is not None:
            residual_decay = float(residual_group.get("weight_decay", 0.0))
            self._residual_optimizer = ResidualAdamW(
                [_clone_param_group(residual_group)],
                betas=(args.adam_beta1, args.adam_beta2),
                eps=args.adam_eps,
                lr=0.0,
                weight_decay=residual_decay,
            )
            self._residual_optimizer.initialize_state()
        self._active_density_optimizer = "same"
        self.param_groups = []
        self.set_density_optimizer("same")

    @property
    def state(self):
        merged = {}
        optimizers = [
            self._field_optimizer,
            self._density_same_optimizer,
            self._density_adamw_optimizer,
        ]
        if self._residual_optimizer is not None:
            optimizers.append(self._residual_optimizer)
        for optimizer in optimizers:
            merged.update(optimizer.state)
        return merged

    @property
    def active_density_optimizer(self):
        return self._active_density_optimizer

    def set_density_optimizer(self, name):
        """'same' (dense AdamW on the density) or 'density_adamw' (row-local)."""
        if name not in ("same", "density_adamw"):
            raise ValueError(f"Unsupported density optimizer '{name}'")
        if name == self._active_density_optimizer and self.param_groups:
            return False
        self._active_density_optimizer = name
        density_optimizer = {
            "same": self._density_same_optimizer,
            "density_adamw": self._density_adamw_optimizer,
        }[name]
        self.param_groups = density_optimizer.param_groups + self._field_optimizer.param_groups
        if self._residual_optimizer is not None:
            self.param_groups += self._residual_optimizer.param_groups
        return True

    def set_density_touch_mask(self, mask):
        self._density_adamw_optimizer.set_density_touch_mask(mask)

    def set_residual_touch_mask(self, mask):
        if self._residual_optimizer is not None:
            self._residual_optimizer.set_touch_mask(mask)

    def set_state_dtype(self, dtype):
        """Storage type of the row-local Adam moments (exp_avg, exp_avg_sq): torch.float32 (default) or
        torch.bfloat16 (ADAM_STATE_DTYPE=bf16; the fused CUDA pass computes in float32 either way). Existing moments are
        converted one tensor at a time; density moments of the dense 'same' optimizer (128 stage) stay float32."""
        self.state_dtype = dtype
        holders = [self._field_optimizer.state, self._density_adamw_optimizer.state]
        if self._residual_optimizer is not None:
            holders.append(self._residual_optimizer.state)
        for state in holders:
            for entry in state.values():
                for key in ('exp_avg', 'exp_avg_sq'):
                    if torch.is_tensor(entry.get(key)) and entry[key].dtype != dtype:
                        entry[key] = entry[key].to(dtype)

    def _fused_fields(self):
        """The (touch, residual, albedo, shading, density) operands of the fused row-local step; each field entry is
        (group, [parameter, gradient, exp_avg, exp_avg_sq, row_step]) or None when it has no gradient."""
        residual_optimizer = self._residual_optimizer
        residual_touch = residual_optimizer._touch_mask if residual_optimizer is not None else None
        density_touch = self._density_adamw_optimizer._density_touch_mask
        touch = residual_touch if residual_touch is not None else density_touch
        if (
            touch is None
            or not touch.is_cuda
            or (
                density_touch is not None
                and residual_touch is not None
                and density_touch.data_ptr() != residual_touch.data_ptr()
            )
        ):
            raise RuntimeError("the fused row-local optimizer needs one CUDA touch mask of the step")
        rows = touch.numel()
        fields = {}
        for group in self._field_optimizer.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if (
                    group.get('name') not in ('albedo_data', 'shading_data')
                    or group['name'] in fields
                    or p.size(0) != rows
                ):
                    raise RuntimeError(f"unexpected field {group.get('name')} for the fused row-local optimizer")
                state = self._field_optimizer.state[p]
                if 'exp_avg' not in state:
                    dtype = getattr(self, 'state_dtype', torch.float32)  # ADAM_STATE_DTYPE
                    state['exp_avg'] = torch.zeros_like(p, dtype=dtype)
                    state['exp_avg_sq'] = torch.zeros_like(p, dtype=dtype)
                step = state.get('step')
                if step is None or not torch.is_tensor(step) or step.ndim != 1 or step.size(0) != rows:
                    # first use, or a scalar step of dense AdamW: one counter per row
                    value = float(step) if step is not None else 0.0
                    state['step'] = torch.full((rows,), value, device=p.device, dtype=torch.float32)
                fields[group['name']] = (group, [p, p.grad, state['exp_avg'], state['exp_avg_sq'], state['step']])
        residual = None
        if residual_optimizer is not None:
            residual_optimizer.initialize_state()
            group = residual_optimizer.param_groups[0]
            p = group['params'][0]
            if p.grad is not None:
                if residual_touch is None or p.size(1) > 27 or p.size(0) != rows:
                    raise RuntimeError("the residual needs its touch mask in the fused row-local optimizer")
                state = residual_optimizer.state[p]
                residual = (group, [p, p.grad, state['exp_avg'], state['exp_avg_sq'], state['step']])
        density = None
        if self._active_density_optimizer == 'density_adamw':
            group = self._density_adamw_optimizer.param_groups[0]
            p = group['params'][0]
            if p.grad is not None:
                if density_touch is None or p.size(0) != rows:
                    raise RuntimeError("the density needs its touch mask in the fused row-local optimizer")
                state = self._density_adamw_optimizer.state[p]
                if 'step' not in state:
                    dtype = getattr(self, 'state_dtype', torch.float32)
                    state['step'] = torch.zeros(rows, device=p.device)
                    state['exp_avg'] = torch.zeros_like(p, dtype=dtype)
                    state['exp_avg_sq'] = torch.zeros_like(p, dtype=dtype)
                density = (group, [p, p.grad, state['exp_avg'], state['exp_avg_sq'], state['step']])
        for entry in (residual, density, *fields.values()):
            if entry is not None and not all(t.is_contiguous() for t in entry[1]):
                raise RuntimeError("the fused row-local optimizer needs contiguous tensors")
        return touch, residual, fields.get('albedo_data'), fields.get('shading_data'), density

    def _fused_row_step(self, operands, density_floor):
        """One sync-free CUDA pass for every row-local field (fused_row_adamw_step): learning rates and decay reach
        the GPU through a pinned ring (_DeviceScalars), the active rows through a device list; the density floor
        projection of the touched rows is applied in the same pass."""
        from igrid.model import cuda_ops

        touch, residual, albedo, shading, density = operands
        groups = [entry[0] if entry is not None else None for entry in (density, albedo, shading, residual)]
        values = [groups[0]['lr'] if groups[0] else 0.0]
        for group in groups[1:]:
            values += [group['lr'], group.get('weight_decay', 0.0)] if group else [0.0, 0.0]
        scalars = getattr(self, '_device_scalars', None)
        if scalars is None:
            scalars = self._device_scalars = _DeviceScalars(7, touch.device)
        rows = touch.numel()
        if getattr(self, '_row_list', None) is None or self._row_list.numel() != rows:
            self._row_list = torch.empty(rows, dtype=torch.int32, device=touch.device)
            self._row_count = torch.zeros(1, dtype=torch.int32, device=touch.device)

        def adam(group, fallback):
            group = group or fallback
            return (*group['betas'], group['eps'])

        field_group = albedo[0] if albedo is not None else shading[0] if shading is not None else None
        any_group = next(g for g in (*groups, self._density_adamw_optimizer.param_groups[0]) if g is not None)
        cuda_ops.fused_row_adamw_step(
            touch,
            residual[1] if residual else [],
            albedo[1] if albedo else [],
            shading[1] if shading else [],
            density[1] if density else [],
            scalars.put(values),
            self._row_list,
            self._row_count,
            adam(field_group, any_group),
            adam(groups[0], any_group),
            adam(groups[3], any_group),
            density_floor if density_floor is not None else -3.0e38,
        )

    def zero_grad(self, *args, **kwargs):
        self._field_optimizer.zero_grad(*args, **kwargs)
        self._density_same_optimizer.zero_grad(*args, **kwargs)
        self._density_adamw_optimizer.zero_grad(*args, **kwargs)
        if self._residual_optimizer is not None:
            self._residual_optimizer.zero_grad(*args, **kwargs)

    def step(self, density_floor=None):
        """Returns True when the density floor projection (density_floor) was applied to the touched rows here."""
        operands = self._fused_fields()
        self._fused_row_step(operands, density_floor)
        if operands[4] is None:  # density outside the fused pass (dense AdamW before 256, or frozen)
            if self._active_density_optimizer == "density_adamw":
                self._density_adamw_optimizer.step()
            else:
                self._density_same_optimizer.step()
        return operands[4] is not None and density_floor is not None


class _DeviceScalars:
    """Small float vectors staged to the GPU without a host synchronisation: a pinned ring whose slots are
    reused only after their previous asynchronous copy has completed; the device vector keeps one address."""

    def __init__(self, size, device, slots=64):
        self.host = torch.zeros((slots, size), dtype=torch.float32, pin_memory=True)
        self.view = self.host.numpy()
        self.events = [torch.cuda.Event() for _ in range(slots)]
        self.recorded = [False] * slots
        self.device = torch.zeros(size, dtype=torch.float32, device=device)
        self.slot = 0

    def put(self, values):
        slot = self.slot = (self.slot + 1) % len(self.events)
        if self.recorded[slot]:
            self.events[slot].synchronize()
        self.view[slot, : len(values)] = values
        self.device.copy_(self.host[slot], non_blocking=True)
        self.events[slot].record()
        self.recorded[slot] = True
        return self.device


def make_optimizer(grid, args, base_lr):
    """The training optimizer of all grid fields (density, R, S, residual) from the training arguments."""
    groups = build_grid_param_groups(
        grid,
        args.init_sigma_lr,
        base_lr,
        args.weight_decay,
        density_weight_decay=args.density_weight_decay,
        albedo_weight_decay=args.albedo_weight_decay,
        shading_weight_decay=args.shading_weight_decay,
        residual_weight_decay=args.residual_weight_decay,
    )
    density = [group for group in groups if group["name"] == "density_data"]
    residual = [group for group in groups if group["name"] == "residual_data"]
    fields = [group for group in groups if group["name"] not in {"density_data", "residual_data"}]
    return DensitySplitOptimizer(density[0], fields, residual[0] if residual else None, args)


# --- diagnostics ---


def measured(method):
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return method(self, *args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            self.seconds += elapsed
            self.timings[method.__name__] = self.timings.get(method.__name__, 0.0) + elapsed

    return call


def clean(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_rows(rows, path, caption=None):
    images = [mosaic(items, len(items)) for items in rows]
    result = Image.new('RGB', (max(im.width for im in images), sum(im.height for im in images)), 'white')
    y = 0
    if caption:
        titled = Image.new('RGB', (result.width, result.height + 30), 'white')
        ImageDraw.Draw(titled).text((6, 6), caption, fill='black')
        result = titled
        y = 30
    for image in images:
        result.paste(image, (0, y))
        y += image.height
    result.save(path)


@contextlib.contextmanager
def inference(grid):
    """Temporary renderer settings only; restore on exceptions as well."""
    names = ('step_size', 'stop_thresh', 'near_clip', 'background_brightness')
    old = {name: getattr(grid.opt, name) for name in names}
    stop = grid.stop_thresh
    try:
        grid.opt.step_size = 0.5
        grid.opt.stop_thresh = grid.stop_thresh = 1e-7
        grid.opt.near_clip = 0.0
        grid.opt.background_brightness = 1.0
        with torch.no_grad():
            yield
    finally:
        for name, value in old.items():
            setattr(grid.opt, name, value)
        grid.stop_thresh = stop


class Diagnostics:
    """Prefix overview (1_prefix_overview.png), the prefix_stage record and the time spent on them (subtracted
    from the training time)."""

    def __init__(self, out, source, cfg, log, reflectance_scale=1.0):
        self.out, self.source, self.cfg, self.log = Path(out), Path(source), cfg, log
        self.seconds = 0.0
        self.timings = {}
        self.breakdown = {}
        self.artifacts = []
        self.views = []
        self.reflectance_scale = reflectance_scale

    def path(self, name):
        if name not in self.artifacts:
            self.artifacts.append(name)
        return self.out / name

    @contextlib.contextmanager
    def phase(self, name):
        tick = time.perf_counter()
        try:
            yield
        finally:
            self.breakdown[name] = self.breakdown.get(name, 0.0) + time.perf_counter() - tick

    def write(self, section, value):
        """A section of the run record <out>/metrics.json."""
        from igrid.config import update_record

        with self.phase('save_seconds'):
            update_record(self.out, **{section: clean(value)})

    def save_images(self, rows, name, caption=None):
        with self.phase('image_encode_save_seconds'):
            save_rows(rows, self.path(name), caption)

    def render(self, grid, cam):
        with self.phase('render_download_seconds'):
            values = [v.cpu().numpy() for v in components(grid, cam)]
            if self.reflectance_scale != 1.0:
                values[1] *= self.reflectance_scale
                values[2] /= self.reflectance_scale
            return values

    def load_views(self):
        from igrid.data import albedo_reference as inputs
        from igrid.data import test_dataset
        from igrid.render import albedo_paths

        # A separate evaluation object (decoded once per process, shared with the overviews and the protocol scoring);
        # neither masks nor images enter training.
        self.data = test_dataset(self.source, self.cfg['SCALE'])
        self.views = np.linspace(0, len(self.data.c2w), min(5, len(self.data.c2w)), endpoint=False, dtype=int).tolist()
        self.gt_paths, _ = albedo_paths(self.source, self.source)
        self.gt = (
            {i: inputs(self.gt_paths[i], self.data.get_image_size(i))[0] for i in self.views} if self.gt_paths else {}
        )

    @measured
    def precluster(self, grid, step):
        """Overview of the prefix model (1_prefix_overview.png) and the prefix_stage record."""
        self.load_views()
        rows = []
        with inference(grid):
            for i in self.views:
                values = self.render(grid, camera(self.data, i))
                rows.append(
                    overview_panels(
                        values, self.data.composited_gt[i].numpy(), i, self.gt.get(i), grid.opt.background_brightness
                    )
                )
            self.save_images(rows, RUN_IMAGES['precluster'])
        self.write(
            'prefix_stage',
            dict(
                step=step,
                configuration=self.cfg,
                data_path=str(self.source),
                views=self.views,
            ),
        )


# --- training loop ---


class StepGraph:
    """CUDA-graph capture and replay of the forward/backward part of a training step; recaptured whenever the step
    key or the grid state (field tensors, links, renderer options) changes."""

    def __init__(self, grid_getter, batch_size, weights=2):
        self.grid_getter = grid_getter
        self.batch_size = batch_size
        self.key = self.graph = self.result = None
        self.captures = self.replays = 0
        self.scalars = _DeviceScalars(weights, 'cuda')
        self.origins = self.dirs = self.gt = None

    def weights(self, values):
        """Per-step loss weights as device scalars (read by the captured graph)."""
        device = self.scalars.put(values)
        return [device[i] for i in range(len(values))]

    def inputs(self, origins, dirs, gt):
        """Ray batch for this step: the static buffers (filled here); a partial batch is returned as is."""
        if origins.size(0) != self.batch_size:
            return origins, dirs, gt
        if self.origins is None or self.origins.device != origins.device:
            self.origins, self.dirs, self.gt = (torch.empty_like(t) for t in (origins, dirs, gt))
        self.origins.copy_(origins)
        self.dirs.copy_(dirs)
        self.gt.copy_(gt)
        return self.origins, self.dirs, self.gt

    def state_key(self):
        grid = self.grid_getter()
        fields = tuple(
            (t.data_ptr(), tuple(t.shape), t.requires_grad)
            for t in (grid.density_data, grid.albedo_data, grid.shading_data, grid.residual_data)
        )
        opt = grid.opt
        return fields + (
            (grid.links.data_ptr(), tuple(grid.links.shape)),
            grid.component_mode_id,
            grid.residual_scale,
            grid.shading_scale,
            grid.albedo_interp_mode_id,
            float(opt.step_size),
            float(opt.stop_thresh),
            float(opt.near_clip),
            float(opt.background_brightness or 0.0),
        )

    def run(self, key, fn, eager):
        """fn performs the captured part and returns its outputs. eager=True (partial batch, unsupported branch)
        runs it without a graph; the current graph is kept for later steps."""
        if eager:
            return fn()
        grid = self.grid_getter()
        key = (key, self.state_key())
        if key != self.key:
            self.graph = self.result = self.key = self.indexer = self.grads = None
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = fn()
            self.graph, self.result, self.key = graph, result, key
            self.indexer = grid.sparse_grad_indexer
            self.grads = [(p, p.grad) for p in grid.parameters()]
            self.captures += 1
        else:
            # Re-install the Python-side state the captured code set (it is not re-executed by a replay).
            grid.sparse_grad_indexer = self.indexer
            for p, grad in self.grads:
                p.grad = grad
        self.graph.replay()
        self.replays += 1
        return self.result

    def release(self):
        """Drop the captured graph and its references (gradients, touch mask) before fields are replaced, so their
        memory is freed before the replacement is allocated."""
        self.graph = self.result = self.key = self.indexer = self.grads = None

    def record(self):
        return dict(enabled=True, captures=self.captures, replays=self.replays)


class Clustering:
    """The clustering object of a prefix run (stop_before_cluster): configuration and timing only."""

    def __init__(self, cfg, schedule, inputs, log, diagnostics=None):
        set_event_log(log)
        self.cfg, self.schedule, self.inputs, self.log = cfg, schedule, inputs, log
        self.diagnostics = diagnostics
        self.events = []
        self.seconds = 0.0


def add_dc(values):
    values = values.reshape(-1, 3, 8)
    return torch.cat((values.new_zeros((len(values), 3, 1)), values), dim=-1).reshape(-1, 27)


@torch.no_grad()
def start_suffix(grid, optimizer, frozen):
    optimizer.zero_grad(set_to_none=True)
    old = grid.residual_data
    residual_optimizer = optimizer._residual_optimizer
    state = residual_optimizer.state.pop(old, {})
    grid.component_representation = LOG_INTRINSIC_RESIDUAL_FULL_COMPONENT_REPRESENTATION
    grid.residual_data = torch.nn.Parameter(add_dc(old.detach()))
    # The replaced no-DC parameter stays referenced from outside Python (3 GB on the largest LLFF
    # grid); its values were copied above, so its storage is released explicitly. The moments are converted one at a
    # time, each old one released before the next is allocated.
    old.grad = None
    old.data = old.data.new_empty(0)
    for group in residual_optimizer.param_groups:
        group['params'] = [grid.residual_data]
    converted = {}
    for key in list(state):
        value = state.pop(key)
        converted[key] = add_dc(value) if key in ('exp_avg', 'exp_avg_sq') else value
        del value
    residual_optimizer.state[grid.residual_data] = converted
    for parameter in (grid.albedo_data, grid.shading_data, grid.density_data):
        parameter.requires_grad_(not frozen)
    # Existing per-row Adam clocks and high-order moments are retained.
    # DC moments start at zero.


def setup_render_opts(opt, args):
    """Renderer options of a training run."""
    opt.step_size = args.step_size
    opt.sigma_thresh = args.sigma_thresh
    opt.stop_thresh = args.stop_thresh
    opt.background_brightness = args.background_brightness
    opt.near_clip = args.near_clip


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class StepState:
    """The values of one training step read by Trainer.forward_backward / post_backward (a CUDA-graph capture reads
    them at capture time; replays reuse the captured kernels and the static ray buffers)."""

    def __init__(self, **values):
        self.__dict__.update(values)


class Trainer:
    """One decomposition run: prefix (128 -> 256 -> 512 with the local priors and the residual without its DC term),
    fit (labels and alignment by the clustering object) and, with joint_suffix, the residual stage with frozen R, S
    and density. run() is the step loop; decompose() is the entry used by the pipelines."""

    def __init__(
        self,
        args,
        schedule,
        inputs,
        clustering,
        log,
        buffer_prior,
        stop_before_cluster=False,
        joint_suffix=False,
        cluster_checkpoint=None,
    ):
        """cluster_checkpoint: None (new grid, prefix from step 0) or the prefix grid handed over in memory (fit from
        schedule.first). stop_before_cluster: end at the fit start."""
        self.args, self.schedule, self.inputs, self.clustering, self.log = args, schedule, inputs, clustering, log
        self.buffer_prior = buffer_prior
        self.joint_suffix = joint_suffix
        self.started = time.perf_counter()
        seed_all(args.seed)
        load_tick = time.perf_counter()
        self.data = data = inputs.dataset(args)
        self.loading_seconds = time.perf_counter() - load_tick  # training-view/ray loading (not training)
        self.epoch_size = len(data.rays.origins)
        self.grid = grid = self._new_grid() if cluster_checkpoint is None else self._handoff_grid(cluster_checkpoint)
        self._configure_grid(new=cluster_checkpoint is None)
        self.cameras = [] if cluster_checkpoint is not None else self._training_cameras()
        self.graph_state = {}
        # The observed-colour cache, surface graph and LIV sampler of the prefix feed only the local priors and the
        # dark-neutral prior; with every prior weight 0 they are not computed in the prefix.
        self.prefix_priors = any(
            float(w) > 0 for w in (args.liv_lambda_reflectance, args.liv_lambda_shading, args.liv_lambda_chroma)
        )
        self.step = schedule.first if cluster_checkpoint is not None else 0
        self.start_step = start_step = self.step
        self.cache_seconds = self.upsample_seconds = 0.0
        self._loop_settings(clustering.cfg)
        if cluster_checkpoint is None:
            self.rebuild('initial')
        self.optimizer = make_optimizer(grid, args, schedule.field_lr(start_step))
        # Storage type of the row-local Adam moments (fp32 default, bf16 halves them).
        self.state_dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16}[
            self.loop_cfg.get('ADAM_STATE_DTYPE', 'fp32')
        ]
        if self.state_dtype != torch.float32:
            self.optimizer.set_state_dtype(self.state_dtype)
        self.learning_rates(self.optimizer, start_step)
        self.beta_keys = torch.empty(args.batch_size, device='cuda')
        self.background_keys = torch.empty(args.batch_size, 3, device='cuda') if self.random_background else None
        self.psnr_sum = torch.zeros((), device='cuda')
        self.psnr_count = 0
        self.residual_energy_sum = torch.zeros((), device="cuda")
        self._stage_plan(stop_before_cluster, cluster_checkpoint is not None)

        if start_step % schedule.epoch:
            # A start off an epoch boundary must still draw a shuffled on-device ray epoch; starts on a boundary
            # shuffle at their first step.
            data.shuffle_rays()

        self.step_graph = StepGraph(self.current_grid, args.batch_size)
        if start_step >= schedule.first:
            grid.offload_observed_cache()  # rebuilt (on the GPU) at the first clustering event

    def _new_grid(self):
        """The initial grid: dense (objects: inside the bounding sphere) at the first resolution, constant density."""
        args, data = self.args, self.data
        grid = SparseGrid(
            reso=shape3(self.schedule.initial),
            center=data.scene_center,
            radius=data.scene_radius,
            use_sphere_bound=data.use_sphere_bound,
            basis_dim=args.sh_dim,
            use_z_order=True,
            device='cuda',
            stop_thresh=args.stop_thresh,
            interp_type=args.interp_type,
            albedo_interp_type=args.albedo_interp_type,
            region_interp_type=args.region_interp_type,
            component_representation=LOG_INTRINSIC_COMPONENT_REPRESENTATION,
            residual_scale=1.0,
            shading_scale=1.0,
            working_rgb_space=args.rgb_color_space,
        )
        grid._init_grids(args.init_sigma)
        grid.reset_component_parameters(initial_albedo=args.initial_albedo, initial_shading=args.initial_shading)
        return grid

    def _handoff_grid(self, grid):
        """The prefix grid handed over in memory (no checkpoint write/read): its gradients and touch mask are
        cleared; it must be the final-resolution grid with the no-DC residual."""
        for parameter in grid.parameters():
            parameter.grad = None
        grid.clear_density_touch()
        if (
            grid.component_mode_id != MODE_LOG_INTRINSIC_RESIDUAL
            or grid.residual_data.shape != (grid.capacity, 24)
            or grid.native_residual_basis != 'dcsh'
            or tuple(grid.links.shape) != tuple(shape3(self.schedule.resolutions[-1]))
        ):
            raise ValueError('The fit needs the final-resolution prefix grid with the no-DC DCSH residual')
        return grid

    def _configure_grid(self, new):
        """Interpolation, colour space, renderer options and an empty observed-colour cache; a new grid gets the
        zero residual without its DC term."""
        args, grid = self.args, self.grid
        grid.configure_interpolation(
            albedo_interp_type=args.albedo_interp_type, region_interp_type=args.region_interp_type
        )
        grid.configure_working_rgb_space(args.rgb_color_space)
        grid.requires_grad_(True)
        grid.enforce_component_trainability_()
        grid.training_mode = 'intrinsic'
        setup_render_opts(grid.opt, args)
        grid.reset_observed_chroma(buffer_mode='rgb', color_space=args.rgb_color_space, scatter_mode=TRILINEAR_CACHE)
        if new:
            grid.promote_log_intrinsic_residual_(include_dc=False)
            grid.residual_scale = 1.0

    def _training_cameras(self):
        """Cameras of the training views (weight thresholding at the upsamplings)."""
        data = self.data
        return [
            Camera(
                p.to('cuda'),
                *(data.intrins.get(k, i) for k in ('fx', 'fy', 'cx', 'cy')),
                width=data.get_image_size(i)[1],
                height=data.get_image_size(i)[0],
                ndc_coeffs=data.ndc_coeffs,
            )
            for i, p in enumerate(data.c2w)
        ]

    def _loop_settings(self, loop_cfg):
        """Settings of the step loop read from the configuration (TV, training background)."""
        self.loop_cfg = loop_cfg
        # Plenoxels sparse density TV (CUDA) while density trains; 0 = off.
        self.density_tv = float(loop_cfg.get('TV_DENSITY', 0))
        # Plenoxels-style sparse TV on log R, log S and the residual coefficients: [(lambda, field name)], looked up
        # each step (the parameters are replaced at every upsampling).
        self.field_tv = [
            (float(loop_cfg.get(k, 0)), n)
            for k, n in (
                ('TV_REFLECTANCE', 'albedo_data'),
                ('TV_SHADING', 'shading_data'),
                ('TV_RESIDUAL', 'residual_data'),
            )
            if float(loop_cfg.get(k, 0)) > 0
        ]
        # BACKGROUND_TRAIN=random: a uniform random RGB background per training ray of the prefix and fit in the RGB
        # loss (empty space cannot match a colour by chance); evaluation, caches and the residual stage keep the fixed
        # background_brightness. 'gt_random' (ALPHA_MASK, igrid.train.pipeline.alpha_mask) composites the target
        # with the same random colour through the training-ray alpha (Instant-NGP):
        # target = C_cached + (b - fixed)(1 - alpha). 'fixed' leaves the loss unchanged.
        self.background_mode = loop_cfg.get('BACKGROUND_TRAIN', 'fixed')
        self.random_background = self.background_mode != 'fixed'

    def _stage_plan(self, stop_before_cluster, handoff):
        """Stage boundaries and names of the timing record and the last step."""
        schedule = self.schedule
        self.epoch_tick = self.training_clock()
        self.stage_tick = self.started
        self.stage_start = self.start_step
        self.stages = []
        self.stage_boundaries = [schedule.start256, schedule.start512, schedule.first, schedule.end]
        self.stage_names = ['resolution128', 'resolution256', 'resolution512_prefix', 'clustering_fit']
        self.end = schedule.first if stop_before_cluster else schedule.end
        if self.joint_suffix:
            self.end += int(self.clustering.cfg["RESIDUAL_STEPS"])
            self.stage_names.append("residual_suffix")
        if handoff:
            self.stage_boundaries, self.stage_names = [], ['clustering_restart']
            if self.joint_suffix:
                self.stage_boundaries, self.stage_names = [schedule.end], ['clustering_restart', 'residual_suffix']

    def current_grid(self):
        return self.grid

    def rebuild(self, reason):
        """Observed-colour cache, surface graph and LIV voxel sampler (and the black-protection prior in the prefix)."""
        args, grid, data, step = self.args, self.grid, self.data, self.step
        if reason != 'label' and step < self.schedule.first and not self.prefix_priors:
            # no prefix prior: no reader of the cache. Fill the grid's cached device constants (world2grid
            # offset/scaling, direction scaling) as the first render of the rebuild would, so the next step is not the
            # first host-to-device copy inside a CUDA-graph capture.
            probe = torch.zeros(1, 3, device=grid.links.device)
            grid.world2grid(probe)
            grid._const(grid._scaling * grid._grid_size(), probe.device)
            self.log('observed_cache', dict(step=step, reason=reason, skipped='no prefix prior'))
            return
        tick = time.perf_counter()
        grid._sync_auxiliary_tensors_device()  # caches offloaded after the previous rebuild come back first
        confidence = self.inputs.confidence(grid, data.rays)
        stats = build_observed_chroma_cache(
            grid,
            data.rays,
            data.rays.foreground_gt.detach(),
            confidence,
            batch_size=args.observed_chroma_batch_size,
            min_sample_weight=args.observed_chroma_min_sample_weight,
            color_space=args.rgb_color_space,
            valid_basis_mass_min=args.observed_valid_basis_mass_min,
            intensity_reliability_strength=args.observed_intensity_reliability_strength,
            q_scale_sigma_thresh=args.observed_q_scale_sigma_thresh,
        )
        graph = build_surface_graph(
            grid, sigma_thresh=args.surface_sigma_thresh, q_min=args.surface_q_min, q_scale_eps=args.surface_q_scale_eps
        )
        self.graph_state.update(
            graph=graph,
            liv_sampler=LivVoxelSampler(graph, fraction=args.liv_voxel_sample_fraction, training_seed=args.seed),
        )
        if step < self.schedule.first:
            self.buffer_prior.rebuild(grid, graph, step)
        else:
            grid.offload_observed_cache()  # unused by fit/suffix steps until the next rebuild
        seconds = time.perf_counter() - tick
        self.cache_seconds += seconds
        self.log(
            'observed_cache',
            dict(
                step=step,
                reason=reason,
                seconds=seconds,
                used_rays=stats['used_rays'],
                eligible=int(graph['eligible_rows'].numel()),
            ),
        )

    def learning_rates(self, optimizer, step):
        args, schedule = self.args, self.schedule
        optimizer.set_density_optimizer('density_adamw' if step >= schedule.start256 else 'same')
        field = schedule.field_lr(step)
        apply_decomposition_learning_rates(
            optimizer,
            DecompositionLearningRates(
                schedule.density_lr(step, args.init_sigma_lr, args.lr_density_final, args.lr_density_delay_mult),
                field,
                field,
                field,
                1e-4 + 9e-4 * min(step / max(schedule.epoch - 1, 1), 1.0),
            ),
        )
        apply_density_weight_decay(optimizer, 0.0 if step >= schedule.start256 else args.density_weight_decay)

    def training_clock(self):
        diagnostics = self.clustering.diagnostics
        return time.perf_counter() - (diagnostics.seconds if diagnostics else 0.0)

    def upsample(self, step):
        """Resample the grid to the next resolution, rebuild the caches and a new optimizer with the old moments."""

        args, grid, schedule, loop_cfg = self.args, self.grid, self.schedule, self.loop_cfg
        tick = time.perf_counter()
        snapshot = capture_optimizer_moments(self.optimizer, grid)
        target, source = schedule.resolution(step), grid._resolution()
        if loop_cfg.get('RESAMPLE_MODE', 'weight') == 'sigma':
            # (forward-facing, NDC): Plenoxels density-threshold pruning; camera weight thresholding needs a camera
            # path without NDC. RESAMPLE_DENSITY_THRESH: one value for every upsampling, or one per upsampling.
            thresholds = [float(v) for v in str(loop_cfg['RESAMPLE_DENSITY_THRESH']).split(',')]
            sigma_thresh = thresholds[schedule.transitions.index(step) if len(thresholds) > 1 else 0]
            grid.resample(
                reso=shape3(target),
                sigma_thresh=sigma_thresh,
                weight_thresh=0.0,
                dilate=2,
                cameras=None,
                max_elements=args.max_grid_elements,
            )
            self.log("resample_threshold", dict(step=step, sigma_thresh=sigma_thresh, voxels=int(grid.capacity)))
        else:
            grid.resample(
                reso=[target] * 3,
                sigma_thresh={128: 0.15, 256: 0.25}[schedule.phase(step - 1)],
                weight_thresh=args.weight_thresh / target,
                dilate=2,
                cameras=self.cameras,
                max_elements=args.max_grid_elements,
            )
        self.rebuild('post-resample')
        self.optimizer.zero_grad(set_to_none=True)
        del self.optimizer
        optimizer = self.optimizer = make_optimizer(grid, args, 0.001)
        if self.state_dtype != torch.float32:
            optimizer.set_state_dtype(self.state_dtype)
        self.learning_rates(optimizer, step)
        restored = restore_optimizer_moments(optimizer, grid, snapshot)
        if self.state_dtype != torch.float32:
            optimizer.set_state_dtype(self.state_dtype)  # density moments migrated from the dense 128-stage optimizer
        del snapshot
        seconds = time.perf_counter() - tick
        self.upsample_seconds += seconds
        self.log(
            'upsample',
            dict(
                step=step,
                source=source,
                target=target,
                seconds=seconds,
                voxels=int(grid.capacity),
                moment_fields=restored,
            ),
        )

    def forward_backward(self, s):
        """The captured part of a step: render, losses and backward. Returns the rendered reflectance."""
        args, grid, n = self.args, self.grid, s.n
        self.optimizer.zero_grad()
        grid.begin_density_touch()
        outputs = grid.volume_render_training(
            s.rays, return_flag=1, distortion_rays=min(1024, n) if s.distortion_weight else 0
        )
        rgb, reflectance, shading, _, opacity = outputs[:5]
        if s.background_on:
            # rgb was composited over the fixed brightness; swap it for a random colour per ray. opacity is
            # 1 - remaining transmittance and carries its own density gradient through the CUDA backward.
            torch.rand(n, 3, device='cuda', out=self.background_keys[:n])
            fixed = float(grid.opt.background_brightness or 0.0)
            keys = self.background_keys[:n]
            rgb = rgb + (keys - fixed) * (1 - opacity.reshape(-1, 1))
        if self.background_mode == 'gt_random':
            # the cached target is composited over the training background `fixed` (white for synthetic data):
            # alpha C_fg + (1 - alpha) b = C_cached + (b - fixed)(1 - alpha)
            target_rgb = s.gt[:, :3] + (keys - fixed) * (1 - s.gt[:, 3:]) if s.background_on else s.gt[:, :3]
        else:
            target_rgb = s.gt
        mse = F.mse_loss(target_rgb, rgb)
        beta_loss = rgb.new_zeros(())
        if s.beta_on:
            torch.rand(n, device='cuda', out=self.beta_keys[:n])
            ids = torch.topk(self.beta_keys[:n], min(args.beta_ray_batch_size, n), largest=False, sorted=False).indices
            beta_loss = losses.beta_opacity_loss(opacity[ids], eps=args.beta_eps)
        loss = args.w_mse * mse + args.w_beta * beta_loss
        if s.distortion_weight:
            loss = loss + s.weights[1] * outputs[5].mean()
        # outputs[3] uses detached opacity; CUDA detaches component-density gradients. RGB MSE still carries the
        # full joint density gradient.
        residual_energy = outputs[3].square().mean()
        loss = loss + s.weights[0] * residual_energy
        self.residual_energy_sum.add_(residual_energy.detach())
        self.psnr_sum.add_(-10 * torch.log10(mse.detach().clamp_min(1e-12)))
        loss.backward()
        return reflectance

    def post_backward(self, s):
        """Eager gradient terms added after the (graph) backward: LIV and black-protection priors in the prefix, sparse
        TV and the direct Cauchy gradient."""
        args, grid, step = self.args, self.grid, s.step
        if step < self.schedule.first and self.prefix_priors:
            sampled = self.graph_state['liv_sampler'].sample(step)
            losses.cuda_liv_priors_forward_backward(
                grid,
                sampled,
                lambda_reflectance=args.liv_lambda_reflectance,
                lambda_shading=args.liv_lambda_shading,
                lambda_chroma=0.0,
                loss_scale=1.0,
                chroma_alpha=args.liv_chroma_alpha,
                reflectance_p=args.liv_reflectance_p,
                reflectance_eps=args.liv_reflectance_eps,
                denom_eps=args.liv_prior_denom_eps,
            )
            self.buffer_prior.backward(grid, sampled, args.liv_lambda_chroma, args.liv_prior_denom_eps)
        if (self.density_tv or self.field_tv) and not s.frozen:
            from igrid.train.priors import sparse_tv_cuda

            frac, touch_rows = float(self.loop_cfg.get('TV_SPARSITY', 0.01)), grid._get_sparse_grad_indexer()
            start = sparse_tv_cuda(
                grid.links, grid.density_data.detach(), grid.density_data.grad, self.density_tv, frac, touch=touch_rows
            )
            # Plenoxels TV on log R (3 channels), log S and the residual (24/27 channels) on the same block of cells
            # (no density term); prefix and fit only (frozen residual stage excluded).
            for lam, name in self.field_tv:
                field = getattr(grid, name)
                if field.requires_grad and field.grad is not None:
                    sparse_tv_cuda(
                        grid.links,
                        grid.density_data.detach(),
                        grid.density_data.grad,
                        0.0,
                        frac,
                        field.detach(),
                        field.grad,
                        lam,
                        touch_rows,
                        start,
                    )
        if s.direct_cauchy:
            losses.cuda_cauchy_forward_backward(grid, loss_scale=s.sparsity)

    def _close_stage(self, end):
        self.stages.append(
            dict(
                name=self.stage_names[len(self.stages)],
                start=self.stage_start,
                end=end,
                seconds=self.training_clock() - self.stage_tick,
            )
        )
        self.stage_tick, self.stage_start = self.training_clock(), end

    def _begin_step(self, step, suffix):
        """Events at the start of a step: stage bookkeeping, the residual stage start (alignment, DC term),
        upsampling, epoch shuffle, cache rebuilds, fit events and the learning rates."""
        schedule, clustering = self.schedule, self.clustering
        if step in self.stage_boundaries:
            self._close_stage(step)
        if suffix and step == schedule.end:
            clustering.before_suffix(self.grid, self.data, self.args)  # labels and R alignment, before DC is added
            self.step_graph.release()  # free the fit graph's gradient buffers before the residual grows
            start_suffix(self.grid, self.optimizer, True)
            self.log(
                "residual_transition",
                dict(step=step, arm=self.joint_suffix, degree0="zero", high_order="preserved", frozen=True),
            )
        if step in schedule.transitions:
            self.upsample(step)
        if step % schedule.epoch == 0:
            self.data.shuffle_rays()
            self.epoch_tick = self.training_clock()
        if step in schedule.cache_points:  # equal spacing inside the prefix stages (Schedule.cache_points)
            self.rebuild('periodic')
        if step in schedule.clusters:
            clustering.update(self.grid, self.optimizer, step, self.rebuild, self.graph_state)
        self.learning_rates(self.optimizer, step)
        if suffix:
            ramp = min((step - schedule.end) / max(schedule.epoch - 1, 1), 1.0)
            for group in self.optimizer.param_groups:
                if group.get("name") == "residual_data":
                    group["lr"] = (
                        float(clustering.cfg["RESIDUAL_LR_INITIAL"]) * (1 - ramp)
                        + float(clustering.cfg["RESIDUAL_LR_FINAL"]) * ramp
                    )

    def _step_state(self, step, suffix):
        """The StepState of one step: ray batch (static buffers under the CUDA graph) and per-step loss weights."""
        args, schedule, data = self.args, self.schedule, self.data
        frozen = suffix
        lo = (step % schedule.epoch) * args.batch_size
        hi = min(lo + args.batch_size, self.epoch_size)
        distortion_weight = 0.0 if suffix else schedule.distortion_weight(step)
        sparsity = args.w_sparsity_late if step >= schedule.start256 else args.w_sparsity
        # Exact ReLU-Cauchy gradient written by one kernel after the backward, every 5th step.
        direct_cauchy = not frozen and sparsity > 0 and step % 5 == 0
        beta_on = not frozen and step >= schedule.beta and args.w_beta > 0
        residual_weight = schedule.residual_l2_weight(step)
        # the forward/backward is replayed from a CUDA graph (StepGraph); per-step loss weights are device scalars
        # there and the ray batch sits in static buffers.
        weights = self.step_graph.weights([residual_weight, distortion_weight])
        target = data.rays.composited_gt[lo:hi]
        if self.background_mode == 'gt_random':
            # the training-ray alpha travels with the target in the static batch buffer (4th column)
            target = torch.cat((target, data.rays_alpha[lo:hi].to(target.device)), 1)
        origins, dirs, gt = self.step_graph.inputs(data.rays.origins[lo:hi], data.rays.dirs[lo:hi], target)
        return StepState(
            step=step,
            frozen=frozen,
            masked=step >= schedule.start256,
            n=hi - lo,
            rays=Rays(origins, dirs),
            gt=gt,
            distortion_weight=distortion_weight,
            weights=weights,
            sparsity=sparsity,
            direct_cauchy=direct_cauchy,
            beta_on=beta_on,
            background_on=self.random_background and not suffix,
            residual_weight=residual_weight,
        )

    def _optimizer_step(self, s):
        """Touch masks, the fused optimizer step and the density floor of the touched rows."""
        grid, optimizer = self.grid, self.optimizer
        touch = grid._get_sparse_grad_indexer() if s.masked else None
        optimizer.set_density_touch_mask(touch)
        optimizer.set_residual_touch_mask(grid._get_sparse_grad_indexer())
        floored = optimizer.step(density_floor=None if s.frozen else -12.0)  # fused row-local pass floors itself
        with torch.no_grad():
            if not s.frozen and not floored:
                project_density_floor_(grid.density_data.data, floor=-12.0, touch_mask=touch)
        grid.clear_density_touch()

    def _log_progress(self, s, stage):
        """Training PSNR every 1000 steps and at the end; epoch records."""
        step, schedule, grid = s.step, self.schedule, self.grid
        PROGRESS.update('residual' if stage == 'suffix' else stage)
        self.psnr_count += 1
        if self.psnr_count == 1000 or step + 1 == self.end:
            value = float(self.psnr_sum / self.psnr_count)
            if not np.isfinite(value):
                raise RuntimeError('Nonfinite decomposition loss')
            self.log(
                'training',
                dict(
                    step=step + 1,
                    psnr=value,
                    resolution=schedule.resolution(step),
                    voxels=int(grid.capacity),
                    residual_l2_weight=s.residual_weight,
                    residual_ray_rms=float((self.residual_energy_sum / self.psnr_count).sqrt()),
                ),
            )
            self.psnr_sum.zero_()
            self.residual_energy_sum.zero_()
            self.psnr_count = 0
        if (step + 1) % schedule.epoch == 0 or step + 1 == self.end:
            self.log('epoch', dict(end=step + 1, seconds=self.training_clock() - self.epoch_tick))
            gc.collect()

    def run(self):
        """The step loop; returns the grid and the timing record."""
        args, schedule = self.args, self.schedule
        for step in range(self.start_step, self.end):
            self.step = step
            stage = (
                'res128'
                if step < schedule.start256
                else 'res256'
                if step < schedule.start512
                else 'res512'
                if step < schedule.first
                else 'fit'
                if step < schedule.end
                else 'suffix'
            )
            suffix = self.joint_suffix and step >= schedule.end
            self._begin_step(step, suffix)
            s = self._step_state(step, suffix)
            self.grid.density_data.requires_grad_(not s.frozen)
            self.step_graph.run(
                (
                    s.masked,
                    True,
                    s.frozen,
                    s.n,
                    bool(s.distortion_weight),
                    False,
                    s.sparsity,
                    s.beta_on,
                    args.w_beta,
                    args.w_mse,
                    s.background_on,
                ),
                functools.partial(self.forward_backward, s),
                eager=s.n != args.batch_size,
            )
            self.post_backward(s)
            self._optimizer_step(s)
            self._log_progress(s, stage)
        self._close_stage(self.end)
        self.log('step_graph', self.step_graph.record())
        self.grid._sync_auxiliary_tensors_device()  # offloaded observed caches back for the gauge and reports
        return self.grid, dict(
            stages=self.stages,
            loading_seconds=self.loading_seconds,
            observed_cache_seconds=self.cache_seconds,
            upsample_seconds=self.upsample_seconds,
            clustering_seconds=self.clustering.seconds,
            timing_note='Host wall time without CUDA barriers; cache/upsample/cluster costs overlap and must not be summed.',
        )


def decompose(*args, **kwargs):
    """Run one decomposition (Trainer); returns the grid and the timing record."""
    return Trainer(*args, **kwargs).run()
