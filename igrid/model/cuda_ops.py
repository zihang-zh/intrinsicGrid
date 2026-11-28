"""The CUDA extension igrid._C (installed by `pip install -e .`, else compiled once on first import), thin wrappers of
its kernels (rendering, observed colours, local priors, Cauchy density prior, optimizers) and the autograd function of
the renderer."""

import os
import re
from pathlib import Path
from typing import Any, Tuple

import torch
from torch.autograd import Function

_RECORD = None


def tag(arch_list):
    """'8.6' -> 'sm86', '8.6;12.0' -> 'sm86_120' (directory name for an architecture list)."""
    return 'sm' + '_'.join(re.sub(r'[^0-9]', '', a) for a in re.split(r'[;\s]+', arch_list.strip()) if a)


def configure():
    """Architecture list and per-architecture build directory of the visible GPU; returns a record of the GPU."""
    global _RECORD
    if _RECORD is not None:
        return _RECORD
    if not torch.cuda.is_available():
        _RECORD = dict(cuda=False)
        return _RECORD
    major, minor = torch.cuda.get_device_capability()
    detected = f'{major}.{minor}'
    user = os.environ.get('TORCH_CUDA_ARCH_LIST', '').strip()
    arch_list = user or detected
    os.environ['TORCH_CUDA_ARCH_LIST'] = arch_list
    base = os.environ.get('TORCH_EXTENSIONS_DIR')
    if base:
        base = Path(base)
        if not re.fullmatch(r'sm[0-9_]+', base.name):
            base = base / tag(arch_list)
        os.environ['TORCH_EXTENSIONS_DIR'] = str(base)
    properties = torch.cuda.get_device_properties(0)
    limit = os.environ.get('IGRID_GPU_MEMORY_GIB')
    if limit:
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(limit) * 2**30 / properties.total_memory), 0)
    _RECORD = dict(
        cuda=True,
        gpu=properties.name,
        compute_capability=detected,
        memory_gib=round(properties.total_memory / 2**30, 1),
        multiprocessors=properties.multi_processor_count,
        torch_cuda_arch_list=arch_list,
        arch_list_source='user' if user else 'detected',
        extensions_dir=os.environ.get('TORCH_EXTENSIONS_DIR'),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        memory_limit_gib=float(limit) if limit else None,
    )
    return _RECORD


def _load_extension():
    """igrid._C as installed by `pip install -e .`; without an installed build, compile it once (JIT) into
    TORCH_EXTENSIONS_DIR. Returns (module, how)."""
    from igrid.model import build

    try:
        from igrid import _C as module

        how = 'installed'
    except ImportError:
        from torch.utils.cpp_extension import load

        configure()
        module = load(
            name=f'igrid_cuda_v{build.VERSION}',
            sources=build.source_paths(),
            extra_include_paths=[str(build.INCLUDE)],
            extra_cflags=build.CXX_FLAGS,
            extra_cuda_cflags=build.NVCC_FLAGS,
            verbose=True,
        )
        how = 'jit'
    if getattr(module, 'VERSION', None) != build.VERSION:
        raise RuntimeError(
            f'The {how} CUDA extension is outdated (version {getattr(module, "VERSION", None)}, '
            f'expected {build.VERSION}); rebuild it with `pip install -e .`'
        )
    return module, how


_C, _HOW = _load_extension()
print(f"Using the {_HOW} igrid CUDA extension.")
_EMPTY_DISTORTION = torch.empty(0)


def fused_row_adamw_step(
    touch,
    residual,
    albedo,
    shading,
    density,
    hyper,
    row_list,
    row_count,
    field_adam,
    density_adam,
    residual_adam,
    density_floor,
):
    """sync-free row-local AdamW (csrc/igrid_optimizer.cu); each field is a (parameter, grad, exp_avg,
    exp_avg_sq, row_step) list or [] when it does not train; hyper is the device learning-rate/decay vector."""
    return _C.fused_row_adamw_step(
        touch,
        list(residual),
        list(albedo),
        list(shading),
        list(density),
        hyper,
        row_list,
        row_count,
        [float(v) for v in field_adam],
        [float(v) for v in density_adam],
        [float(v) for v in residual_adam],
        float(density_floor),
    )


def render_forward(
    step_size,
    stop_thresh,
    near_clip,
    bkgd_brightness,
    component_mode,
    residual_scale,
    shading_scale,
    origins,
    dirs,
    sh_mult,
    links,
    sigma_data,
    albedo_data,
    shading_data,
    residual_data,
    albedo_interp_mode,
    distortion_stats=None,
):
    return _C.render_forward(
        step_size,
        stop_thresh,
        near_clip,
        bkgd_brightness,
        component_mode,
        residual_scale,
        shading_scale,
        origins,
        dirs,
        sh_mult,
        links,
        sigma_data,
        albedo_data,
        shading_data,
        residual_data,
        albedo_interp_mode,
        distortion_stats if distortion_stats is not None else _EMPTY_DISTORTION,
    )


def render_visibility(step_size, stop_thresh, near_clip, origins, dirs, links, sigma_data):
    return _C.render_visibility(step_size, stop_thresh, near_clip, origins, dirs, links, sigma_data)


def render_orbit_diagnostics(
    step_size,
    stop_thresh,
    near_clip,
    bkgd_brightness,
    component_mode,
    residual_scale,
    shading_scale,
    origins,
    dirs,
    sh_mult,
    links,
    sigma_data,
    albedo_data,
    shading_data,
    residual_data,
    albedo_interp_mode,
):
    return _C.render_orbit_diagnostics(
        step_size,
        stop_thresh,
        near_clip,
        bkgd_brightness,
        component_mode,
        residual_scale,
        shading_scale,
        origins,
        dirs,
        sh_mult,
        links,
        sigma_data,
        albedo_data,
        shading_data,
        residual_data,
        albedo_interp_mode,
    )


def render_backward(
    step_size,
    near_clip,
    stop_thresh,
    bkgd_brightness,
    component_mode,
    residual_scale,
    shading_scale,
    compute_density_grad,
    detach_component_density,
    origins,
    dirs,
    sh_mult,
    links,
    sigma_data,
    albedo_data,
    sh_data,
    residual_data,
    out_rgb,
    out_albedo,
    out_shading,
    out_residual,
    out_opacity,
    grad_rgb,
    grad_albedo,
    grad_shading,
    grad_residual,
    grad_opacity,
    albedo_interp_mode,
    density_touch_mask,
    distortion_stats=None,
    grad_distortion=None,
    grad_flags=15,
):
    """grad_flags: bit 0 albedo, bit 1 shading, bit 2 residual gradients are written; bit 3 lets the RGB loss reach
    the albedo gradient (15: all)."""
    return _C.render_backward(
        step_size,
        near_clip,
        stop_thresh,
        bkgd_brightness,
        component_mode,
        residual_scale,
        shading_scale,
        compute_density_grad,
        detach_component_density,
        origins,
        dirs,
        sh_mult,
        links,
        sigma_data,
        albedo_data,
        sh_data,
        residual_data,
        out_rgb,
        out_albedo,
        out_shading,
        out_residual,
        out_opacity,
        grad_rgb,
        grad_albedo,
        grad_shading,
        grad_residual,
        grad_opacity,
        albedo_interp_mode,
        density_touch_mask,
        distortion_stats if distortion_stats is not None else _EMPTY_DISTORTION,
        grad_distortion if grad_distortion is not None else _EMPTY_DISTORTION,
        int(grad_flags),
    )


def observed_chroma_cache_forward(*args):
    return _C.observed_chroma_cache_forward(*args)


def liv_voxel_priors_forward_backward(
    rho_data,
    ell_data,
    observed_rgb_sum,
    observed_weight,
    observed_iw_sum,
    edge_u,
    edge_v,
    edge_confidence,
    eligible_rows,
    q_hat,
    palette_row_to_label,
    palette_centers,
    palette_q_hat,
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
    palette_coefficient,
    palette_charbonnier_eps,
    palette_enabled,
    write_rho,
    write_ell,
):
    """Add the sampled LIV prior gradients (and the optional palette term) to the gradient buffers."""
    return _C.liv_voxel_priors_forward_backward(
        rho_data,
        ell_data,
        observed_rgb_sum,
        observed_weight,
        observed_iw_sum,
        edge_u,
        edge_v,
        edge_confidence,
        eligible_rows,
        q_hat,
        palette_row_to_label,
        palette_centers,
        palette_q_hat,
        grad_rho,
        grad_ell,
        float(loss_scale),
        float(lambda_reflectance),
        float(lambda_shading),
        float(lambda_chroma),
        float(chroma_alpha),
        float(reflectance_p),
        float(reflectance_eps),
        float(denom_eps),
        float(palette_coefficient),
        float(palette_charbonnier_eps),
        bool(palette_enabled),
        bool(write_rho),
        bool(write_ell),
    )


def voxel_cauchy_forward_backward(
    sigma_data,
    grad_sigma,
    loss_scale,
    write_gradient,
):
    """Add exact global Cauchy density gradients into a caller-owned buffer."""
    return _C.voxel_cauchy_forward_backward(sigma_data, grad_sigma, float(loss_scale), bool(write_gradient))


class iGridRenderFunction(Function):
    @staticmethod
    def forward(
        ctx,
        step_size: float,
        stop_thresh: float,
        near_clip: float,
        bkgd_brightness: float,
        component_mode: int,
        residual_scale: float,
        shading_scale: float,
        detach_component_density: bool,
        origins: torch.Tensor,
        dirs: torch.Tensor,
        sh_mult: torch.Tensor,
        links: torch.Tensor,
        sigma_data: torch.Tensor,
        albedo_data: torch.Tensor,
        shading_data: torch.Tensor,
        residual_data: torch.Tensor,
        albedo_interp_mode: int,
        density_touch_mask: torch.Tensor,
        distortion_rays: int = 0,
        albedo_from_rgb: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:

        distortion_stats = origins.new_zeros((distortion_rays, 3)) if distortion_rays else None
        ctx.distortion_rays = distortion_rays
        out_rgb, out_albedo, out_shading, out_residual, out_opacity = render_forward(
            step_size,
            stop_thresh,
            near_clip,
            bkgd_brightness,
            component_mode,
            residual_scale,
            shading_scale,
            origins,
            dirs,
            sh_mult,
            links,
            sigma_data,
            albedo_data,
            shading_data,
            residual_data,
            albedo_interp_mode,
            distortion_stats,
        )
        ctx.save_for_backward(
            origins,
            dirs,
            sh_mult,
            links,
            sigma_data,
            albedo_data,
            shading_data,
            residual_data,
            out_rgb,
            out_albedo,
            out_shading,
            out_residual,
            out_opacity,
            distortion_stats,
        )
        ctx.step_size = step_size
        ctx.stop_thresh = stop_thresh
        ctx.near_clip = near_clip
        ctx.bkgd_brightness = bkgd_brightness
        ctx.component_mode = component_mode
        ctx.residual_scale = residual_scale
        ctx.shading_scale = shading_scale
        ctx.detach_component_density = detach_component_density
        ctx.albedo_interp_mode = albedo_interp_mode
        ctx.density_touch_mask = density_touch_mask
        # False: the RGB loss does not reach the albedo gradient (only the reflectance output does); used by the
        # alignment so that R follows the teacher and S follows RGB in one backward pass.
        ctx.albedo_from_rgb = bool(albedo_from_rgb)

        outputs = (out_rgb, out_albedo, out_shading, out_residual, out_opacity)
        return outputs + (distortion_stats[:, 0],) if distortion_rays else outputs

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        grad_rgb, grad_albedo, grad_shading, grad_residual, grad_opacity = grad_outputs[:5]
        grad_distortion = grad_outputs[5].contiguous() if ctx.distortion_rays else None

        step_size = ctx.step_size
        near_clip = ctx.near_clip
        stop_thresh = ctx.stop_thresh
        bkgd_brightness = ctx.bkgd_brightness
        component_mode = ctx.component_mode
        residual_scale = ctx.residual_scale
        shading_scale = ctx.shading_scale
        detach_component_density = ctx.detach_component_density
        albedo_interp_mode = ctx.albedo_interp_mode
        density_touch_mask = ctx.density_touch_mask
        (
            origins,
            dirs,
            sh_mult,
            links,
            sigma_data,
            albedo_data,
            sh_data,
            residual_data,
            out_rgb,
            out_albedo,
            out_shading,
            out_residual,
            out_opacity,
            distortion_stats,
        ) = ctx.saved_tensors

        compute_density_grad = ctx.needs_input_grad[12]
        need_albedo, need_shading, need_residual = ctx.needs_input_grad[13:16]
        # Skip the atomics and zero-filled buffers of gradients nobody needs (frozen fields).
        grad_flags = (
            (1 if need_albedo else 0)
            | (2 if need_shading else 0)
            | (4 if need_residual else 0)
            | (8 if ctx.albedo_from_rgb else 0)
        )
        out_sigma_grad, out_albedo_grad, out_shading_grad, out_residual_grad = render_backward(
            step_size,
            near_clip,
            stop_thresh,
            bkgd_brightness,
            component_mode,
            residual_scale,
            shading_scale,
            compute_density_grad,
            detach_component_density,
            origins,
            dirs,
            sh_mult,
            links,
            sigma_data,
            albedo_data,
            sh_data,
            residual_data,
            out_rgb,
            out_albedo,
            out_shading,
            out_residual,
            out_opacity,
            grad_rgb,
            grad_albedo,
            grad_shading,
            grad_residual,
            grad_opacity,
            albedo_interp_mode,
            density_touch_mask,
            distortion_stats,
            grad_distortion,
            grad_flags,
        )

        gradients = (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            out_sigma_grad if compute_density_grad else None,
            out_albedo_grad if need_albedo else None,
            out_shading_grad if need_shading else None,
            out_residual_grad if need_residual else None,
            None,
            None,
        )
        return gradients + (None,) * (len(ctx.needs_input_grad) - len(gradients))
