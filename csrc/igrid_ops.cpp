// validate inputs and then dispatch to cuda
#include <cmath>
#include "component_mode.h"
#include <stdint.h>
#include <limits>
#include <utility>
#include <torch/extension.h>

#define CHECK_CUDA(x) \
        TORCH_CHECK(x.is_cuda(), #x " must be on cuda")
#define CHECK_FLOAT(x) \
        TORCH_CHECK(x.dtype()==torch::kFloat32, #x " must be float32")
#define CHECK_I32(x) \
        TORCH_CHECK(x.dtype()==torch::kInt32, #x " must be int32_t")
#define CHECK_I64(x) \
        TORCH_CHECK(x.dtype()==torch::kInt64, #x " must be int64_t")
#define CHECK_BOOL(x) \
        TORCH_CHECK(x.dtype()==torch::kBool, #x " must be bool")
#define CHECK_SHAPE(x, dims, channel)                           \
        TORCH_CHECK(                                            \
            (x).dim() == (dims) && (x).size(1) == (channel),    \
            #x, " must have dim=", (dims),                      \
            " and size(1)=", (channel),                         \
            ", but got shape ", (x).sizes())
#define CHECK_LINKS_SHAPE(x, dims) \
        TORCH_CHECK(                        \
            x.dim()==(dims),                \
            #x, " must has dim=", (dims),   \
            ", but got shape ", (x).sizes())
#define CHECK_CONTIGUOUS(x) \
        TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")

// forward declaration
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> render_forward_cuda(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,
    
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& sh_mult,
    torch::Tensor& links,

    torch::Tensor& sigma_data,
    torch::Tensor& albedo_data,
    torch::Tensor& shading_data,
    torch::Tensor& residual_data,
    const int32_t albedo_interp_mode,
    torch::Tensor& distortion_stats
);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
render_orbit_diagnostics_cuda(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& sh_mult,
    torch::Tensor& links,
    torch::Tensor& sigma_data,
    torch::Tensor& albedo_data,
    torch::Tensor& shading_data,
    torch::Tensor& residual_data,
    const int32_t albedo_interp_mode
);
// backward declaration
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> render_backward_cuda(
    const float step_size,
    const float near_clip,
    const float stop_thresh,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,
    const bool compute_density_grad,
    const bool detach_component_density,

    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& sh_mult,
    torch::Tensor& links,
    torch::Tensor& sigma_data,
    torch::Tensor& albedo_data,
    torch::Tensor& sh_data,
    torch::Tensor& residual_data,
    torch::Tensor& out_rgb,
    torch::Tensor& out_albedo,
    torch::Tensor& out_shading,
    torch::Tensor& out_residual,
    torch::Tensor& out_opacity,
    torch::Tensor& grad_rgb,       // [n_voxels]
    torch::Tensor& grad_albedo,      // [n_voxels, 3]
    torch::Tensor& grad_shading,         // [n_voxels, 9]
    torch::Tensor& grad_residual,
    torch::Tensor& grad_opacity,
    const int32_t albedo_interp_mode,
    torch::Tensor& density_touch_mask,
    torch::Tensor& distortion_stats,
    torch::Tensor& grad_distortion,
    const int32_t grad_flags
);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
render_distortion_forward_cuda(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& links,
    torch::Tensor& sigma_data
);
torch::Tensor render_distortion_backward_cuda(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& links,
    torch::Tensor& sigma_data,
    torch::Tensor& out_distortion,
    torch::Tensor& out_weight_sum,
    torch::Tensor& out_weighted_t,
    torch::Tensor& grad_distortion
);

std::tuple<torch::Tensor, torch::Tensor> liv_voxel_priors_forward_backward_cuda(
    torch::Tensor& rho_data,
    torch::Tensor& ell_data,
    torch::Tensor& observed_rgb_sum,
    torch::Tensor& observed_weight,
    torch::Tensor& observed_iw_sum,
    torch::Tensor& edge_u,
    torch::Tensor& edge_v,
    torch::Tensor& edge_confidence,
    torch::Tensor& eligible_rows,
    torch::Tensor& q_hat,
    torch::Tensor& palette_row_to_label,
    torch::Tensor& palette_centers,
    torch::Tensor& palette_q_hat,
    torch::Tensor& grad_rho,
    torch::Tensor& grad_ell,
    const float loss_scale,
    const float lambda_reflectance,
    const float lambda_shading,
    const float lambda_chroma,
    const float chroma_alpha,
    const float reflectance_p,
    const float reflectance_eps,
    const float denom_eps,
    const float palette_coefficient,
    const float palette_charbonnier_eps,
    const bool palette_enabled,
    const bool write_rho,
    const bool write_ell
);

torch::Tensor voxel_cauchy_forward_backward_cuda(
    torch::Tensor& sigma_data,
    torch::Tensor& grad_sigma,
    const float loss_scale,
    const bool write_gradient
);


static void check_render_forward_inputs(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,

    // torch::Tensor gsz,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& sh_mult,
    torch::Tensor& links,

    torch::Tensor& sigma_data,
    torch::Tensor& albedo_data,
    torch::Tensor& shading_data,
    torch::Tensor& residual_data,
    const int32_t albedo_interp_mode
) {
    TORCH_CHECK(step_size >= 0.0f, "step size must be non-negative");
    TORCH_CHECK(stop_thresh >= 0.0f, "step size must be non-negative");
    TORCH_CHECK(near_clip >= 0.0f, "step size must be non-negative");
    TORCH_CHECK(bkgd_brightness >= 0.0f, "step size must be non-negative");
    TORCH_CHECK(
        component_mode == MODE_LOG_INTRINSIC || component_mode == MODE_LOG_INTRINSIC_RESIDUAL || component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC,
        "component_mode must be 8 (log-intrinsic), 9 (plus the residual without DC) or 10 (residual with DC)");
    TORCH_CHECK(std::isfinite(residual_scale) && residual_scale > 0.0f,
                "residual_scale must be finite and positive");
    TORCH_CHECK(std::isfinite(shading_scale) && shading_scale > 0.0f,
                "shading_scale must be finite and positive");
    TORCH_CHECK(albedo_interp_mode >= 0 && albedo_interp_mode <= 2,
                "albedo_interp_mode must be 0 (valid-corner trilinear), 1 (nearest), or 2 (legacy trilinear)");
    TORCH_CHECK(shading_scale == 1.0f, "the log-intrinsic component modes require shading_scale=1");

    // check on the devices
    // TORCH_CHECK(origins.is_cuda, "origins must be on cuda.");
    CHECK_CUDA(origins);
    CHECK_CUDA(dirs);
    CHECK_CUDA(sh_mult);
    CHECK_CUDA(links);
    CHECK_CUDA(sigma_data);
    CHECK_CUDA(albedo_data);
    CHECK_CUDA(shading_data);
    CHECK_CUDA(residual_data);

    // check data type
    // TORCH_CHECK(origins.dtype == torch::kFloat32, "origins must be float32");
    CHECK_FLOAT(origins);
    CHECK_FLOAT(dirs);
    CHECK_FLOAT(sh_mult);
    CHECK_I32(links);
    CHECK_FLOAT(sigma_data);
    CHECK_FLOAT(albedo_data);
    CHECK_FLOAT(shading_data);
    CHECK_FLOAT(residual_data);

    // check dimensions
    // TORCH_CHECK(origins.dim == 2 && origins.size(1)==3, "origins must be (N,3)");
    CHECK_SHAPE(origins, 2, 3);
    CHECK_SHAPE(dirs, 2, 3);
    CHECK_SHAPE(sh_mult, 2, 9);
    CHECK_LINKS_SHAPE(links, 3);
    CHECK_SHAPE(sigma_data, 2, 1);
    CHECK_SHAPE(albedo_data, 2, 3);
    TORCH_CHECK(
        shading_data.dim() == 2 && shading_data.size(1) == 1,
        "shading_data must have 1 channel, but got shape ", shading_data.sizes());
    const int64_t expected_residual_channels =
        component_mode == MODE_LOG_INTRINSIC ? 0 : component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC ? 27 : 24;
    TORCH_CHECK(
        residual_data.dim() == 2
            && residual_data.size(1) == expected_residual_channels
            && (component_mode != MODE_LOG_INTRINSIC
                ? residual_data.size(0) == sigma_data.size(0)
                : residual_data.size(0) == 0),
        "residual_data must have ", expected_residual_channels,
        " channels for component_mode ", component_mode,
        ", but got shape ", residual_data.sizes());

    // apply.contiguous
    origins = origins.contiguous();
    dirs = dirs.contiguous();
    sh_mult = sh_mult.contiguous();
    links = links.contiguous();
    sigma_data = sigma_data.contiguous();
    albedo_data = albedo_data.contiguous();
    shading_data = shading_data.contiguous();
    residual_data = residual_data.contiguous();
}

static void check_distortion_inputs(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& links,
    torch::Tensor& sigma_data
) {
    TORCH_CHECK(step_size > 0.0f, "step size must be positive");
    TORCH_CHECK(
        std::isfinite(stop_thresh) && stop_thresh >= 0.0f,
        "stop threshold must be finite and non-negative");
    TORCH_CHECK(
        std::isfinite(near_clip) && near_clip >= 0.0f,
        "near clip must be finite and non-negative");
    CHECK_CUDA(origins);
    CHECK_CUDA(dirs);
    CHECK_CUDA(links);
    CHECK_CUDA(sigma_data);
    CHECK_FLOAT(origins);
    CHECK_FLOAT(dirs);
    CHECK_I32(links);
    CHECK_FLOAT(sigma_data);
    CHECK_SHAPE(origins, 2, 3);
    CHECK_SHAPE(dirs, 2, 3);
    CHECK_LINKS_SHAPE(links, 3);
    CHECK_SHAPE(sigma_data, 2, 1);
    TORCH_CHECK(
        origins.size(0) == dirs.size(0),
        "distortion origins and dirs must have matching ray counts");
    const auto device = origins.device();
    TORCH_CHECK(
        dirs.device() == device
            && links.device() == device
            && sigma_data.device() == device,
        "distortion origins, dirs, links, and sigma_data must be on the "
        "same CUDA device; got origins=", origins.device(),
        ", dirs=", dirs.device(),
        ", links=", links.device(),
        ", sigma_data=", sigma_data.device());
    TORCH_CHECK(
        links.size(0) >= 2 && links.size(1) >= 2 && links.size(2) >= 2,
        "distortion links must have at least two cells on every axis");
    origins = origins.contiguous();
    dirs = dirs.contiguous();
    links = links.contiguous();
    sigma_data = sigma_data.contiguous();
}


std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor
> render_forward(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,

    // torch::Tensor gsz,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& sh_mult,
    torch::Tensor& links,

    torch::Tensor& sigma_data,
    torch::Tensor& albedo_data,
    torch::Tensor& shading_data,
    torch::Tensor& residual_data,
    const int32_t albedo_interp_mode,
    torch::Tensor& distortion_stats
) {
    check_render_forward_inputs(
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
        albedo_interp_mode
    );

    if (distortion_stats.numel()) {
        CHECK_CUDA(distortion_stats); CHECK_FLOAT(distortion_stats);
        CHECK_CONTIGUOUS(distortion_stats); CHECK_SHAPE(distortion_stats, 2, 3);
        TORCH_CHECK((component_mode == MODE_LOG_INTRINSIC || component_mode == MODE_LOG_INTRINSIC_RESIDUAL || component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC), "Fused distortion requires mode 8, 9 or 10");
        TORCH_CHECK(distortion_stats.device() == origins.device() &&
                    distortion_stats.size(0) <= origins.size(0), "Invalid distortion stats");
    }
    // call cuda kernel

    return render_forward_cuda(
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
        albedo_interp_mode, distortion_stats
    );
}






std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
render_visibility_cuda(const float step_size, const float stop_thresh, const float near_clip,
                  torch::Tensor& origins, torch::Tensor& dirs,
                  torch::Tensor& links, torch::Tensor& sigma_data);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
render_visibility(const float step_size, const float stop_thresh, const float near_clip,
                  torch::Tensor& origins, torch::Tensor& dirs,
                  torch::Tensor& links, torch::Tensor& sigma_data) {
    check_distortion_inputs(step_size, stop_thresh, near_clip, origins, dirs, links, sigma_data);
    return render_visibility_cuda(step_size, stop_thresh, near_clip, origins, dirs, links, sigma_data);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
render_orbit_diagnostics(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& sh_mult,
    torch::Tensor& links,
    torch::Tensor& sigma_data,
    torch::Tensor& albedo_data,
    torch::Tensor& shading_data,
    torch::Tensor& residual_data,
    const int32_t albedo_interp_mode
) {
    check_render_forward_inputs(
        step_size, stop_thresh, near_clip, bkgd_brightness, component_mode,
        residual_scale, shading_scale, origins, dirs, sh_mult, links,
        sigma_data, albedo_data, shading_data, residual_data,
        albedo_interp_mode);
    TORCH_CHECK(
        component_mode == MODE_LOG_INTRINSIC || component_mode == MODE_LOG_INTRINSIC_RESIDUAL || component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC,
        "orbit diagnostics require component_mode 8, 9 or 10");
    return render_orbit_diagnostics_cuda(
        step_size, stop_thresh, near_clip, bkgd_brightness, component_mode,
        residual_scale, shading_scale, origins, dirs, sh_mult, links,
        sigma_data, albedo_data, shading_data, residual_data,
        albedo_interp_mode);
}


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> render_backward(
    const float step_size,
    const float near_clip,
    const float stop_thresh,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,
    const bool compute_density_grad,
    const bool detach_component_density,

    // torch::Tensor& gsz,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& sh_mult,
    torch::Tensor& links,

    torch::Tensor& sigma_data,
    torch::Tensor& albedo_data,
    torch::Tensor& sh_data,
    torch::Tensor& residual_data,

    torch::Tensor& out_rgb,
    torch::Tensor& out_albedo,
    torch::Tensor& out_shading,
    torch::Tensor& out_residual,
    torch::Tensor& out_opacity,

    torch::Tensor& grad_rgb,       // [n_voxels]
    torch::Tensor& grad_albedo,      // [n_voxels, 3]
    torch::Tensor& grad_shading,         // [n_voxels, 9]
    torch::Tensor& grad_residual,     // [n_voxels, 3]
    torch::Tensor& grad_opacity,      // [n_rays, 1]
    const int32_t albedo_interp_mode,
    torch::Tensor& density_touch_mask,
    torch::Tensor& distortion_stats,
    torch::Tensor& grad_distortion,
    const int64_t grad_flags = 15
) {
    if (distortion_stats.numel()) {
        CHECK_CUDA(distortion_stats); CHECK_FLOAT(distortion_stats);
        CHECK_CONTIGUOUS(distortion_stats); CHECK_SHAPE(distortion_stats, 2, 3);
        CHECK_CUDA(grad_distortion); CHECK_FLOAT(grad_distortion);
        CHECK_CONTIGUOUS(grad_distortion);
        TORCH_CHECK((component_mode == MODE_LOG_INTRINSIC || component_mode == MODE_LOG_INTRINSIC_RESIDUAL || component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC) && distortion_stats.device() == origins.device() &&
                    grad_distortion.device() == origins.device() &&
                    distortion_stats.size(0) <= origins.size(0) &&
                    grad_distortion.numel() == distortion_stats.size(0), "Invalid distortion gradient");
    }
    TORCH_CHECK(step_size >= 0.0f, "step size must be non-negative");
    TORCH_CHECK(near_clip >= 0.0f, "step size must be non-negative");
    TORCH_CHECK(stop_thresh >= 0.0f, "step size must be non-negative");
    TORCH_CHECK(bkgd_brightness >= 0.0f, "step size must be non-negative");
    TORCH_CHECK(
        component_mode == MODE_LOG_INTRINSIC || component_mode == MODE_LOG_INTRINSIC_RESIDUAL || component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC,
        "component_mode must be 8 (log-intrinsic), 9 (plus the residual without DC) or 10 (residual with DC)");
    TORCH_CHECK(std::isfinite(residual_scale) && residual_scale > 0.0f,
                "residual_scale must be finite and positive");
    TORCH_CHECK(std::isfinite(shading_scale) && shading_scale > 0.0f,
                "shading_scale must be finite and positive");
    TORCH_CHECK(albedo_interp_mode >= 0 && albedo_interp_mode <= 2,
                "albedo_interp_mode must be 0 (valid-corner trilinear), 1 (nearest), or 2 (legacy trilinear)");
    TORCH_CHECK(shading_scale == 1.0f, "the log-intrinsic component modes require shading_scale=1");

    // CHECK_CUDA(gsz);
    CHECK_CUDA(origins);
    CHECK_CUDA(dirs);
    CHECK_CUDA(sh_mult);
    CHECK_CUDA(links);
    CHECK_CUDA(sigma_data);
    CHECK_CUDA(albedo_data);
    CHECK_CUDA(sh_data);
    CHECK_CUDA(residual_data);
    CHECK_CUDA(out_rgb);
    CHECK_CUDA(out_albedo);
    CHECK_CUDA(out_shading);
    CHECK_CUDA(out_residual);
    CHECK_CUDA(out_opacity);
    CHECK_CUDA(grad_rgb);
    CHECK_CUDA(grad_albedo);
    CHECK_CUDA(grad_shading);
    CHECK_CUDA(grad_residual);
    CHECK_CUDA(grad_opacity);
    if (density_touch_mask.numel() > 0) {
        CHECK_CUDA(density_touch_mask);
    }

    // CHECK_FLOAT(gsz);
    CHECK_FLOAT(origins);
    CHECK_FLOAT(dirs);
    CHECK_FLOAT(sh_mult);
    CHECK_I32(links);
    CHECK_FLOAT(sigma_data);
    CHECK_FLOAT(albedo_data);
    CHECK_FLOAT(sh_data);
    CHECK_FLOAT(residual_data);
    CHECK_FLOAT(out_rgb);
    CHECK_FLOAT(out_albedo);
    CHECK_FLOAT(out_shading);
    CHECK_FLOAT(out_residual);
    CHECK_FLOAT(out_opacity);
    CHECK_FLOAT(grad_rgb);
    CHECK_FLOAT(grad_albedo);
    CHECK_FLOAT(grad_shading);
    CHECK_FLOAT(grad_residual);
    CHECK_FLOAT(grad_opacity);
    if (density_touch_mask.numel() > 0) {
        CHECK_BOOL(density_touch_mask);
    }

    // CHECK_SHAPE(gsz, 1, 3);
    CHECK_SHAPE(origins, 2, 3);
    CHECK_SHAPE(dirs, 2, 3);
    CHECK_SHAPE(sh_mult, 2, 9);
    CHECK_LINKS_SHAPE(links, 3);
    CHECK_SHAPE(sigma_data, 2, 1);
    CHECK_SHAPE(albedo_data, 2, 3);
    TORCH_CHECK(
        sh_data.dim() == 2 && sh_data.size(1) == 1,
        "shading_data must have 1 channel, but got shape ", sh_data.sizes());
    const int64_t expected_residual_channels =
        component_mode == MODE_LOG_INTRINSIC ? 0 : component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC ? 27 : 24;
    TORCH_CHECK(
        residual_data.dim() == 2
            && residual_data.size(1) == expected_residual_channels
            && (component_mode != MODE_LOG_INTRINSIC
                ? residual_data.size(0) == sigma_data.size(0)
                : residual_data.size(0) == 0),
        "residual_data must have ", expected_residual_channels,
        " channels for component_mode ", component_mode,
        ", but got shape ", residual_data.sizes());
    CHECK_SHAPE(out_rgb, 2, 3);
    CHECK_SHAPE(out_albedo, 2, 3);
    CHECK_SHAPE(out_shading, 2, 1);
    CHECK_SHAPE(out_residual, 2, 3);
    CHECK_SHAPE(out_opacity, 2, 1);
    CHECK_SHAPE(grad_rgb, 2, 3);
    CHECK_SHAPE(grad_albedo, 2, 3);
    CHECK_SHAPE(grad_shading, 2, 1);
    CHECK_SHAPE(grad_residual, 2, 3);
    CHECK_SHAPE(grad_opacity, 2, 1);
    if (density_touch_mask.numel() > 0) {
        TORCH_CHECK(
            density_touch_mask.dim() == 1
                && density_touch_mask.size(0) == sigma_data.size(0),
            "density_touch_mask must be 1D with one entry per stored density "
            "row, but got shape ", density_touch_mask.sizes(),
            " for sigma_data shape ", sigma_data.sizes());
        TORCH_CHECK(
            density_touch_mask.is_contiguous(),
            "density_touch_mask must be contiguous");
    }

    // gsz = gsz.contiguous
    origins = origins.contiguous();
    dirs = dirs.contiguous();
    sh_mult = sh_mult.contiguous();
    links = links.contiguous();
    sigma_data = sigma_data.contiguous();
    albedo_data = albedo_data.contiguous();
    sh_data = sh_data.contiguous();
    residual_data = residual_data.contiguous();
    out_rgb = out_rgb.contiguous();
    out_albedo = out_albedo.contiguous();
    out_shading = out_shading.contiguous();
    out_residual = out_residual.contiguous();
    out_opacity = out_opacity.contiguous();
    grad_rgb = grad_rgb.contiguous();
    grad_albedo = grad_albedo.contiguous();
    grad_shading = grad_shading.contiguous();
    grad_residual = grad_residual.contiguous();
    grad_opacity = grad_opacity.contiguous();

    return render_backward_cuda(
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
        density_touch_mask, distortion_stats, grad_distortion, static_cast<int32_t>(grad_flags)
    );
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
render_distortion_forward(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& links,
    torch::Tensor& sigma_data
) {
    check_distortion_inputs(
        step_size, stop_thresh, near_clip,
        origins, dirs, links, sigma_data);
    return render_distortion_forward_cuda(
        step_size, stop_thresh, near_clip,
        origins, dirs, links, sigma_data);
}


torch::Tensor render_distortion_backward(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& links,
    torch::Tensor& sigma_data,
    torch::Tensor& out_distortion,
    torch::Tensor& out_weight_sum,
    torch::Tensor& out_weighted_t,
    torch::Tensor& grad_distortion
) {
    check_distortion_inputs(
        step_size, stop_thresh, near_clip,
        origins, dirs, links, sigma_data);
    CHECK_CUDA(out_distortion);
    CHECK_CUDA(out_weight_sum);
    CHECK_CUDA(out_weighted_t);
    CHECK_CUDA(grad_distortion);
    CHECK_FLOAT(out_distortion);
    CHECK_FLOAT(out_weight_sum);
    CHECK_FLOAT(out_weighted_t);
    CHECK_FLOAT(grad_distortion);
    const auto device = origins.device();
    TORCH_CHECK(
        out_distortion.device() == device
            && out_weight_sum.device() == device
            && out_weighted_t.device() == device
            && grad_distortion.device() == device,
        "distortion outputs and grad_distortion must share the input CUDA "
        "device; got input=", device,
        ", out_distortion=", out_distortion.device(),
        ", out_weight_sum=", out_weight_sum.device(),
        ", out_weighted_t=", out_weighted_t.device(),
        ", grad_distortion=", grad_distortion.device());
    TORCH_CHECK(
        out_distortion.dim() == 1
            && out_weight_sum.dim() == 1
            && out_weighted_t.dim() == 1
            && grad_distortion.dim() == 1
            && out_distortion.size(0) == origins.size(0)
            && out_weight_sum.size(0) == origins.size(0)
            && out_weighted_t.size(0) == origins.size(0)
            && grad_distortion.size(0) == origins.size(0),
        "distortion outputs and gradients must be [n_rays]");
    out_distortion = out_distortion.contiguous();
    out_weight_sum = out_weight_sum.contiguous();
    out_weighted_t = out_weighted_t.contiguous();
    grad_distortion = grad_distortion.contiguous();
    return render_distortion_backward_cuda(
        step_size,
        stop_thresh,
        near_clip,
        origins,
        dirs,
        links,
        sigma_data,
        out_distortion,
        out_weight_sum,
        out_weighted_t,
        grad_distortion);
}


static void check_loss_tensor(
    const torch::Tensor& value,
    const c10::Device& device,
    const char* name
) {
    TORCH_CHECK(value.is_cuda(), name, " must be on cuda");
    TORCH_CHECK(value.device() == device, name, " must be on the same CUDA device");
    TORCH_CHECK(value.is_contiguous(), name, " must be contiguous");
}


static void check_loss_float_tensor(
    const torch::Tensor& value,
    const c10::Device& device,
    const char* name
) {
    check_loss_tensor(value, device, name);
    TORCH_CHECK(value.dtype() == torch::kFloat32, name, " must be float32");
}


static void check_loss_gradient_buffer(
    const torch::Tensor& grad,
    const torch::Tensor& field,
    const bool write_gradient,
    const c10::Device& device,
    const char* name
) {
    check_loss_float_tensor(grad, device, name);
    if (write_gradient) {
        TORCH_CHECK(
            grad.sizes() == field.sizes(),
            name, " must exactly match its writable field tensor");
    } else {
        TORCH_CHECK(
            grad.numel() == 0,
            name, " must be a zero-sized no-write sentinel when disabled");
    }
}


std::tuple<torch::Tensor, torch::Tensor> liv_voxel_priors_forward_backward(
    torch::Tensor& rho_data,
    torch::Tensor& ell_data,
    torch::Tensor& observed_rgb_sum,
    torch::Tensor& observed_weight,
    torch::Tensor& observed_iw_sum,
    torch::Tensor& edge_u,
    torch::Tensor& edge_v,
    torch::Tensor& edge_confidence,
    torch::Tensor& eligible_rows,
    torch::Tensor& q_hat,
    torch::Tensor& palette_row_to_label,
    torch::Tensor& palette_centers,
    torch::Tensor& palette_q_hat,
    torch::Tensor& grad_rho,
    torch::Tensor& grad_ell,
    const float loss_scale,
    const float lambda_reflectance,
    const float lambda_shading,
    const float lambda_chroma,
    const float chroma_alpha,
    const float reflectance_p,
    const float reflectance_eps,
    const float denom_eps,
    const float palette_coefficient,
    const float palette_charbonnier_eps,
    const bool palette_enabled,
    const bool write_rho,
    const bool write_ell
) {
    const auto device = rho_data.device();
    for (const auto& item : {
            std::make_pair(&rho_data, "rho_data"),
            std::make_pair(&ell_data, "ell_data"),
            std::make_pair(&observed_rgb_sum, "observed_rgb_sum"),
            std::make_pair(&observed_weight, "observed_weight"),
            std::make_pair(&observed_iw_sum, "observed_iw_sum"),
            std::make_pair(&edge_confidence, "edge_confidence"),
            std::make_pair(&q_hat, "q_hat")}) {
        check_loss_float_tensor(*item.first, device, item.second);
    }
    check_loss_tensor(edge_u, device, "edge_u");
    check_loss_tensor(edge_v, device, "edge_v");
    check_loss_tensor(eligible_rows, device, "eligible_rows");
    TORCH_CHECK(edge_u.dtype() == torch::kInt32, "edge_u must be int32_t");
    TORCH_CHECK(edge_v.dtype() == torch::kInt32, "edge_v must be int32_t");
    TORCH_CHECK(
        eligible_rows.dtype() == torch::kInt32,
        "eligible_rows must be int32_t");
    check_loss_gradient_buffer(grad_rho, rho_data, write_rho, device, "grad_rho");
    check_loss_gradient_buffer(grad_ell, ell_data, write_ell, device, "grad_ell");

    TORCH_CHECK(
        rho_data.dim() == 2 && rho_data.size(1) == 3,
        "rho_data must have shape [V,3], got ", rho_data.sizes());
    TORCH_CHECK(
        ell_data.dim() == 2 && ell_data.size(1) == 1,
        "ell_data must have shape [V,1], got ", ell_data.sizes());
    const auto row_count = rho_data.size(0);
    TORCH_CHECK(
        row_count <= std::numeric_limits<int32_t>::max(),
        "LIV prior field has too many rows for the CUDA kernel");
    TORCH_CHECK(
        ell_data.size(0) == row_count
            && observed_rgb_sum.sizes() == rho_data.sizes()
            && observed_weight.dim() == 2
            && observed_weight.size(0) == row_count
            && observed_weight.size(1) == 1
            && observed_iw_sum.sizes() == observed_weight.sizes(),
        "LIV prior fields/cache tensors must share V and their registered channels");
    TORCH_CHECK(
        q_hat.dim() == 1 && q_hat.size(0) == row_count,
        "LIV prior q_hat must have shape [V]");
    if (palette_enabled) {
        check_loss_tensor(
            palette_row_to_label, device, "palette_row_to_label");
        check_loss_float_tensor(palette_centers, device, "palette_centers");
        check_loss_float_tensor(palette_q_hat, device, "palette_q_hat");
        TORCH_CHECK(
            palette_row_to_label.dtype() == torch::kInt32
                && palette_row_to_label.dim() == 1
                && palette_row_to_label.size(0) == row_count,
            "palette_row_to_label must be int32 [V]");
        TORCH_CHECK(
            palette_centers.dim() == 2 && palette_centers.size(0) > 0
                && palette_centers.size(1) == 3
                && palette_centers.size(0) <= std::numeric_limits<int32_t>::max(),
            "palette_centers must be non-empty float32 [K,3]");
        TORCH_CHECK(
            palette_q_hat.dim() == 1 && palette_q_hat.size(0) == row_count,
            "palette_q_hat must be float32 [V]");
    } else {
        TORCH_CHECK(
            palette_row_to_label.numel() == 0
                && palette_centers.numel() == 0
                && palette_q_hat.numel() == 0,
            "disabled palette payload must use empty sentinels");
    }
    TORCH_CHECK(
        edge_u.dim() == 1 && edge_v.dim() == 1 && edge_confidence.dim() == 1
            && edge_u.numel() == edge_v.numel()
            && edge_u.numel() == edge_confidence.numel(),
        "LIV prior edge tensors must be aligned vectors");
    TORCH_CHECK(
        edge_u.numel() <= std::numeric_limits<int32_t>::max(),
        "LIV prior graph has too many edges for the CUDA kernel");
    TORCH_CHECK(
        eligible_rows.dim() == 1
            && eligible_rows.numel() <= std::numeric_limits<int32_t>::max(),
        "LIV prior eligible rows must be an int32-addressable vector");
    TORCH_CHECK(
        std::isfinite(loss_scale) && loss_scale >= 0.0f
            && std::isfinite(lambda_reflectance) && lambda_reflectance >= 0.0f
            && std::isfinite(lambda_shading) && lambda_shading >= 0.0f
            && std::isfinite(lambda_chroma) && lambda_chroma >= 0.0f
            && std::isfinite(chroma_alpha) && chroma_alpha >= 0.0f
            && std::isfinite(palette_coefficient)
            && palette_coefficient >= 0.0f,
        "LIV prior scales must be finite and non-negative");
    TORCH_CHECK(
        std::isfinite(reflectance_p)
            && reflectance_p > 0.0f && reflectance_p < 1.0f,
        "LIV prior reflectance_p must be finite and in (0,1)");
    TORCH_CHECK(
        std::isfinite(reflectance_eps) && reflectance_eps > 0.0f
            && std::isfinite(denom_eps) && denom_eps > 0.0f
            && std::isfinite(palette_charbonnier_eps)
            && palette_charbonnier_eps > 0.0f,
        "LIV prior epsilons must be finite and positive");
    TORCH_CHECK(
        palette_enabled == (palette_coefficient > 0.0f),
        "palette_enabled must exactly match a positive palette coefficient");
    return liv_voxel_priors_forward_backward_cuda(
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
        write_ell);
}


torch::Tensor voxel_cauchy_forward_backward(
    torch::Tensor& sigma_data,
    torch::Tensor& grad_sigma,
    const float loss_scale,
    const bool write_gradient
) {
    CHECK_CUDA(sigma_data);
    CHECK_FLOAT(sigma_data);
    CHECK_CONTIGUOUS(sigma_data);
    const auto device = sigma_data.device();
    check_loss_gradient_buffer(
        grad_sigma, sigma_data, write_gradient, device, "grad_sigma");
    TORCH_CHECK(
        sigma_data.dim() == 2 && sigma_data.size(1) == 1,
        "sigma_data must have shape [V, 1], got ", sigma_data.sizes());
    TORCH_CHECK(
        sigma_data.size(0) <= std::numeric_limits<int32_t>::max(),
        "sigma_data has too many rows for the CUDA Cauchy kernel");
    TORCH_CHECK(
        std::isfinite(loss_scale) && loss_scale >= 0.0f,
        "loss_scale must be finite and non-negative");
    return voxel_cauchy_forward_backward_cuda(
        sigma_data, grad_sigma, loss_scale, write_gradient);
}
