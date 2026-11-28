#include <stdint.h>
#include <torch/extension.h>
#include "grouped_render.h"

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> render_forward(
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
);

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
    torch::Tensor& grad_residual,
    torch::Tensor& grad_opacity,
    const int32_t albedo_interp_mode,
    torch::Tensor& density_touch_mask,
    torch::Tensor& distortion_stats,
    torch::Tensor& grad_distortion,
    const int64_t grad_flags
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> render_distortion_forward(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& links,
    torch::Tensor& sigma_data
);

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
);

void masked_density_adamw_step_cuda(
    torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&,
    double, double, double, double);

void fused_row_adamw_step_cuda(
    torch::Tensor&, std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>,
    std::vector<torch::Tensor>, torch::Tensor&, torch::Tensor&, torch::Tensor&, std::vector<double>,
    std::vector<double>, std::vector<double>, double);

void masked_residual_adamw_step_cuda(
    torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&,
    double, double, double, double, double);

void sparse_residual_adamw_step_cuda(
    torch::Tensor& parameter,
    torch::Tensor& gradient,
    torch::Tensor& exp_avg,
    torch::Tensor& exp_avg_sq,
    torch::Tensor& row_step,
    torch::Tensor& row_indices,
    const double learning_rate,
    const double beta1,
    const double beta2,
    const double epsilon,
    const double weight_decay
);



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
);

torch::Tensor voxel_cauchy_forward_backward(
    torch::Tensor& sigma_data,
    torch::Tensor& grad_sigma,
    const float loss_scale,
    const bool write_gradient
);

void grid_weight_render_forward(
    torch::Tensor origins,
    torch::Tensor dirs_grid,
    torch::Tensor sigma_grid,
    torch::Tensor grid_weight_out,
    double step_size,
    double stop_thresh,
    double near_clip,
    bool last_sample_opaque
);

void observed_chroma_cache_forward(
    torch::Tensor origins,
    torch::Tensor dirs_grid,
    torch::Tensor foreground_feature,
    torch::Tensor ray_confidence,
    torch::Tensor ray_iw,
    torch::Tensor links,
    torch::Tensor sigma_data,
    torch::Tensor feature_sum,
    torch::Tensor weight_sum,
    torch::Tensor iw_sum,
    torch::Tensor view_count,
    torch::Tensor dominant_rows,
    torch::Tensor dominant_confidence,
    torch::Tensor dominant_sample_indices,
    torch::Tensor dominant_weights,
    torch::Tensor dominant_corner_rows,
    torch::Tensor dominant_corner_basis,
    torch::Tensor valid_basis_mass,
    double step_size,
    double stop_thresh,
    double near_clip,
    double min_sample_weight,
    double valid_basis_mass_min,
    bool all_valid_trilinear
);


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
render_visibility(const float step_size, const float stop_thresh, const float near_clip,
                  torch::Tensor& origins, torch::Tensor& dirs,
                  torch::Tensor& links, torch::Tensor& sigma_data);

void register_chroma_buffer(pybind11::module_& m);  // chroma_buffer.cu
void register_sparse_tv(pybind11::module_& m);      // sparse_tv.cu


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.attr("VERSION") = 8;  // igrid/model/build.py VERSION; bump both when a kernel changes
    register_chroma_buffer(m);
    register_sparse_tv(m);
    m.attr("DISTORTION_FUSION_ABI") = 1;
    m.attr("SELECTIVE_GRAD_ABI") = 1;  // render_backward takes grad_flags
    m.attr("MASKED_RESIDUAL_ADAMW_ABI") = 1;  // masked_residual_adamw_step
    m.attr("GROUPED_RENDER_ABI") = 1;  // 4-samples-per-warp renderer for modes 8/9/10
    m.attr("FUSED_ROW_ADAMW_ABI") = 1;  // sync-free row-local AdamW of every field
    m.def("set_grouped_render", [](bool enabled) { grouped_render_flag() = enabled; },
          "Switch the grouped log-intrinsic renderer on/off (comparison only)");
    m.def("grouped_render", []() { return grouped_render_flag(); });
    m.doc() = "igrid CUDA extension";

    m.def("render_visibility", &render_visibility, "Density-only opacity and dominant sample (cuda)");
    m.def("render_forward", &render_forward, "iGrid forward pass (cuda)");
    m.def(
        "render_orbit_diagnostics",
        &render_orbit_diagnostics,
        "Lean one-pass RGB/opacity/dominant-depth diagnostics (cuda)");
    m.def("render_backward", &render_backward, "iGrid backward pass (cuda)");
    m.def(
        "render_distortion_forward",
        &render_distortion_forward,
        "Density-only mip-NeRF-360 distortion forward pass (cuda)");
    m.def(
        "render_distortion_backward",
        &render_distortion_backward,
        "Density-only mip-NeRF-360 distortion backward pass (cuda)");
    m.def("fused_row_adamw_step", &fused_row_adamw_step_cuda,
          "Sync-free row-local AdamW of residual, log R, log S and density (device row list and hyperparameters)");
    m.def("masked_density_adamw_step", &masked_density_adamw_step_cuda,
          "Fused masked density AdamW with per-row steps");
    m.def("masked_residual_adamw_step", &masked_residual_adamw_step_cuda,
          "Touch-mask residual AdamW with per-row steps (no index list)");
    m.def(
        "sparse_residual_adamw_step",
        &sparse_residual_adamw_step_cuda,
        "Ray-touched row-local sparse residual AdamW step (cuda)");
    m.def(
        "grid_weight_render_forward",
        &grid_weight_render_forward,
        "Grid weight rendering for sparse-grid resampling (cuda)");
    m.def(
        "observed_chroma_cache_forward",
        &observed_chroma_cache_forward,
        "Observed-RGB chroma cache accumulation (cuda)");
    m.def(
        "liv_voxel_priors_forward_backward",
        &liv_voxel_priors_forward_backward,
        "LIV priors (cuda)");
    m.def(
        "voxel_cauchy_forward_backward",
        &voxel_cauchy_forward_backward,
        "Exact direct-gradient global Cauchy density loss (cuda)");
}
