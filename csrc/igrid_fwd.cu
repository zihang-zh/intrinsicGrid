#include <stdint.h>
#include "component_mode.h"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "cuda_utils.cuh"

const int WARP_SIZE = 32;
// const int CUDA_THREADS = 256;
const int CUDA_THREADS = 128;

// SPECIALIZED_MODE is the component mode, selected once by the host launcher: 8 = log-intrinsic without residual,
// 9 = with the RGB residual without DC (24 coefficients), 10 = with DC (27 coefficients).
template <int SPECIALIZED_MODE, bool REFERENCE_GEOMETRY = false, bool DENSITY_ONLY = false,
          bool FUSED_DISTORTION = false>
__global__ void render_forward_warp_kernel(
    const float step_size,
    const float stop_thresh,
    const int32_t n_rays,
    const float near_clip,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,
    const int32_t albedo_interp_mode,

    const int3 gsz_i32,
    const float* __restrict__ origins,
    const float* __restrict__ dirs,
    const float* __restrict__ sh_mult,
    const int32_t* __restrict__ links,

    const float* __restrict__ sigma_data,
    const float* __restrict__ albedo_data,
    const float* __restrict__ shading_data,
    const float* __restrict__ residual_data,

    float* __restrict__ out_rgb,
    float* __restrict__ out_albedo,
    float* __restrict__ out_shading,
    float* __restrict__ out_residual,
    float* __restrict__ out_accumulated_opacity,

    // Optional inference-only orbit diagnostics. Normal training/render paths
    // pass null pointers, so these stores and comparisons stay disabled.
    float* __restrict__ out_dominant_depth,
    float* __restrict__ out_dominant_weight,
    const float* __restrict__ reference_geometry = nullptr,
    float* __restrict__ distortion_stats = nullptr,
    const int32_t distortion_rays = 0
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int ray_id = tid >> 5;
    if (ray_id >= n_rays) {
        return;
    }

    const int lane_id = threadIdx.x & (WARP_SIZE - 1);
    const unsigned int warp_mask = 0xffffffffu;
    const bool lane_has_corner = lane_id < 8;
    static_assert(SPECIALIZED_MODE == 8 || SPECIALIZED_MODE == 9 || SPECIALIZED_MODE == 10, "log-intrinsic modes only");
    constexpr bool HAS_LOG_RESIDUAL = SPECIALIZED_MODE == 9 || SPECIALIZED_MODE == 10;

    float3 o;
    o.x = origins[ray_id * 3];
    o.y = origins[ray_id * 3 + 1];
    o.z = origins[ray_id * 3 + 2];

    float3 d;
    d.x = dirs[ray_id * 3];
    d.y = dirs[ray_id * 3 + 1];
    d.z = dirs[ray_id * 3 + 2];
    // R1's isolated inference audit supplies PyTorch-prepared directions and
    // [delta_scale, t, tmax]. Existing production/training launches pass nullptr.
    float delta_scale;
    if constexpr (REFERENCE_GEOMETRY) {
        delta_scale = reference_geometry[ray_id * 3];
    } else {
        const float dir_norm = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
        delta_scale = 1.0f / dir_norm;
        d.x *= delta_scale;
        d.y *= delta_scale;
        d.z *= delta_scale;
    }

    const float3 invdirs = make_float3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    const float* __restrict__ sh_mult_ray = nullptr;
    if constexpr (!DENSITY_ONLY) sh_mult_ray = sh_mult + ray_id * 9;

    float3 t1, t2, t_t;
    t1.x = (-0.5f - o.x) * invdirs.x;
    t1.y = (-0.5f - o.y) * invdirs.y;
    t1.z = (-0.5f - o.z) * invdirs.z;
    t2.x = ((float)gsz_i32.x - 0.5f - o.x) * invdirs.x;
    t2.y = ((float)gsz_i32.y - 0.5f - o.y) * invdirs.y;
    t2.z = ((float)gsz_i32.z - 0.5f - o.z) * invdirs.z;

    t_t.x = fminf(t1.x, t2.x);
    t_t.y = fminf(t1.y, t2.y);
    t_t.z = fminf(t1.z, t2.z);
    if (d.x == 0.0f) t_t.x = -1e9f;
    if (d.y == 0.0f) t_t.y = -1e9f;
    if (d.z == 0.0f) t_t.z = -1e9f;
    float t = fmaxf(fmaxf(fmaxf(t_t.x, t_t.y), t_t.z), near_clip);

    t_t.x = fmaxf(t1.x, t2.x);
    t_t.y = fmaxf(t1.y, t2.y);
    t_t.z = fmaxf(t1.z, t2.z);
    if (d.x == 0.0f) t_t.x = 1e9f;
    if (d.y == 0.0f) t_t.y = 1e9f;
    if (d.z == 0.0f) t_t.z = 1e9f;
    float tmax = fminf(fminf(t_t.x, t_t.y), t_t.z);
    if constexpr (REFERENCE_GEOMETRY) {
        t = reference_geometry[ray_id * 3 + 1];
        tmax = reference_geometry[ray_id * 3 + 2];
    }

    const bool dist_active = FUSED_DISTORTION && distortion_stats != nullptr && ray_id < distortion_rays;
    const float dist_scale = 1.0f / float(max(gsz_i32.x, max(gsz_i32.y, gsz_i32.z)));
    float dist_loss = 0.0f, dist_weight = 0.0f, dist_weighted_t = 0.0f;
    float log_light_intensity = 0.0f;
    float3 rgb_sum = make_float3(0.0f, 0.0f, 0.0f);
    float3 albedo_sum = make_float3(0.0f, 0.0f, 0.0f);
    float shading_sum = 0.0f;
    float3 residual_sum = make_float3(0.0f, 0.0f, 0.0f);
    float dominant_depth = 0.0f;
    float dominant_weight = 0.0f;

    while (expf(log_light_intensity) >= stop_thresh && t <= tmax) {
        float3 pos;
        pos.x = fminf(
            fmaxf(0.0f, __fadd_rn(o.x, __fmul_rn(t, d.x))),
            (float)gsz_i32.x - 1.0f);
        pos.y = fminf(
            fmaxf(0.0f, __fadd_rn(o.y, __fmul_rn(t, d.y))),
            (float)gsz_i32.y - 1.0f);
        pos.z = fminf(
            fmaxf(0.0f, __fadd_rn(o.z, __fmul_rn(t, d.z))),
            (float)gsz_i32.z - 1.0f);

        int3 v_i32;
        v_i32.x = clamp_i32((int32_t)pos.x, 0, gsz_i32.x - 2);
        v_i32.y = clamp_i32((int32_t)pos.y, 0, gsz_i32.y - 2);
        v_i32.z = clamp_i32((int32_t)pos.z, 0, gsz_i32.z - 2);

        pos.x -= (float)v_i32.x;
        pos.y -= (float)v_i32.y;
        pos.z -= (float)v_i32.z;

        const int32_t idx_lane = lane_has_corner
            ? corner_link(links, v_i32, gsz_i32, lane_id)
            : -1;
        const float w_lane = lane_has_corner
            ? corner_weight(lane_id, pos)
            : 0.0f;

        const float sigma_lane = idx_lane >= 0 ? sigma_data[idx_lane] : 0.0f;
        const float sigma = warp_sum_lanes_0_to_7(
            warp_mask, w_lane * sigma_lane);

        // ReLU(raw_sigma) and its density derivative are exactly zero here.
        // Do not load or differentiate R/S/Re, but retain the march lattice.
        if (sigma <= 0.0f) {
            t += step_size;
            continue;
        }

        if constexpr (DENSITY_ONLY) {
            // Identical density arithmetic and strict tie rule to the full renderer.
            // No R/S/Re reads, SH evaluation, RGB accumulation or component outputs.
            const float log_att = -step_size * relu(sigma) * delta_scale;
            const float accu_alpha = expf(log_light_intensity);
            const float weight = accu_alpha * (1.0f - expf(log_att));
            if (weight > dominant_weight) {
                dominant_weight = weight;
                dominant_depth = t * delta_scale;
            }
            log_light_intensity += log_att;
            t += step_size;
            continue;
        }

        float w_alb_lane = w_lane;
        if (albedo_interp_mode == 0) {
            const float rj_B = warp_sum_lanes_0_to_7(warp_mask, idx_lane >= 0 ? w_lane : 0.0f);
            if (rj_B >= 1e-8f) w_alb_lane = idx_lane >= 0 ? w_lane / rj_B : 0.0f;
        }
        const float3 albedo_lane = load_data_3_channels(albedo_data, idx_lane);
        float3 albedo;
        // log rho uses the selected field-specific lookup too.
        if (albedo_interp_mode == 1) {
            const int32_t nn = (pos.x >= 0.5f ? 4 : 0)
                             + (pos.y >= 0.5f ? 2 : 0)
                             + (pos.z >= 0.5f ? 1 : 0);
            albedo = make_float3(
                __shfl_sync(warp_mask, albedo_lane.x, nn),
                __shfl_sync(warp_mask, albedo_lane.y, nn),
                __shfl_sync(warp_mask, albedo_lane.z, nn));
        } else {
            albedo = warp_sum_lanes_0_to_7_f3(
                warp_mask,
                make_float3(
                    w_alb_lane * albedo_lane.x,
                    w_alb_lane * albedo_lane.y,
                    w_alb_lane * albedo_lane.z));
        }

        const float shading_lane = load_scalar(shading_data, idx_lane);
        float shading = warp_sum_lanes_0_to_7(
            warp_mask, w_lane * shading_lane);

        float3 residual_lane = make_float3(0.0f, 0.0f, 0.0f);
        if constexpr (SPECIALIZED_MODE == 10) {
            residual_lane = load_rgb_sh9(residual_data, idx_lane, sh_mult_ray);
        } else if constexpr (HAS_LOG_RESIDUAL) {
            residual_lane = load_rgb_sh8_no_dc(
                residual_data, idx_lane, sh_mult_ray);
        }
        float3 residual = warp_sum_lanes_0_to_7_f3(
            warp_mask,
            make_float3(
                w_lane * residual_lane.x,
                w_lane * residual_lane.y,
                w_lane * residual_lane.z));

        float3 rgb;
        albedo.x = activate_log_component(albedo.x);
        albedo.y = activate_log_component(albedo.y);
        albedo.z = activate_log_component(albedo.z);
        shading = activate_log_component(shading);
        if constexpr (HAS_LOG_RESIDUAL) {
            residual.x = residual_scale * tanhf(residual.x);
            residual.y = residual_scale * tanhf(residual.y);
            residual.z = residual_scale * tanhf(residual.z);
        } else {
            residual = make_float3(0.0f, 0.0f, 0.0f);
        }
        rgb.x = albedo.x * shading + residual.x;
        rgb.y = albedo.y * shading + residual.y;
        rgb.z = albedo.z * shading + residual.z;

        const float log_att = -step_size * relu(sigma) * delta_scale;
        const float accu_alpha = expf(log_light_intensity);
        const float weight = accu_alpha * (1.0f - expf(log_att));

        if (dist_active) {
            const float nt = t * dist_scale;
            dist_loss += 2.0f * weight * (nt * dist_weight - dist_weighted_t)
                       + weight * weight * (step_size * dist_scale) / 3.0f;
            dist_weight += weight;
            dist_weighted_t += weight * nt;
        }
        if (out_dominant_weight != nullptr && weight > dominant_weight) {
            dominant_weight = weight;
            dominant_depth = t * delta_scale;
        }

        rgb_sum.x += rgb.x * weight;
        rgb_sum.y += rgb.y * weight;
        rgb_sum.z += rgb.z * weight;
        if (out_albedo != nullptr) {
            albedo_sum.x += albedo.x * weight;
            albedo_sum.y += albedo.y * weight;
            albedo_sum.z += albedo.z * weight;
        }
        if (out_shading != nullptr) {
            shading_sum += shading * weight;
        }
        if (out_residual != nullptr) {
            residual_sum.x += residual.x * weight;
            residual_sum.y += residual.y * weight;
            residual_sum.z += residual.z * weight;
        }

        log_light_intensity += log_att;
        t += step_size;
    }

    if (lane_id == 0) {
        if (dist_active) {
            distortion_stats[ray_id * 3] = dist_loss;
            distortion_stats[ray_id * 3 + 1] = dist_weight;
            distortion_stats[ray_id * 3 + 2] = dist_weighted_t;
        }
        const float remaining_trans = expf(log_light_intensity);
        if constexpr (!DENSITY_ONLY) {
            if (bkgd_brightness > 0.0f) {
                rgb_sum.x += bkgd_brightness * remaining_trans;
                rgb_sum.y += bkgd_brightness * remaining_trans;
                rgb_sum.z += bkgd_brightness * remaining_trans;
            }

            out_rgb[ray_id * 3] = rgb_sum.x;
            out_rgb[ray_id * 3 + 1] = rgb_sum.y;
            out_rgb[ray_id * 3 + 2] = rgb_sum.z;
            if (out_albedo != nullptr) {
                out_albedo[ray_id * 3] = albedo_sum.x;
                out_albedo[ray_id * 3 + 1] = albedo_sum.y;
                out_albedo[ray_id * 3 + 2] = albedo_sum.z;
            }
            if (out_shading != nullptr) {
                out_shading[ray_id] = shading_sum;
            }
            if (out_residual != nullptr) {
                out_residual[ray_id * 3] = residual_sum.x;
                out_residual[ray_id * 3 + 1] = residual_sum.y;
                out_residual[ray_id * 3 + 2] = residual_sum.z;
            }
        }
        out_accumulated_opacity[ray_id] = 1.0f - remaining_trans;
        if (out_dominant_depth != nullptr) {
            out_dominant_depth[ray_id] = dominant_depth;
        }
        if (out_dominant_weight != nullptr) {
            out_dominant_weight[ray_id] = dominant_weight;
        }
    }
}

// log-intrinsic training renderer (modes 8/9/10) that marches 4 samples per warp
// (lanes 8g..8g+7 = trilinear corners of sample g) instead of one sample with 24 idle lanes. Per-sample arithmetic,
// the march lattice (t advanced by repeated addition) and the serial front-to-back accumulation (transmittance,
// colour sums, distortion statistics, termination test before each sample) are identical to
// render_forward_warp_kernel, so outputs are bitwise equal; samples past termination are computed but discarded.
#ifndef IGRID_GROUPED_MIN_BLOCKS
#define IGRID_GROUPED_MIN_BLOCKS 8  // <= 64 registers, 2x occupancy (fwd -15%, bwd -34% on Lego 512)
#endif
template <int SPECIALIZED_MODE, bool FUSED_DISTORTION>
__global__ void __launch_bounds__(128, IGRID_GROUPED_MIN_BLOCKS) render_forward_grouped_kernel(
    const float step_size, const float stop_thresh, const int32_t n_rays, const float near_clip,
    const float bkgd_brightness, const float residual_scale, const int32_t albedo_interp_mode, const int3 gsz_i32,
    const float* __restrict__ origins, const float* __restrict__ dirs, const float* __restrict__ sh_mult,
    const int32_t* __restrict__ links, const float* __restrict__ sigma_data, const float* __restrict__ albedo_data,
    const float* __restrict__ shading_data, const float* __restrict__ residual_data,
    float* __restrict__ out_rgb, float* __restrict__ out_albedo, float* __restrict__ out_shading,
    float* __restrict__ out_residual, float* __restrict__ out_accumulated_opacity,
    float* __restrict__ distortion_stats, const int32_t distortion_rays
) {
    static_assert(SPECIALIZED_MODE == 8 || SPECIALIZED_MODE == 9 || SPECIALIZED_MODE == 10, "log-intrinsic modes only");
    constexpr bool HAS_LOG_RESIDUAL = SPECIALIZED_MODE == 9 || SPECIALIZED_MODE == 10;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int ray_id = tid >> 5;
    if (ray_id >= n_rays) return;
    const int lane_id = threadIdx.x & (WARP_SIZE - 1);
    const int group = lane_id >> 3;
    const int corner = lane_id & 7;
    const int base = group << 3;

    float3 o = make_float3(origins[ray_id * 3], origins[ray_id * 3 + 1], origins[ray_id * 3 + 2]);
    float3 d = make_float3(dirs[ray_id * 3], dirs[ray_id * 3 + 1], dirs[ray_id * 3 + 2]);
    const float dir_norm = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    const float delta_scale = 1.0f / dir_norm;
    d.x *= delta_scale;
    d.y *= delta_scale;
    d.z *= delta_scale;
    const float3 invdirs = make_float3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    const float* __restrict__ sh_mult_ray = sh_mult + ray_id * 9;

    float3 t1, t2, t_t;
    t1.x = (-0.5f - o.x) * invdirs.x;
    t1.y = (-0.5f - o.y) * invdirs.y;
    t1.z = (-0.5f - o.z) * invdirs.z;
    t2.x = ((float)gsz_i32.x - 0.5f - o.x) * invdirs.x;
    t2.y = ((float)gsz_i32.y - 0.5f - o.y) * invdirs.y;
    t2.z = ((float)gsz_i32.z - 0.5f - o.z) * invdirs.z;
    t_t.x = fminf(t1.x, t2.x);
    t_t.y = fminf(t1.y, t2.y);
    t_t.z = fminf(t1.z, t2.z);
    if (d.x == 0.0f) t_t.x = -1e9f;
    if (d.y == 0.0f) t_t.y = -1e9f;
    if (d.z == 0.0f) t_t.z = -1e9f;
    float t = fmaxf(fmaxf(fmaxf(t_t.x, t_t.y), t_t.z), near_clip);
    t_t.x = fmaxf(t1.x, t2.x);
    t_t.y = fmaxf(t1.y, t2.y);
    t_t.z = fmaxf(t1.z, t2.z);
    if (d.x == 0.0f) t_t.x = 1e9f;
    if (d.y == 0.0f) t_t.y = 1e9f;
    if (d.z == 0.0f) t_t.z = 1e9f;
    const float tmax = fminf(fminf(t_t.x, t_t.y), t_t.z);

    const bool dist_active = FUSED_DISTORTION && distortion_stats != nullptr && ray_id < distortion_rays;
    const float dist_scale = 1.0f / float(max(gsz_i32.x, max(gsz_i32.y, gsz_i32.z)));
    float dist_loss = 0.0f, dist_weight = 0.0f, dist_weighted_t = 0.0f;
    float log_light_intensity = 0.0f;
    float3 rgb_sum = make_float3(0.0f, 0.0f, 0.0f);
    float3 albedo_sum = make_float3(0.0f, 0.0f, 0.0f);
    float shading_sum = 0.0f;
    float3 residual_sum = make_float3(0.0f, 0.0f, 0.0f);

    bool alive = expf(log_light_intensity) >= stop_thresh && t <= tmax;
    while (alive) {
        float t_g = t;
        for (int k = 0; k < group; ++k) t_g += step_size;
        float3 pos;
        pos.x = fminf(fmaxf(0.0f, __fadd_rn(o.x, __fmul_rn(t_g, d.x))), (float)gsz_i32.x - 1.0f);
        pos.y = fminf(fmaxf(0.0f, __fadd_rn(o.y, __fmul_rn(t_g, d.y))), (float)gsz_i32.y - 1.0f);
        pos.z = fminf(fmaxf(0.0f, __fadd_rn(o.z, __fmul_rn(t_g, d.z))), (float)gsz_i32.z - 1.0f);
        int3 v_i32;
        v_i32.x = clamp_i32((int32_t)pos.x, 0, gsz_i32.x - 2);
        v_i32.y = clamp_i32((int32_t)pos.y, 0, gsz_i32.y - 2);
        v_i32.z = clamp_i32((int32_t)pos.z, 0, gsz_i32.z - 2);
        pos.x -= (float)v_i32.x;
        pos.y -= (float)v_i32.y;
        pos.z -= (float)v_i32.z;
        const bool in_range = t_g <= tmax;  // samples past tmax are never accumulated; skip their loads
        const int32_t idx_lane = in_range ? corner_link(links, v_i32, gsz_i32, corner) : -1;
        const float w_lane = corner_weight(corner, pos);
        const float sigma_lane = idx_lane >= 0 ? sigma_data[idx_lane] : 0.0f;
        const float sigma = group_sum_8(w_lane * sigma_lane, base);

        float3 albedo = make_float3(0.0f, 0.0f, 0.0f), residual = make_float3(0.0f, 0.0f, 0.0f), rgb;
        float shading = 0.0f;
        const bool any_positive = __any_sync(0xffffffffu, sigma > 0.0f);
        if (any_positive) {
            const int32_t idx_c = sigma > 0.0f ? idx_lane : -1;
            float w_alb_lane = w_lane;
            if (albedo_interp_mode == 0) {
                const float rj_B = group_sum_8(idx_c >= 0 ? w_lane : 0.0f, base);
                if (rj_B >= 1e-8f) w_alb_lane = idx_c >= 0 ? w_lane / rj_B : 0.0f;
            }
            const float3 albedo_lane = load_data_3_channels(albedo_data, idx_c);
            if (albedo_interp_mode == 1) {
                const int32_t nn = (pos.x >= 0.5f ? 4 : 0) + (pos.y >= 0.5f ? 2 : 0) + (pos.z >= 0.5f ? 1 : 0);
                albedo = shfl_f3(albedo_lane, base + nn);
            } else {
                albedo = group_sum_8_f3(make_float3(w_alb_lane * albedo_lane.x, w_alb_lane * albedo_lane.y,
                                                    w_alb_lane * albedo_lane.z), base);
            }
            shading = group_sum_8(w_lane * load_scalar(shading_data, idx_c), base);
            float3 residual_lane = make_float3(0.0f, 0.0f, 0.0f);
            if constexpr (SPECIALIZED_MODE == 10) {
                residual_lane = load_rgb_sh9(residual_data, idx_c, sh_mult_ray);
            } else if constexpr (HAS_LOG_RESIDUAL) {
                residual_lane = load_rgb_sh8_no_dc(residual_data, idx_c, sh_mult_ray);
            }
            residual = group_sum_8_f3(make_float3(w_lane * residual_lane.x, w_lane * residual_lane.y,
                                                  w_lane * residual_lane.z), base);
            albedo.x = activate_log_component(albedo.x);
            albedo.y = activate_log_component(albedo.y);
            albedo.z = activate_log_component(albedo.z);
            shading = activate_log_component(shading);
            if constexpr (HAS_LOG_RESIDUAL) {
                residual.x = residual_scale * tanhf(residual.x);
                residual.y = residual_scale * tanhf(residual.y);
                residual.z = residual_scale * tanhf(residual.z);
            } else {
                residual = make_float3(0.0f, 0.0f, 0.0f);
            }
        }
        rgb.x = albedo.x * shading + residual.x;
        rgb.y = albedo.y * shading + residual.y;
        rgb.z = albedo.z * shading + residual.z;

        // serial front-to-back accumulation in the original sample order
        for (int g = 0; g < 4; ++g) {
            if (!(expf(log_light_intensity) >= stop_thresh && t <= tmax)) {
                alive = false;
                break;
            }
            const float sg = __shfl_sync(0xffffffffu, sigma, g << 3);
            if (sg > 0.0f) {
                const float3 rgb_g = shfl_f3(rgb, g << 3);
                const float3 albedo_g = shfl_f3(albedo, g << 3);
                const float shading_g = __shfl_sync(0xffffffffu, shading, g << 3);
                const float3 residual_g = shfl_f3(residual, g << 3);
                const float log_att = -step_size * relu(sg) * delta_scale;
                const float accu_alpha = expf(log_light_intensity);
                const float weight = accu_alpha * (1.0f - expf(log_att));
                if (dist_active) {
                    const float nt = t * dist_scale;
                    dist_loss += 2.0f * weight * (nt * dist_weight - dist_weighted_t)
                               + weight * weight * (step_size * dist_scale) / 3.0f;
                    dist_weight += weight;
                    dist_weighted_t += weight * nt;
                }
                rgb_sum.x += rgb_g.x * weight;
                rgb_sum.y += rgb_g.y * weight;
                rgb_sum.z += rgb_g.z * weight;
                albedo_sum.x += albedo_g.x * weight;
                albedo_sum.y += albedo_g.y * weight;
                albedo_sum.z += albedo_g.z * weight;
                shading_sum += shading_g * weight;
                residual_sum.x += residual_g.x * weight;
                residual_sum.y += residual_g.y * weight;
                residual_sum.z += residual_g.z * weight;
                log_light_intensity += log_att;
            }
            t += step_size;
        }
    }

    if (lane_id == 0) {
        if (dist_active) {
            distortion_stats[ray_id * 3] = dist_loss;
            distortion_stats[ray_id * 3 + 1] = dist_weight;
            distortion_stats[ray_id * 3 + 2] = dist_weighted_t;
        }
        const float remaining_trans = expf(log_light_intensity);
        if (bkgd_brightness > 0.0f) {
            rgb_sum.x += bkgd_brightness * remaining_trans;
            rgb_sum.y += bkgd_brightness * remaining_trans;
            rgb_sum.z += bkgd_brightness * remaining_trans;
        }
        out_rgb[ray_id * 3] = rgb_sum.x;
        out_rgb[ray_id * 3 + 1] = rgb_sum.y;
        out_rgb[ray_id * 3 + 2] = rgb_sum.z;
        out_albedo[ray_id * 3] = albedo_sum.x;
        out_albedo[ray_id * 3 + 1] = albedo_sum.y;
        out_albedo[ray_id * 3 + 2] = albedo_sum.z;
        out_shading[ray_id] = shading_sum;
        out_residual[ray_id * 3] = residual_sum.x;
        out_residual[ray_id * 3 + 1] = residual_sum.y;
        out_residual[ray_id * 3 + 2] = residual_sum.z;
        out_accumulated_opacity[ray_id] = 1.0f - remaining_trans;
    }
}

// cpp launcher
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> render_forward_cuda(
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
){
    const int32_t n_rays = origins.size(0);

    c10::cuda::CUDAGuard device_guard(origins.device());
    const int3 gsz_i32 = make_int3(
        static_cast<int>(links.size(0)),
        static_cast<int>(links.size(1)),
        static_cast<int>(links.size(2)));
    torch::Tensor out_rgb = torch::zeros({n_rays, 3}, origins.options());
    torch::Tensor out_albedo = torch::zeros({n_rays, 3}, origins.options());
    torch::Tensor out_shading = torch::zeros({n_rays, 1}, origins.options());
    torch::Tensor out_residual = torch::zeros({n_rays, 3}, origins.options());
    torch::Tensor out_accumulated_opacity = torch::zeros({n_rays, 1}, origins.options());

    if (n_rays == 0) {
        return std::make_tuple(
            out_rgb, out_albedo, out_shading, out_residual,
            out_accumulated_opacity
        );
    }

    const int threads = CUDA_THREADS;
    const int blocks = (n_rays * WARP_SIZE + threads - 1) / threads;
    if (grouped_render_enabled()) {
        const bool fused = distortion_stats.numel() > 0;
#define IGRID_GROUPED_FORWARD(MODE, FUSED)                                                                         \
        render_forward_grouped_kernel<MODE, FUSED><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(        \
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness, residual_scale, albedo_interp_mode, gsz_i32,  \
            origins.data_ptr<float>(), dirs.data_ptr<float>(), sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(), \
            sigma_data.data_ptr<float>(), albedo_data.data_ptr<float>(), shading_data.data_ptr<float>(),              \
            MODE == 8 ? nullptr : residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),                         \
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(), out_residual.data_ptr<float>(),              \
            out_accumulated_opacity.data_ptr<float>(), fused ? distortion_stats.data_ptr<float>() : nullptr,          \
            fused ? static_cast<int32_t>(distortion_stats.size(0)) : 0)
        if (component_mode == MODE_LOG_INTRINSIC) { if (fused) IGRID_GROUPED_FORWARD(8, true); else IGRID_GROUPED_FORWARD(8, false); }
        else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL) { if (fused) IGRID_GROUPED_FORWARD(9, true); else IGRID_GROUPED_FORWARD(9, false); }
        else { if (fused) IGRID_GROUPED_FORWARD(10, true); else IGRID_GROUPED_FORWARD(10, false); }
#undef IGRID_GROUPED_FORWARD
    } else if (component_mode == MODE_LOG_INTRINSIC && distortion_stats.numel()) {
        render_forward_warp_kernel<8, false, false, true><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), shading_data.data_ptr<float>(),
            nullptr, out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_accumulated_opacity.data_ptr<float>(),
            nullptr, nullptr, nullptr,
            distortion_stats.numel() ? distortion_stats.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? distortion_stats.size(0) : 0);
    } else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL && distortion_stats.numel()) {
        render_forward_warp_kernel<9, false, false, true><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), shading_data.data_ptr<float>(),
            residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_accumulated_opacity.data_ptr<float>(),
            nullptr, nullptr, nullptr,
            distortion_stats.numel() ? distortion_stats.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? distortion_stats.size(0) : 0);
    } else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC && distortion_stats.numel()) {
        render_forward_warp_kernel<10, false, false, true><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), shading_data.data_ptr<float>(),
            residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_accumulated_opacity.data_ptr<float>(),
            nullptr, nullptr, nullptr,
            distortion_stats.numel() ? distortion_stats.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? distortion_stats.size(0) : 0);
    } else if (component_mode == MODE_LOG_INTRINSIC) {
        render_forward_warp_kernel<8><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), shading_data.data_ptr<float>(),
            nullptr, out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_accumulated_opacity.data_ptr<float>(),
            nullptr, nullptr);
    } else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL) {
        render_forward_warp_kernel<9><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), shading_data.data_ptr<float>(),
            residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_accumulated_opacity.data_ptr<float>(),
            nullptr, nullptr);
    } else {
        render_forward_warp_kernel<10><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), shading_data.data_ptr<float>(),
            residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_accumulated_opacity.data_ptr<float>(),
            nullptr, nullptr);
    }

    // check for errors
    AT_CUDA_CHECK(cudaGetLastError());

    return std::make_tuple(
        out_rgb, out_albedo, out_shading, out_residual,
        out_accumulated_opacity
    );
}


// Density-only visibility uses the maintained warp march, with color compiled out.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
render_visibility_cuda(
    const float step_size, const float stop_thresh, const float near_clip,
    torch::Tensor& origins, torch::Tensor& dirs,
    torch::Tensor& links, torch::Tensor& sigma_data
) {
    c10::cuda::CUDAGuard device_guard(origins.device());
    const int32_t n_rays = origins.size(0);
    const int3 gsz = make_int3(links.size(0), links.size(1), links.size(2));
    auto opacity = torch::zeros({n_rays, 1}, origins.options());
    auto depth = torch::zeros({n_rays, 1}, origins.options());
    auto weight = torch::zeros({n_rays, 1}, origins.options());
    if (n_rays > 0) {
        const int blocks = (n_rays * WARP_SIZE + CUDA_THREADS - 1) / CUDA_THREADS;
        render_forward_warp_kernel<8, false, true><<<
            blocks, CUDA_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, 0.0f, 8, 1.0f, 1.0f, 0,
            gsz, origins.data_ptr<float>(), dirs.data_ptr<float>(), nullptr,
            links.data_ptr<int32_t>(), sigma_data.data_ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            opacity.data_ptr<float>(), depth.data_ptr<float>(), weight.data_ptr<float>());
        AT_CUDA_CHECK(cudaGetLastError());
    }
    return std::make_tuple(opacity, depth, weight);
}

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
) {
    const int32_t n_rays = origins.size(0);
    c10::cuda::CUDAGuard device_guard(origins.device());
    const int3 gsz_i32 = make_int3(
        static_cast<int>(links.size(0)),
        static_cast<int>(links.size(1)),
        static_cast<int>(links.size(2)));
    torch::Tensor out_rgb = torch::zeros({n_rays, 3}, origins.options());
    torch::Tensor out_opacity = torch::zeros({n_rays, 1}, origins.options());
    torch::Tensor out_dominant_depth = torch::zeros({n_rays, 1}, origins.options());
    torch::Tensor out_dominant_weight = torch::zeros({n_rays, 1}, origins.options());

    if (n_rays == 0) {
        return std::make_tuple(
            out_rgb, out_opacity, out_dominant_depth, out_dominant_weight);
    }

    const int threads = CUDA_THREADS;
    const int blocks = (n_rays * WARP_SIZE + threads - 1) / threads;
    if (component_mode == MODE_LOG_INTRINSIC) {
        render_forward_warp_kernel<8><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale, albedo_interp_mode,
            gsz_i32, origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(), albedo_data.data_ptr<float>(),
            shading_data.data_ptr<float>(), nullptr, out_rgb.data_ptr<float>(),
            nullptr, nullptr, nullptr, out_opacity.data_ptr<float>(),
            out_dominant_depth.data_ptr<float>(),
            out_dominant_weight.data_ptr<float>());
    } else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL) {
        render_forward_warp_kernel<9><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale, albedo_interp_mode,
            gsz_i32, origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(), albedo_data.data_ptr<float>(),
            shading_data.data_ptr<float>(), residual_data.data_ptr<float>(),
            out_rgb.data_ptr<float>(), nullptr, nullptr, nullptr,
            out_opacity.data_ptr<float>(), out_dominant_depth.data_ptr<float>(),
            out_dominant_weight.data_ptr<float>());    } else {
        render_forward_warp_kernel<10><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale, albedo_interp_mode,
            gsz_i32, origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(), albedo_data.data_ptr<float>(),
            shading_data.data_ptr<float>(), residual_data.data_ptr<float>(),
            out_rgb.data_ptr<float>(), nullptr, nullptr, nullptr,
            out_opacity.data_ptr<float>(), out_dominant_depth.data_ptr<float>(),
            out_dominant_weight.data_ptr<float>());
    }
    AT_CUDA_CHECK(cudaGetLastError());
    return std::make_tuple(
        out_rgb, out_opacity, out_dominant_depth, out_dominant_weight);
}



__global__ void render_distortion_forward_kernel(
    const float step_size,
    const float stop_thresh,
    const int32_t n_rays,
    const float near_clip,
    const float distance_scale,
    const int3 gsz,
    const float* __restrict__ origins,
    const float* __restrict__ dirs,
    const int32_t* __restrict__ links,
    const float* __restrict__ sigma_data,
    float* __restrict__ out_distortion,
    float* __restrict__ out_weight_sum,
    float* __restrict__ out_weighted_t
) {
    const int ray_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_id >= n_rays) return;

    const float3 o = make_float3(
        origins[ray_id * 3],
        origins[ray_id * 3 + 1],
        origins[ray_id * 3 + 2]);
    float3 d = make_float3(
        dirs[ray_id * 3],
        dirs[ray_id * 3 + 1],
        dirs[ray_id * 3 + 2]);
    const float dir_norm = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    const float delta_scale = 1.0f / dir_norm;
    d.x *= delta_scale;
    d.y *= delta_scale;
    d.z *= delta_scale;
    const float3 invdirs = make_float3(
        1.0f / d.x, 1.0f / d.y, 1.0f / d.z);

    float3 t1, t2, t_t;
    t1.x = (-0.5f - o.x) * invdirs.x;
    t1.y = (-0.5f - o.y) * invdirs.y;
    t1.z = (-0.5f - o.z) * invdirs.z;
    t2.x = ((float)gsz.x - 0.5f - o.x) * invdirs.x;
    t2.y = ((float)gsz.y - 0.5f - o.y) * invdirs.y;
    t2.z = ((float)gsz.z - 0.5f - o.z) * invdirs.z;
    t_t.x = fminf(t1.x, t2.x);
    t_t.y = fminf(t1.y, t2.y);
    t_t.z = fminf(t1.z, t2.z);
    if (d.x == 0.0f) t_t.x = -1e9f;
    if (d.y == 0.0f) t_t.y = -1e9f;
    if (d.z == 0.0f) t_t.z = -1e9f;
    float t = fmaxf(fmaxf(fmaxf(t_t.x, t_t.y), t_t.z), near_clip);
    t_t.x = fmaxf(t1.x, t2.x);
    t_t.y = fmaxf(t1.y, t2.y);
    t_t.z = fmaxf(t1.z, t2.z);
    if (d.x == 0.0f) t_t.x = 1e9f;
    if (d.y == 0.0f) t_t.y = 1e9f;
    if (d.z == 0.0f) t_t.z = 1e9f;
    const float tmax = fminf(fminf(t_t.x, t_t.y), t_t.z);

    float log_transmittance = 0.0f;
    float prefix_weight = 0.0f;
    float prefix_weighted_t = 0.0f;
    float distortion = 0.0f;
    const float normalized_interval = step_size * distance_scale;

    while (expf(log_transmittance) >= stop_thresh && t <= tmax) {
        float3 pos;
        pos.x = fminf(
            fmaxf(0.0f, __fadd_rn(o.x, __fmul_rn(t, d.x))),
            (float)gsz.x - 1.0f);
        pos.y = fminf(
            fmaxf(0.0f, __fadd_rn(o.y, __fmul_rn(t, d.y))),
            (float)gsz.y - 1.0f);
        pos.z = fminf(
            fmaxf(0.0f, __fadd_rn(o.z, __fmul_rn(t, d.z))),
            (float)gsz.z - 1.0f);
        const int3 voxel = make_int3(
            clamp_i32((int32_t)pos.x, 0, gsz.x - 2),
            clamp_i32((int32_t)pos.y, 0, gsz.y - 2),
            clamp_i32((int32_t)pos.z, 0, gsz.z - 2));
        pos.x -= (float)voxel.x;
        pos.y -= (float)voxel.y;
        pos.z -= (float)voxel.z;

        const float w[8] = {
            (1.0f - pos.x) * (1.0f - pos.y) * (1.0f - pos.z),
            (1.0f - pos.x) * (1.0f - pos.y) * pos.z,
            (1.0f - pos.x) * pos.y * (1.0f - pos.z),
            (1.0f - pos.x) * pos.y * pos.z,
            pos.x * (1.0f - pos.y) * (1.0f - pos.z),
            pos.x * (1.0f - pos.y) * pos.z,
            pos.x * pos.y * (1.0f - pos.z),
            pos.x * pos.y * pos.z,
        };
        const int32_t base =
            (voxel.x * gsz.y + voxel.y) * gsz.z + voxel.z;
        const int32_t stride_x = gsz.y * gsz.z;
        const int32_t idx[8] = {
            links[base],
            links[base + 1],
            links[base + gsz.z],
            links[base + gsz.z + 1],
            links[base + stride_x],
            links[base + stride_x + 1],
            links[base + stride_x + gsz.z],
            links[base + stride_x + gsz.z + 1],
        };
        float raw_sigma = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            raw_sigma += w[i] * (
                idx[i] >= 0 ? sigma_data[idx[i]] : 0.0f);
        }
        const float optical_depth =
            step_size * relu(raw_sigma) * delta_scale;
        const float weight = expf(log_transmittance) * (
            1.0f - expf(-optical_depth));
        const float normalized_t = t * distance_scale;
        distortion += 2.0f * weight * (
            normalized_t * prefix_weight - prefix_weighted_t)
            + weight * weight * normalized_interval / 3.0f;
        prefix_weight += weight;
        prefix_weighted_t += weight * normalized_t;
        log_transmittance -= optical_depth;
        t += step_size;
    }

    out_distortion[ray_id] = distortion;
    out_weight_sum[ray_id] = prefix_weight;
    out_weighted_t[ray_id] = prefix_weighted_t;
}


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
render_distortion_forward_cuda(
    const float step_size,
    const float stop_thresh,
    const float near_clip,
    torch::Tensor& origins,
    torch::Tensor& dirs,
    torch::Tensor& links,
    torch::Tensor& sigma_data
) {
    const int32_t n_rays = origins.size(0);
    c10::cuda::CUDAGuard device_guard(origins.device());
    const int3 gsz = make_int3(
        static_cast<int>(links.size(0)),
        static_cast<int>(links.size(1)),
        static_cast<int>(links.size(2)));
    const int grid_extent = gsz.x > gsz.y
        ? (gsz.x > gsz.z ? gsz.x : gsz.z)
        : (gsz.y > gsz.z ? gsz.y : gsz.z);
    const float distance_scale = 1.0f / (float)grid_extent;
    torch::Tensor out_distortion =
        torch::zeros({n_rays}, origins.options());
    torch::Tensor out_weight_sum =
        torch::zeros({n_rays}, origins.options());
    torch::Tensor out_weighted_t =
        torch::zeros({n_rays}, origins.options());
    if (n_rays == 0) {
        return std::make_tuple(
            out_distortion, out_weight_sum, out_weighted_t);
    }

    const int threads = CUDA_THREADS;
    const int blocks = (n_rays + threads - 1) / threads;
    render_distortion_forward_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        step_size,
        stop_thresh,
        n_rays,
        near_clip,
        distance_scale,
        gsz,
        origins.data_ptr<float>(),
        dirs.data_ptr<float>(),
        links.data_ptr<int32_t>(),
        sigma_data.data_ptr<float>(),
        out_distortion.data_ptr<float>(),
        out_weight_sum.data_ptr<float>(),
        out_weighted_t.data_ptr<float>());
    AT_CUDA_CHECK(cudaGetLastError());
    return std::make_tuple(
        out_distortion, out_weight_sum, out_weighted_t);
}
