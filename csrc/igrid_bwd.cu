#include <torch/extension.h>
#include "component_mode.h"
#include <stdint.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "cuda_utils.cuh"

const int WARP_SIZE = 32;
// const int CUDA_THREADS = 256;
const int CUDA_THREADS = 128;

// SPECIALIZED_MODE is the component mode, selected once by the host launcher (8, 9 or 10, see igrid_fwd.cu).
template <int SPECIALIZED_MODE, bool FUSED_DISTORTION = false>
__global__ void render_backward_warp_kernel(
    const float step_size,
    const float stop_thresh,
    const int32_t n_rays,
    const float near_clip,
    const float bkgd_brightness,
    const int32_t component_mode,
    const float residual_scale,
    const float shading_scale,
    const int32_t albedo_interp_mode,
    const bool compute_density_grad,
    const bool detach_component_density,

    const int3 gsz_i32,
    const float* __restrict__ origins,
    const float* __restrict__ dirs,
    const float* __restrict__ sh_mult,
    const int32_t* __restrict__ links,

    const float* __restrict__ sigma_data,
    const float* __restrict__ albedo_data,
    const float* __restrict__ sh_data,
    const float* __restrict__ residual_data,

    const float* __restrict__ out_rgb,
    const float* __restrict__ out_albedo,
    const float* __restrict__ out_shading,
    const float* __restrict__ out_residual,
    const float* __restrict__ out_opacity,

    const float* __restrict__ grad_rgb,
    const float* __restrict__ grad_albedo,
    const float* __restrict__ grad_shading,
    const float* __restrict__ grad_residual,
    const float* __restrict__ grad_opacity,

    const bool mark_density_touch,
    bool* __restrict__ density_touch_mask,
    float* __restrict__ out_grad_sigma,
    float* __restrict__ out_grad_albedo,
    float* __restrict__ out_grad_shading,
    float* __restrict__ out_grad_residual,
    const float* __restrict__ distortion_stats = nullptr,
    const float* __restrict__ grad_distortion = nullptr,
    const int32_t distortion_rays = 0,
    // bit 0 write albedo grad, bit 1 write shading grad, bit 2 write residual grad,
    // bit 3 RGB loss contributes to the albedo grad (all on = 15 = original behaviour)
    const int32_t grad_flags = 15
) {
    const bool write_albedo_grad = (grad_flags & 1) != 0;
    const bool write_shading_grad = (grad_flags & 2) != 0;
    const bool write_residual_grad = (grad_flags & 4) != 0;
    const float rgb_to_albedo = (grad_flags & 8) != 0 ? 1.0f : 0.0f;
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
    (void)bkgd_brightness;

    float3 o = make_float3(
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

    const float3 invdirs = make_float3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    const float* __restrict__ sh_mult_ray = sh_mult + ray_id * 9;

    const float3 g_rgb = make_float3(
        grad_rgb[ray_id * 3],
        grad_rgb[ray_id * 3 + 1],
        grad_rgb[ray_id * 3 + 2]);
    const float3 g_alb = make_float3(
        grad_albedo[ray_id * 3],
        grad_albedo[ray_id * 3 + 1],
        grad_albedo[ray_id * 3 + 2]);
    const float g_sha = grad_shading[ray_id];
    const float3 g_res = make_float3(
        grad_residual[ray_id * 3],
        grad_residual[ray_id * 3 + 1],
        grad_residual[ray_id * 3 + 2]);
    const float g_opa = grad_opacity[ray_id];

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

    float accum = 0.0f;
    if (compute_density_grad) {
        accum = g_rgb.x * out_rgb[ray_id * 3]
              + g_rgb.y * out_rgb[ray_id * 3 + 1]
              + g_rgb.z * out_rgb[ray_id * 3 + 2]
              + g_opa * out_opacity[ray_id];
        if (!detach_component_density) {
            accum += g_alb.x * out_albedo[ray_id * 3]
                   + g_alb.y * out_albedo[ray_id * 3 + 1]
                   + g_alb.z * out_albedo[ray_id * 3 + 2]
                   + g_sha * out_shading[ray_id]
                   + g_res.x * out_residual[ray_id * 3]
                   + g_res.y * out_residual[ray_id * 3 + 1]
                   + g_res.z * out_residual[ray_id * 3 + 2];
        }
    }

    const bool dist_active = FUSED_DISTORTION && compute_density_grad && distortion_stats != nullptr
        && ray_id < distortion_rays;
    const float dist_upstream = dist_active ? grad_distortion[ray_id] : 0.0f;
    const float dist_total_weight = dist_active ? distortion_stats[ray_id * 3 + 1] : 0.0f;
    const float dist_total_t = dist_active ? distortion_stats[ray_id * 3 + 2] : 0.0f;
    float dist_remaining = dist_active ? 2.0f * dist_upstream * distortion_stats[ray_id * 3] : 0.0f;
    const float dist_scale = 1.0f / float(max(gsz_i32.x, max(gsz_i32.y, gsz_i32.z)));
    float dist_prefix_weight = 0.0f, dist_prefix_t = 0.0f;
    float log_light_intensity = 0.0f;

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
        if (mark_density_touch && lane_has_corner && idx_lane >= 0) {
            density_touch_mask[idx_lane] = true;
        }
        const float w_lane = lane_has_corner
            ? corner_weight(lane_id, pos)
            : 0.0f;
        int32_t nn = 0;
        float w_alb_lane = w_lane;
        // Match forward NN lookup for both log modes, including residual-free
        // training before promotion. Sigma/ell/residual retain w_lane.
        nn = (pos.x >= 0.5f ? 4 : 0)
           + (pos.y >= 0.5f ? 2 : 0)
           + (pos.z >= 0.5f ? 1 : 0);
        w_alb_lane = albedo_interp_mode == 1
            ? ((lane_id == nn) ? 1.0f : 0.0f)
            : w_lane;

        if (albedo_interp_mode == 0) {
            const float rj_B = warp_sum_lanes_0_to_7(warp_mask, idx_lane >= 0 ? w_lane : 0.0f);
            if (rj_B >= 1e-8f) w_alb_lane = idx_lane >= 0 ? w_lane / rj_B : 0.0f;
        }
        const float sig_lane = idx_lane >= 0 ? sigma_data[idx_lane] : 0.0f;
        const float raw_sig = warp_sum_lanes_0_to_7(
            warp_mask, w_lane * sig_lane);

        // Touch rows were recorded above. ReLU(raw_sig) and its density
        // derivative are zero, so R/S/Re loads and every gradient atomic are
        // exact no-ops for this sample.
        if (raw_sig <= 0.0f) {
            t += step_size;
            continue;
        }

        const float3 alb_lane = load_data_3_channels(albedo_data, idx_lane);
        const float3 raw_alb = warp_sum_lanes_0_to_7_f3(
            warp_mask,
            make_float3(
                w_alb_lane * alb_lane.x,
                w_alb_lane * alb_lane.y,
                w_alb_lane * alb_lane.z));

        const float s_lane = load_scalar(sh_data, idx_lane);
        const float raw_sha = warp_sum_lanes_0_to_7(
            warp_mask, w_lane * s_lane);

        float3 res_lane = make_float3(0.0f, 0.0f, 0.0f);
        if constexpr (SPECIALIZED_MODE == 10) {
            res_lane = load_rgb_sh9(residual_data, idx_lane, sh_mult_ray);
        } else if constexpr (HAS_LOG_RESIDUAL) {
            res_lane = load_rgb_sh8_no_dc(
                residual_data, idx_lane, sh_mult_ray);
        }
        const float3 raw_res = warp_sum_lanes_0_to_7_f3(
            warp_mask,
            make_float3(
                w_lane * res_lane.x,
                w_lane * res_lane.y,
                w_lane * res_lane.z));

        float3 A;
        float3 dA;
        float S;
        float dS;
        float3 Re;
        float3 dRe;
        float3 rgb;
        float3 m_rgb;
        A = make_float3(
            activate_log_component(raw_alb.x),
            activate_log_component(raw_alb.y),
            activate_log_component(raw_alb.z));
        dA = make_float3(
            log_component_derivative(raw_alb.x, A.x),
            log_component_derivative(raw_alb.y, A.y),
            log_component_derivative(raw_alb.z, A.z));
        S = activate_log_component(raw_sha);
        dS = log_component_derivative(raw_sha, S);
        if constexpr (HAS_LOG_RESIDUAL) {
            const float3 tanh_res = make_float3(
                tanhf(raw_res.x), tanhf(raw_res.y), tanhf(raw_res.z));
            Re = make_float3(
                residual_scale * tanh_res.x,
                residual_scale * tanh_res.y,
                residual_scale * tanh_res.z);
            dRe = make_float3(
                residual_scale * (1.0f - tanh_res.x * tanh_res.x),
                residual_scale * (1.0f - tanh_res.y * tanh_res.y),
                residual_scale * (1.0f - tanh_res.z * tanh_res.z));
        } else {
            Re = make_float3(0.0f, 0.0f, 0.0f);
            dRe = make_float3(0.0f, 0.0f, 0.0f);
        }
        rgb = make_float3(
            A.x * S + Re.x, A.y * S + Re.y, A.z * S + Re.z);
        m_rgb = make_float3(1.0f, 1.0f, 1.0f);

        const float T_i = expf(log_light_intensity);
        const float alpha_i = step_size * relu(raw_sig) * delta_scale;
        const float W_i = T_i * (1.0f - expf(-alpha_i));

        const float gA0 = W_i * dA.x * (rgb_to_albedo * g_rgb.x * m_rgb.x * S + g_alb.x);
        const float gA1 = W_i * dA.y * (rgb_to_albedo * g_rgb.y * m_rgb.y * S + g_alb.y);
        const float gA2 = W_i * dA.z * (rgb_to_albedo * g_rgb.z * m_rgb.z * S + g_alb.z);

        if (write_albedo_grad && lane_has_corner && idx_lane >= 0) {
            atomicAdd(&out_grad_albedo[idx_lane * 3 + 0], w_alb_lane * gA0);
            atomicAdd(&out_grad_albedo[idx_lane * 3 + 1], w_alb_lane * gA1);
            atomicAdd(&out_grad_albedo[idx_lane * 3 + 2], w_alb_lane * gA2);
        }

        const float gRe0 = W_i * dRe.x * (g_rgb.x * m_rgb.x + g_res.x);
        const float gRe1 = W_i * dRe.y * (g_rgb.y * m_rgb.y + g_res.y);
        const float gRe2 = W_i * dRe.z * (g_rgb.z * m_rgb.z + g_res.z);

        if constexpr (SPECIALIZED_MODE != 8) {
            if (write_residual_grad && lane_has_corner && idx_lane >= 0) {
                if constexpr (SPECIALIZED_MODE == 10) {
                #pragma unroll
                for (int k = 0; k < 9; ++k) {
                    atomicAdd(&out_grad_residual[idx_lane * 27 + k], w_lane * gRe0 * sh_mult_ray[k]);
                    atomicAdd(&out_grad_residual[idx_lane * 27 + 9 + k], w_lane * gRe1 * sh_mult_ray[k]);
                    atomicAdd(&out_grad_residual[idx_lane * 27 + 18 + k], w_lane * gRe2 * sh_mult_ray[k]);
                }
                } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    atomicAdd(
                        &out_grad_residual[idx_lane * 24 + k],
                        w_lane * gRe0 * sh_mult_ray[k + 1]);
                    atomicAdd(
                        &out_grad_residual[idx_lane * 24 + 8 + k],
                        w_lane * gRe1 * sh_mult_ray[k + 1]);
                    atomicAdd(
                        &out_grad_residual[idx_lane * 24 + 16 + k],
                        w_lane * gRe2 * sh_mult_ray[k + 1]);
                }
                }
            }
        }

        const float gS = W_i * dS * (
            g_sha
            + g_rgb.x * m_rgb.x * A.x
            + g_rgb.y * m_rgb.y * A.y
            + g_rgb.z * m_rgb.z * A.z);
        if (write_shading_grad && lane_has_corner && idx_lane >= 0) {
            atomicAdd(&out_grad_shading[idx_lane], w_lane * gS);
        }

        if (compute_density_grad) {
            float dvalue =
                g_rgb.x * rgb.x + g_rgb.y * rgb.y + g_rgb.z * rgb.z
                + g_opa;
            if (!detach_component_density) {
                dvalue += g_alb.x * A.x + g_alb.y * A.y + g_alb.z * A.z
                        + g_sha * S
                        + g_res.x * Re.x + g_res.y * Re.y + g_res.z * Re.z;
            }
            float grad_alpha = T_i * dvalue - accum;
            if (dist_active && dist_upstream != 0.0f) {
                const float nt = t * dist_scale;
                const float suffix_weight = dist_total_weight - dist_prefix_weight - W_i;
                const float suffix_t = dist_total_t - dist_prefix_t - W_i * nt;
                const float grad_weight = dist_upstream * (
                    2.0f * (nt * dist_prefix_weight - dist_prefix_t + suffix_t - nt * suffix_weight)
                    + 2.0f * W_i * (step_size * dist_scale) / 3.0f);
                grad_alpha += T_i * grad_weight - dist_remaining;
                dist_remaining -= W_i * grad_weight;
                dist_prefix_weight += W_i;
                dist_prefix_t += W_i * nt;
            }
            const float relu_mask = raw_sig > 0.0f ? 1.0f : 0.0f;
            const float grad_sigma_itpl =
                grad_alpha * step_size * delta_scale * relu_mask;

            if (lane_has_corner && idx_lane >= 0) {
                atomicAdd(
                    &out_grad_sigma[idx_lane],
                    w_lane * grad_sigma_itpl);
            }
            accum -= W_i * dvalue;
        }

        log_light_intensity -= alpha_i;
        t += step_size;
    }
}

// grouped backward for log-intrinsic modes 8/9/10 (4 samples per warp, lanes 8g..8g+7 =
// corners of sample g). Phase 1 computes each sample's components per group; phase 2 runs the sequential state
// (termination test, transmittance, accum, fused-distortion prefixes) serially in the original sample order; phase 3
// issues each group's atomics. Every atomic operand equals the one of render_backward_warp_kernel (atomic order
// differs, as between any two launches).
// render tuning: vector float4 atomics need compute capability 9.0+; IGRID_GROUPED_MIN_BLOCKS bounds registers.
#ifndef IGRID_VECTOR_ATOMICS
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define IGRID_VECTOR_ATOMICS 1
#else
#define IGRID_VECTOR_ATOMICS 0
#endif
#endif
#ifndef IGRID_GROUPED_MIN_BLOCKS
#define IGRID_GROUPED_MIN_BLOCKS 8  // <= 64 registers, 2x occupancy (fwd -15%, bwd -34% on Lego 512)
#endif
template <int SPECIALIZED_MODE, bool FUSED_DISTORTION>
__global__ void __launch_bounds__(128, IGRID_GROUPED_MIN_BLOCKS) render_backward_grouped_kernel(
    const float step_size, const float stop_thresh, const int32_t n_rays, const float near_clip,
    const float residual_scale, const int32_t albedo_interp_mode, const bool compute_density_grad,
    const bool detach_component_density, const int3 gsz_i32,
    const float* __restrict__ origins, const float* __restrict__ dirs, const float* __restrict__ sh_mult,
    const int32_t* __restrict__ links, const float* __restrict__ sigma_data, const float* __restrict__ albedo_data,
    const float* __restrict__ sh_data, const float* __restrict__ residual_data,
    const float* __restrict__ out_rgb, const float* __restrict__ out_albedo, const float* __restrict__ out_shading,
    const float* __restrict__ out_residual, const float* __restrict__ out_opacity,
    const float* __restrict__ grad_rgb, const float* __restrict__ grad_albedo, const float* __restrict__ grad_shading,
    const float* __restrict__ grad_residual, const float* __restrict__ grad_opacity,
    const bool mark_density_touch, bool* __restrict__ density_touch_mask,
    float* __restrict__ out_grad_sigma, float* __restrict__ out_grad_albedo, float* __restrict__ out_grad_shading,
    float* __restrict__ out_grad_residual,
    const float* __restrict__ distortion_stats, const float* __restrict__ grad_distortion,
    const int32_t distortion_rays, const int32_t grad_flags
) {
    static_assert(SPECIALIZED_MODE == 8 || SPECIALIZED_MODE == 9 || SPECIALIZED_MODE == 10, "log-intrinsic modes only");
    constexpr bool HAS_LOG_RESIDUAL = SPECIALIZED_MODE == 9 || SPECIALIZED_MODE == 10;
    const bool write_albedo_grad = (grad_flags & 1) != 0;
    const bool write_shading_grad = (grad_flags & 2) != 0;
    const bool write_residual_grad = (grad_flags & 4) != 0;
    const float rgb_to_albedo = (grad_flags & 8) != 0 ? 1.0f : 0.0f;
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

    const float3 g_rgb = make_float3(grad_rgb[ray_id * 3], grad_rgb[ray_id * 3 + 1], grad_rgb[ray_id * 3 + 2]);
    const float3 g_alb = make_float3(grad_albedo[ray_id * 3], grad_albedo[ray_id * 3 + 1], grad_albedo[ray_id * 3 + 2]);
    const float g_sha = grad_shading[ray_id];
    const float3 g_res = make_float3(grad_residual[ray_id * 3], grad_residual[ray_id * 3 + 1],
                                     grad_residual[ray_id * 3 + 2]);
    const float g_opa = grad_opacity[ray_id];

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

    float accum = 0.0f;
    if (compute_density_grad) {
        accum = g_rgb.x * out_rgb[ray_id * 3] + g_rgb.y * out_rgb[ray_id * 3 + 1] + g_rgb.z * out_rgb[ray_id * 3 + 2]
              + g_opa * out_opacity[ray_id];
        if (!detach_component_density) {
            accum += g_alb.x * out_albedo[ray_id * 3] + g_alb.y * out_albedo[ray_id * 3 + 1]
                   + g_alb.z * out_albedo[ray_id * 3 + 2] + g_sha * out_shading[ray_id]
                   + g_res.x * out_residual[ray_id * 3] + g_res.y * out_residual[ray_id * 3 + 1]
                   + g_res.z * out_residual[ray_id * 3 + 2];
        }
    }
    const bool dist_active = FUSED_DISTORTION && compute_density_grad && distortion_stats != nullptr
        && ray_id < distortion_rays;
    const float dist_upstream = dist_active ? grad_distortion[ray_id] : 0.0f;
    const float dist_total_weight = dist_active ? distortion_stats[ray_id * 3 + 1] : 0.0f;
    const float dist_total_t = dist_active ? distortion_stats[ray_id * 3 + 2] : 0.0f;
    float dist_remaining = dist_active ? 2.0f * dist_upstream * distortion_stats[ray_id * 3] : 0.0f;
    const float dist_scale = 1.0f / float(max(gsz_i32.x, max(gsz_i32.y, gsz_i32.z)));
    float dist_prefix_weight = 0.0f, dist_prefix_t = 0.0f;
    float log_light_intensity = 0.0f;

    bool alive = expf(log_light_intensity) >= stop_thresh && t <= tmax;
    while (alive) {
        // phase 1: this group's sample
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
        const bool in_range = t_g <= tmax;
        const int32_t idx_lane = in_range ? corner_link(links, v_i32, gsz_i32, corner) : -1;
        const float w_lane = corner_weight(corner, pos);
        const int32_t nn = (pos.x >= 0.5f ? 4 : 0) + (pos.y >= 0.5f ? 2 : 0) + (pos.z >= 0.5f ? 1 : 0);
        const float sig_lane = idx_lane >= 0 ? sigma_data[idx_lane] : 0.0f;
        const float raw_sig = group_sum_8(w_lane * sig_lane, base);

        float w_alb_lane = albedo_interp_mode == 1 ? ((corner == nn) ? 1.0f : 0.0f) : w_lane;
        float3 A = make_float3(0.0f, 0.0f, 0.0f), dA = A, Re = A, dRe = A, rgb = A;
        float S = 0.0f, dS = 0.0f, dvalue = 0.0f;
        const bool any_positive = __any_sync(0xffffffffu, raw_sig > 0.0f);
        if (any_positive) {
            const int32_t idx_c = raw_sig > 0.0f ? idx_lane : -1;
            if (albedo_interp_mode == 0) {
                const float rj_B = group_sum_8(idx_c >= 0 ? w_lane : 0.0f, base);
                if (rj_B >= 1e-8f) w_alb_lane = idx_c >= 0 ? w_lane / rj_B : 0.0f;
            }
            const float3 alb_lane = load_data_3_channels(albedo_data, idx_c);
            const float3 raw_alb = group_sum_8_f3(make_float3(w_alb_lane * alb_lane.x, w_alb_lane * alb_lane.y,
                                                              w_alb_lane * alb_lane.z), base);
            const float raw_sha = group_sum_8(w_lane * load_scalar(sh_data, idx_c), base);
            float3 res_lane = make_float3(0.0f, 0.0f, 0.0f);
            if constexpr (SPECIALIZED_MODE == 10) {
                res_lane = load_rgb_sh9(residual_data, idx_c, sh_mult_ray);
            } else if constexpr (HAS_LOG_RESIDUAL) {
                res_lane = load_rgb_sh8_no_dc(residual_data, idx_c, sh_mult_ray);
            }
            const float3 raw_res = group_sum_8_f3(make_float3(w_lane * res_lane.x, w_lane * res_lane.y,
                                                              w_lane * res_lane.z), base);
            A = make_float3(activate_log_component(raw_alb.x), activate_log_component(raw_alb.y),
                            activate_log_component(raw_alb.z));
            dA = make_float3(log_component_derivative(raw_alb.x, A.x), log_component_derivative(raw_alb.y, A.y),
                             log_component_derivative(raw_alb.z, A.z));
            S = activate_log_component(raw_sha);
            dS = log_component_derivative(raw_sha, S);
            if constexpr (HAS_LOG_RESIDUAL) {
                const float3 tanh_res = make_float3(tanhf(raw_res.x), tanhf(raw_res.y), tanhf(raw_res.z));
                Re = make_float3(residual_scale * tanh_res.x, residual_scale * tanh_res.y, residual_scale * tanh_res.z);
                dRe = make_float3(residual_scale * (1.0f - tanh_res.x * tanh_res.x),
                                  residual_scale * (1.0f - tanh_res.y * tanh_res.y),
                                  residual_scale * (1.0f - tanh_res.z * tanh_res.z));
            }
            rgb = make_float3(A.x * S + Re.x, A.y * S + Re.y, A.z * S + Re.z);
            dvalue = g_rgb.x * rgb.x + g_rgb.y * rgb.y + g_rgb.z * rgb.z + g_opa;
            if (!detach_component_density) {
                dvalue += g_alb.x * A.x + g_alb.y * A.y + g_alb.z * A.z + g_sha * S
                        + g_res.x * Re.x + g_res.y * Re.y + g_res.z * Re.z;
            }
        }

        // phase 2: sequential state in sample order; each lane keeps the values of its own group
        bool my_visited = false;
        float my_W = 0.0f, my_grad_sigma = 0.0f;
        for (int g = 0; g < 4; ++g) {
            if (!(expf(log_light_intensity) >= stop_thresh && t <= tmax)) {
                alive = false;
                break;
            }
            if (g == group) my_visited = true;
            const float sg = __shfl_sync(0xffffffffu, raw_sig, g << 3);
            if (sg > 0.0f) {
                const float T_i = expf(log_light_intensity);
                const float alpha_i = step_size * relu(sg) * delta_scale;
                const float W_i = T_i * (1.0f - expf(-alpha_i));
                float grad_sigma_itpl = 0.0f;
                if (compute_density_grad) {
                    const float dvalue_g = __shfl_sync(0xffffffffu, dvalue, g << 3);
                    float grad_alpha = T_i * dvalue_g - accum;
                    if (dist_active && dist_upstream != 0.0f) {
                        const float nt = t * dist_scale;
                        const float suffix_weight = dist_total_weight - dist_prefix_weight - W_i;
                        const float suffix_t = dist_total_t - dist_prefix_t - W_i * nt;
                        const float grad_weight = dist_upstream * (
                            2.0f * (nt * dist_prefix_weight - dist_prefix_t + suffix_t - nt * suffix_weight)
                            + 2.0f * W_i * (step_size * dist_scale) / 3.0f);
                        grad_alpha += T_i * grad_weight - dist_remaining;
                        dist_remaining -= W_i * grad_weight;
                        dist_prefix_weight += W_i;
                        dist_prefix_t += W_i * nt;
                    }
                    const float relu_mask = sg > 0.0f ? 1.0f : 0.0f;
                    grad_sigma_itpl = grad_alpha * step_size * delta_scale * relu_mask;
                    accum -= W_i * dvalue_g;
                }
                if (g == group) {
                    my_W = W_i;
                    my_grad_sigma = grad_sigma_itpl;
                }
                log_light_intensity -= alpha_i;
            }
            t += step_size;
        }

        // phase 3: this group's touch marks and gradient atomics
        if (my_visited && mark_density_touch && idx_lane >= 0) density_touch_mask[idx_lane] = true;
        if (my_visited && raw_sig > 0.0f && idx_lane >= 0) {
            const float W_i = my_W;
            if (write_albedo_grad) {
                const float gA0 = W_i * dA.x * (rgb_to_albedo * g_rgb.x * S + g_alb.x);
                const float gA1 = W_i * dA.y * (rgb_to_albedo * g_rgb.y * S + g_alb.y);
                const float gA2 = W_i * dA.z * (rgb_to_albedo * g_rgb.z * S + g_alb.z);
                atomicAdd(&out_grad_albedo[idx_lane * 3 + 0], w_alb_lane * gA0);
                atomicAdd(&out_grad_albedo[idx_lane * 3 + 1], w_alb_lane * gA1);
                atomicAdd(&out_grad_albedo[idx_lane * 3 + 2], w_alb_lane * gA2);
            }
            if constexpr (HAS_LOG_RESIDUAL) {
                if (write_residual_grad) {
                    const float gRe0 = W_i * dRe.x * (g_rgb.x + g_res.x);
                    const float gRe1 = W_i * dRe.y * (g_rgb.y + g_res.y);
                    const float gRe2 = W_i * dRe.z * (g_rgb.z + g_res.z);
                    if constexpr (SPECIALIZED_MODE == 10) {
                        #pragma unroll
                        for (int k = 0; k < 9; ++k) {
                            atomicAdd(&out_grad_residual[idx_lane * 27 + k], w_lane * gRe0 * sh_mult_ray[k]);
                            atomicAdd(&out_grad_residual[idx_lane * 27 + 9 + k], w_lane * gRe1 * sh_mult_ray[k]);
                            atomicAdd(&out_grad_residual[idx_lane * 27 + 18 + k], w_lane * gRe2 * sh_mult_ray[k]);
                        }
                    } else {
#if IGRID_VECTOR_ATOMICS
                        // 16-byte rows blocks (24 floats per row, 8 per colour) -> 6 vector atomics instead of
                        // 24 scalar ones; each component is the same float add (only the atomic order differs).
                        float4* row4 = reinterpret_cast<float4*>(out_grad_residual + idx_lane * 24);
                        const float gc[3] = {w_lane * gRe0, w_lane * gRe1, w_lane * gRe2};
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            atomicAdd(row4 + 2 * c, make_float4(gc[c] * sh_mult_ray[1], gc[c] * sh_mult_ray[2],
                                                                gc[c] * sh_mult_ray[3], gc[c] * sh_mult_ray[4]));
                            atomicAdd(row4 + 2 * c + 1, make_float4(gc[c] * sh_mult_ray[5], gc[c] * sh_mult_ray[6],
                                                                    gc[c] * sh_mult_ray[7], gc[c] * sh_mult_ray[8]));
                        }
#else
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            atomicAdd(&out_grad_residual[idx_lane * 24 + k], w_lane * gRe0 * sh_mult_ray[k + 1]);
                            atomicAdd(&out_grad_residual[idx_lane * 24 + 8 + k], w_lane * gRe1 * sh_mult_ray[k + 1]);
                            atomicAdd(&out_grad_residual[idx_lane * 24 + 16 + k], w_lane * gRe2 * sh_mult_ray[k + 1]);
                        }
#endif
                    }
                }
            }
            if (write_shading_grad) {
                const float gS = W_i * dS * (g_sha + g_rgb.x * A.x + g_rgb.y * A.y + g_rgb.z * A.z);
                atomicAdd(&out_grad_shading[idx_lane], w_lane * gS);
            }
            if (compute_density_grad) atomicAdd(&out_grad_sigma[idx_lane], w_lane * my_grad_sigma);
        }
    }
}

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

    torch::Tensor& out_rgb,  // [n_rays, 3]
    torch::Tensor& out_albedo, // [n_rays, 3]
    torch::Tensor& out_shading, // [n_rays, 3]
    torch::Tensor& out_residual, // [n_rays, 3]
    torch::Tensor& out_opacity, // [n_rays, 1]

    torch::Tensor& grad_rgb,       // [n_voxels]
    torch::Tensor& grad_albedo,      // [n_voxels, 3]
    torch::Tensor& grad_shading,         // [n_voxels, 9]
    torch::Tensor& grad_residual,     // [n_voxels, 3]
    torch::Tensor& grad_opacity,      // [n_rays, 1]
    const int32_t albedo_interp_mode,
    torch::Tensor& density_touch_mask,
    torch::Tensor& distortion_stats,
    torch::Tensor& grad_distortion,
    const int32_t grad_flags
) {
    const int32_t n_rays = origins.size(0);
    const bool mark_density_touch = density_touch_mask.numel() > 0;
    bool* density_touch_mask_ptr = mark_density_touch
        ? density_touch_mask.data_ptr<bool>()
        : nullptr;

    c10::cuda::CUDAGuard device_guard(origins.device());
    const int3 gsz_i32 = make_int3(
        static_cast<int>(links.size(0)),
        static_cast<int>(links.size(1)),
        static_cast<int>(links.size(2)));
    torch::Tensor out_grad_sigma = compute_density_grad
        ? torch::zeros_like(sigma_data)
        : torch::empty({0}, sigma_data.options());
    // Buffers are allocated (and zero-filled) only for the gradients that are written.
    torch::Tensor out_grad_albedo = (grad_flags & 1) ? torch::zeros_like(albedo_data) : torch::empty({0}, albedo_data.options());
    torch::Tensor out_grad_shading = (grad_flags & 2) ? torch::zeros_like(sh_data) : torch::empty({0}, sh_data.options());
    torch::Tensor out_grad_residual = (grad_flags & 4) ? torch::zeros_like(residual_data) : torch::empty({0}, residual_data.options());

    if (n_rays == 0) {
        return std::make_tuple(out_grad_sigma, out_grad_albedo, out_grad_shading, out_grad_residual);
    }

    const int threads = CUDA_THREADS;
    const int blocks = (n_rays * WARP_SIZE + threads - 1) / threads;

    if (grouped_render_enabled()) {
        const bool fused = distortion_stats.numel() > 0;
#define IGRID_GROUPED_BACKWARD(MODE, FUSED)                                                                          \
        render_backward_grouped_kernel<MODE, FUSED><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(        \
            step_size, stop_thresh, n_rays, near_clip, residual_scale, albedo_interp_mode, compute_density_grad,       \
            detach_component_density, gsz_i32, origins.data_ptr<float>(), dirs.data_ptr<float>(),                      \
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(), sigma_data.data_ptr<float>(),                        \
            albedo_data.data_ptr<float>(), sh_data.data_ptr<float>(),                                                  \
            MODE == 8 ? nullptr : residual_data.data_ptr<float>(),                                                     \
            out_rgb.data_ptr<float>(), out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),                    \
            out_residual.data_ptr<float>(), out_opacity.data_ptr<float>(), grad_rgb.data_ptr<float>(),                 \
            grad_albedo.data_ptr<float>(), grad_shading.data_ptr<float>(), grad_residual.data_ptr<float>(),            \
            grad_opacity.data_ptr<float>(), mark_density_touch, density_touch_mask_ptr,                                \
            compute_density_grad ? out_grad_sigma.data_ptr<float>() : nullptr,                                         \
            (grad_flags & 1) ? out_grad_albedo.data_ptr<float>() : nullptr,                                            \
            (grad_flags & 2) ? out_grad_shading.data_ptr<float>() : nullptr,                                           \
            (MODE != 8 && (grad_flags & 4)) ? out_grad_residual.data_ptr<float>() : nullptr,                           \
            fused ? distortion_stats.data_ptr<float>() : nullptr, fused ? grad_distortion.data_ptr<float>() : nullptr, \
            fused ? static_cast<int32_t>(distortion_stats.size(0)) : 0, grad_flags)
        if (component_mode == MODE_LOG_INTRINSIC) { if (fused) IGRID_GROUPED_BACKWARD(8, true); else IGRID_GROUPED_BACKWARD(8, false); }
        else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL) { if (fused) IGRID_GROUPED_BACKWARD(9, true); else IGRID_GROUPED_BACKWARD(9, false); }
        else { if (fused) IGRID_GROUPED_BACKWARD(10, true); else IGRID_GROUPED_BACKWARD(10, false); }
#undef IGRID_GROUPED_BACKWARD
    } else if (component_mode == MODE_LOG_INTRINSIC && distortion_stats.numel()) {
        render_backward_warp_kernel<8, true><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode,
            compute_density_grad, detach_component_density, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), sh_data.data_ptr<float>(),
            nullptr, out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_opacity.data_ptr<float>(),
            grad_rgb.data_ptr<float>(), grad_albedo.data_ptr<float>(),
            grad_shading.data_ptr<float>(), grad_residual.data_ptr<float>(),
            grad_opacity.data_ptr<float>(), mark_density_touch,
            density_touch_mask_ptr, out_grad_sigma.data_ptr<float>(),
            out_grad_albedo.data_ptr<float>(), out_grad_shading.data_ptr<float>(),
            nullptr,
            distortion_stats.numel() ? distortion_stats.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? grad_distortion.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? distortion_stats.size(0) : 0, grad_flags);
    } else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL && distortion_stats.numel()) {
        render_backward_warp_kernel<9, true><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode,
            compute_density_grad, detach_component_density, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), sh_data.data_ptr<float>(),
            residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_opacity.data_ptr<float>(),
            grad_rgb.data_ptr<float>(), grad_albedo.data_ptr<float>(),
            grad_shading.data_ptr<float>(), grad_residual.data_ptr<float>(),
            grad_opacity.data_ptr<float>(), mark_density_touch,
            density_touch_mask_ptr, out_grad_sigma.data_ptr<float>(),
            out_grad_albedo.data_ptr<float>(), out_grad_shading.data_ptr<float>(),
            out_grad_residual.data_ptr<float>(),
            distortion_stats.numel() ? distortion_stats.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? grad_distortion.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? distortion_stats.size(0) : 0, grad_flags);
    } else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL_DC && distortion_stats.numel()) {
        render_backward_warp_kernel<10, true><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode,
            compute_density_grad, detach_component_density, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), sh_data.data_ptr<float>(),
            residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_opacity.data_ptr<float>(),
            grad_rgb.data_ptr<float>(), grad_albedo.data_ptr<float>(),
            grad_shading.data_ptr<float>(), grad_residual.data_ptr<float>(),
            grad_opacity.data_ptr<float>(), mark_density_touch,
            density_touch_mask_ptr, out_grad_sigma.data_ptr<float>(),
            out_grad_albedo.data_ptr<float>(), out_grad_shading.data_ptr<float>(),
            out_grad_residual.data_ptr<float>(),
            distortion_stats.numel() ? distortion_stats.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? grad_distortion.data_ptr<float>() : nullptr,
            distortion_stats.numel() ? distortion_stats.size(0) : 0, grad_flags);
    } else if (component_mode == MODE_LOG_INTRINSIC) {
        render_backward_warp_kernel<8><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode,
            compute_density_grad, detach_component_density, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), sh_data.data_ptr<float>(),
            nullptr, out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_opacity.data_ptr<float>(),
            grad_rgb.data_ptr<float>(), grad_albedo.data_ptr<float>(),
            grad_shading.data_ptr<float>(), grad_residual.data_ptr<float>(),
            grad_opacity.data_ptr<float>(), mark_density_touch,
            density_touch_mask_ptr, out_grad_sigma.data_ptr<float>(),
            out_grad_albedo.data_ptr<float>(), out_grad_shading.data_ptr<float>(),
            nullptr, nullptr, nullptr, 0, grad_flags);
    } else if (component_mode == MODE_LOG_INTRINSIC_RESIDUAL) {
        render_backward_warp_kernel<9><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode,
            compute_density_grad, detach_component_density, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), sh_data.data_ptr<float>(),
            residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_opacity.data_ptr<float>(),
            grad_rgb.data_ptr<float>(), grad_albedo.data_ptr<float>(),
            grad_shading.data_ptr<float>(), grad_residual.data_ptr<float>(),
            grad_opacity.data_ptr<float>(), mark_density_touch,
            density_touch_mask_ptr, out_grad_sigma.data_ptr<float>(),
            out_grad_albedo.data_ptr<float>(), out_grad_shading.data_ptr<float>(),
            out_grad_residual.data_ptr<float>(), nullptr, nullptr, 0, grad_flags);
    } else {
        render_backward_warp_kernel<10><<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            step_size, stop_thresh, n_rays, near_clip, bkgd_brightness,
            component_mode, residual_scale, shading_scale,
            albedo_interp_mode,
            compute_density_grad, detach_component_density, gsz_i32,
            origins.data_ptr<float>(), dirs.data_ptr<float>(),
            sh_mult.data_ptr<float>(), links.data_ptr<int32_t>(),
            sigma_data.data_ptr<float>(),
            albedo_data.data_ptr<float>(), sh_data.data_ptr<float>(),
            residual_data.data_ptr<float>(), out_rgb.data_ptr<float>(),
            out_albedo.data_ptr<float>(), out_shading.data_ptr<float>(),
            out_residual.data_ptr<float>(), out_opacity.data_ptr<float>(),
            grad_rgb.data_ptr<float>(), grad_albedo.data_ptr<float>(),
            grad_shading.data_ptr<float>(), grad_residual.data_ptr<float>(),
            grad_opacity.data_ptr<float>(), mark_density_touch,
            density_touch_mask_ptr, out_grad_sigma.data_ptr<float>(),
            out_grad_albedo.data_ptr<float>(), out_grad_shading.data_ptr<float>(),
            out_grad_residual.data_ptr<float>(), nullptr, nullptr, 0, grad_flags);
    }

    AT_CUDA_CHECK(cudaGetLastError());

    return std::make_tuple(out_grad_sigma, out_grad_albedo, out_grad_shading, out_grad_residual);
}


__global__ void render_distortion_backward_kernel(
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
    const float* __restrict__ out_distortion,
    const float* __restrict__ out_weight_sum,
    const float* __restrict__ out_weighted_t,
    const float* __restrict__ grad_distortion,
    float* __restrict__ out_grad_sigma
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

    const float upstream = grad_distortion[ray_id];
    const float total_weight = out_weight_sum[ray_id];
    const float total_weighted_t = out_weighted_t[ray_id];
    // The distortion objective is homogeneous quadratic in ray weights, so
    // Euler's identity gives sum_i(dD/dw_i * w_i) = 2D. Subtracting each
    // visited contribution leaves the suffix term required by transmittance.
    float remaining_weight_gradient =
        upstream * 2.0f * out_distortion[ray_id];
    float log_transmittance = 0.0f;
    float prefix_weight = 0.0f;
    float prefix_weighted_t = 0.0f;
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
        const float transmittance = expf(log_transmittance);
        const float weight =
            transmittance * (1.0f - expf(-optical_depth));
        const float normalized_t = t * distance_scale;
        const float suffix_weight =
            total_weight - prefix_weight - weight;
        const float suffix_weighted_t =
            total_weighted_t - prefix_weighted_t - weight * normalized_t;
        const float dloss_dweight = 2.0f * (
            normalized_t * prefix_weight - prefix_weighted_t
            + suffix_weighted_t - normalized_t * suffix_weight)
            + 2.0f * weight * normalized_interval / 3.0f;
        const float weighted_dloss_dweight =
            upstream * dloss_dweight;
        const float grad_optical_depth =
            transmittance * weighted_dloss_dweight
            - remaining_weight_gradient;
        const float grad_sigma =
            grad_optical_depth * step_size * delta_scale
            * (raw_sigma > 0.0f ? 1.0f : 0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (idx[i] >= 0) {
                atomicAdd(&out_grad_sigma[idx[i]], w[i] * grad_sigma);
            }
        }
        remaining_weight_gradient -=
            weight * weighted_dloss_dweight;
        prefix_weight += weight;
        prefix_weighted_t += weight * normalized_t;
        log_transmittance -= optical_depth;
        t += step_size;
    }
}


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
    torch::Tensor out_grad_sigma = torch::zeros_like(sigma_data);
    if (n_rays == 0) return out_grad_sigma;

    const int threads = CUDA_THREADS;
    const int blocks = (n_rays + threads - 1) / threads;
    render_distortion_backward_kernel<<<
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
        out_weighted_t.data_ptr<float>(),
        grad_distortion.data_ptr<float>(),
        out_grad_sigma.data_ptr<float>());
    AT_CUDA_CHECK(cudaGetLastError());
    return out_grad_sigma;
}
