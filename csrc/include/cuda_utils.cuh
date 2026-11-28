#include "grouped_render.h"



__device__ __forceinline__ float sh_dot(
    const float* __restrict__ sh_mult, const float* __restrict__ rep_sh
) {
    float value = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        value += sh_mult[i] * rep_sh[i];
    }
    return value;
}

__device__ __forceinline__ float sh_dot_no_dc(
    const float* __restrict__ sh_mult, const float* __restrict__ rep_sh
) {
    float value = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        value += sh_mult[i + 1] * rep_sh[i];
    }
    return value;
}

// activation functions
__device__ __forceinline__ float relu(float x) {
    return fmaxf(0.0f, x);
}

constexpr float LOG_COMPONENT_MIN = -12.0f;
constexpr float LOG_COMPONENT_MAX = 4.0f;

__device__ __forceinline__ float activate_log_component(float raw) {
    // Preserve NaNs like torch.clamp; finite values and infinities are bounded
    // before expf, so the activation cannot overflow or underflow.
    if (isnan(raw)) return raw;
    const float bounded = raw < LOG_COMPONENT_MIN
        ? LOG_COMPONENT_MIN
        : (raw > LOG_COMPONENT_MAX ? LOG_COMPONENT_MAX : raw);
    return expf(bounded);
}

__device__ __forceinline__ float log_component_derivative(
    float raw, float activated
) {
    // torch.clamp propagates the identity derivative at either exact bound.
    return raw >= LOG_COMPONENT_MIN && raw <= LOG_COMPONENT_MAX
        ? activated : 0.0f;
}

__device__ __forceinline__ int32_t clamp_i32(
    int32_t x, int32_t lower, int32_t upper
) {
    return x < lower ? lower : (x > upper ? upper : x);
}    

// load grid data
__device__ __forceinline__ float3 load_data_3_channels(
    const float* __restrict__ data, int32_t idx
) {
    if (idx < 0) return make_float3(0.0f, 0.0f, 0.0f);

    int base = idx * 3;
    return make_float3(data[base], 
                       data[base + 1], 
                       data[base + 2]);
}

__device__ __forceinline__ float load_scalar(
    const float* __restrict__ data, int32_t idx
) {
    return idx < 0 ? 0.0f : data[idx];
}

__device__ __forceinline__ float3 load_rgb_sh9(
    const float* __restrict__ data,
    int32_t idx,
    const float* __restrict__ sh_mult
) {
    if (idx < 0) return make_float3(0.0f, 0.0f, 0.0f);
    const float* __restrict__ value = data + idx * 27;
    return make_float3(
        sh_dot(sh_mult, value),
        sh_dot(sh_mult, value + 9),
        sh_dot(sh_mult, value + 18)
    );
}

__device__ __forceinline__ float3 load_rgb_sh8_no_dc(
    const float* __restrict__ data,
    int32_t idx,
    const float* __restrict__ sh_mult
) {
    if (idx < 0) return make_float3(0.0f, 0.0f, 0.0f);
    const float* __restrict__ value = data + idx * 24;
    return make_float3(
        sh_dot_no_dc(sh_mult, value),
        sh_dot_no_dc(sh_mult, value + 8),
        sh_dot_no_dc(sh_mult, value + 16)
    );
}

// Warp-level helpers for one-warp-per-ray kernels. Lanes 0..7 correspond to
// trilinear corners in the same order used by the existing scalar kernels:
// 000, 001, 010, 011, 100, 101, 110, 111.
__device__ __forceinline__ float warp_sum_lanes_0_to_7(
    const unsigned int mask,
    const float value
) {
    float sum = 0.0f;
    #pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
        sum += __shfl_sync(mask, value, lane);
    }
    return sum;
}

// Grouped variant (4 samples per warp, lanes 8g..8g+7 = corners of sample g): same summation order as
// warp_sum_lanes_0_to_7, restricted to the caller's group. Every lane of the warp must call it.
__device__ __forceinline__ float group_sum_8(const float value, const int base) {
    float sum = 0.0f;
    #pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
        sum += __shfl_sync(0xffffffffu, value, base + lane);
    }
    return sum;
}

__device__ __forceinline__ float3 group_sum_8_f3(const float3 value, const int base) {
    return make_float3(group_sum_8(value.x, base), group_sum_8(value.y, base), group_sum_8(value.z, base));
}

__device__ __forceinline__ float3 shfl_f3(const float3 value, const int lane) {
    return make_float3(__shfl_sync(0xffffffffu, value.x, lane), __shfl_sync(0xffffffffu, value.y, lane),
                       __shfl_sync(0xffffffffu, value.z, lane));
}


__device__ __forceinline__ float3 warp_sum_lanes_0_to_7_f3(
    const unsigned int mask,
    const float3 value
) {
    return make_float3(
        warp_sum_lanes_0_to_7(mask, value.x),
        warp_sum_lanes_0_to_7(mask, value.y),
        warp_sum_lanes_0_to_7(mask, value.z));
}

__device__ __forceinline__ int corner_dx(const int corner) {
    return (corner >> 2) & 1;
}

__device__ __forceinline__ int corner_dy(const int corner) {
    return (corner >> 1) & 1;
}

__device__ __forceinline__ int corner_dz(const int corner) {
    return corner & 1;
}

__device__ __forceinline__ float corner_weight(
    const int corner,
    const float3 local_pos
) {
    const float wx = corner_dx(corner) ? local_pos.x : (1.0f - local_pos.x);
    const float wy = corner_dy(corner) ? local_pos.y : (1.0f - local_pos.y);
    const float wz = corner_dz(corner) ? local_pos.z : (1.0f - local_pos.z);
    return wx * wy * wz;
}

__device__ __forceinline__ int32_t corner_link(
    const int32_t* __restrict__ links,
    const int3 v_i32,
    const int3 gsz_i32,
    const int corner
) {
    const int32_t x = v_i32.x + corner_dx(corner);
    const int32_t y = v_i32.y + corner_dy(corner);
    const int32_t z = v_i32.z + corner_dz(corner);
    return links[(x * gsz_i32.y + y) * gsz_i32.z + z];
}
