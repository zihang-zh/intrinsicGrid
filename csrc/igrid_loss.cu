#include <stdint.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/cub.cuh>
#include <torch/extension.h>

namespace {

constexpr int kLossThreads = 128;
constexpr float kChromaEps = 1.0e-5f;
constexpr float kLogComponentMin = -12.0f;
constexpr float kLogComponentMax = 4.0f;

inline int blocks_for(const int64_t count) {
    return static_cast<int>((count + kLossThreads - 1) / kLossThreads);
}

__device__ __forceinline__ int64_t link_offset(
        const int x,
        const int y,
        const int z,
        const int ny,
        const int nz) {
    return (static_cast<int64_t>(x) * ny + y) * nz + z;
}

__device__ __forceinline__ int32_t link_at(
        const int32_t* __restrict__ links,
        const int x,
        const int y,
        const int z,
        const int nx,
        const int ny,
        const int nz) {
    if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) {
        return -1;
    }
    return links[link_offset(x, y, z, ny, nz)];
}

__device__ __forceinline__ float row_scalar(
        const float* __restrict__ values,
        const int32_t row) {
    return row >= 0 ? values[row] : 0.0f;
}

__device__ __forceinline__ float sigmoid_f(const float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ __forceinline__ float linear_to_srgb_f(const float value) {
    return value <= 0.0031308f
        ? 12.92f * value
        : 1.055f * powf(value, 1.0f / 2.4f) - 0.055f;
}

__device__ __forceinline__ float linear_to_srgb_grad_f(const float value) {
    return value <= 0.0031308f
        ? 12.92f
        : (1.055f / 2.4f) * powf(value, 1.0f / 2.4f - 1.0f);
}

__device__ __forceinline__ float charbonnier_f(
        const float diff,
        const float eps) {
    return sqrtf(diff * diff + eps * eps);
}

__device__ __forceinline__ float edge_distance_weight(const int offset_id) {
    switch (offset_id) {
    case 2:
    case 4:
    case 5:
        return 0.5f;
    case 6:
        return 1.0f / 3.0f;
    default:
        return 1.0f;
    }
}

__device__ __forceinline__ void edge_offset(
        const int offset_id,
        int& dx,
        int& dy,
        int& dz) {
    dx = offset_id >= 3 ? 1 : 0;
    dy = (offset_id == 1 || offset_id == 2 || offset_id >= 5) ? 1 : 0;
    dz = (offset_id == 0 || offset_id == 2 || offset_id == 4
          || offset_id == 6) ? 1 : 0;
}

__device__ __forceinline__ void fetch_observed_chroma(
        const int32_t row,
        const float* __restrict__ observed_data,
        const float* __restrict__ observed_weight,
        const bool observed_data_is_rgb,
        float& chroma_r,
        float& chroma_g,
        float& chroma_b,
        float& weight) {
    if (row < 0) {
        chroma_r = 0.0f;
        chroma_g = 0.0f;
        chroma_b = 0.0f;
        weight = 0.0f;
        return;
    }
    const float raw_r = observed_data[row * 3 + 0];
    const float raw_g = observed_data[row * 3 + 1];
    const float raw_b = observed_data[row * 3 + 2];
    if (observed_data_is_rgb) {
        const float denom = raw_r + raw_g + raw_b + kChromaEps;
        chroma_r = raw_r / denom;
        chroma_g = raw_g / denom;
        chroma_b = raw_b / denom;
    } else {
        chroma_r = raw_r;
        chroma_g = raw_g;
        chroma_b = raw_b;
    }
    weight = observed_weight[row];
}



enum LivPriorStatIndex : int {
    kLivReflectanceNumerator = 0,
    kLivShadingNumerator = 1,
    kLivReflectanceWeight = 2,
    kLivShadingWeight = 3,
    kLivWcsSum = 4,
    kLivIwEdgeSum = 5,
    kLivEdgeCount = 6,
    kLivChromaNumerator = 7,
    kLivChromaWeight = 8,
    kLivEligibleVoxelCount = 9,
    kLivPaletteNumerator = 10,
    kLivPaletteWeight = 11,
    kLivPaletteVoxelCount = 12,
    kLivPriorStatCount = 13,
};


struct LivPriorPartial {
    float reflectance_numerator;
    float shading_numerator;
    float reflectance_weight;
    float shading_weight;
    float w_cs_sum;
    float iw_edge_sum;
    float edge_count;
};


struct LivPriorPartialAdd {
    __host__ __device__ __forceinline__ LivPriorPartial operator()(
            const LivPriorPartial& left,
            const LivPriorPartial& right) const {
        return {
            left.reflectance_numerator + right.reflectance_numerator,
            left.shading_numerator + right.shading_numerator,
            left.reflectance_weight + right.reflectance_weight,
            left.shading_weight + right.shading_weight,
            left.w_cs_sum + right.w_cs_sum,
            left.iw_edge_sum + right.iw_edge_sum,
            left.edge_count + right.edge_count,
        };
    }
};


__device__ __forceinline__ bool liv_edge_weights(
        const int32_t edge,
        const int32_t row_count,
        const int32_t* __restrict__ edge_u,
        const int32_t* __restrict__ edge_v,
        const float* __restrict__ edge_confidence,
        const float* __restrict__ observed_rgb_sum,
        const float* __restrict__ observed_weight,
        const float* __restrict__ observed_iw_sum,
        const float chroma_alpha,
        const float denom_eps,
        int32_t& u,
        int32_t& v,
        float& reflectance_weight,
        float& shading_weight,
        float& w_cs,
        float& iw_edge) {
    u = edge_u[edge];
    v = edge_v[edge];
    if (u < 0 || v < 0 || u >= row_count || v >= row_count) {
        return false;
    }
    const float q_u = observed_weight[u];
    const float q_v = observed_weight[v];
    const float q_denom_u = q_u + denom_eps;
    const float q_denom_v = q_v + denom_eps;

    float chroma_u[3];
    float chroma_v[3];
    float chroma_denom_u = kChromaEps;
    float chroma_denom_v = kChromaEps;
#pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        chroma_u[channel] = observed_rgb_sum[u * 3 + channel] / q_denom_u;
        chroma_v[channel] = observed_rgb_sum[v * 3 + channel] / q_denom_v;
        chroma_denom_u += chroma_u[channel];
        chroma_denom_v += chroma_v[channel];
    }
    float chroma_distance_sq = 0.0f;
#pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        const float delta = chroma_u[channel] / chroma_denom_u
            - chroma_v[channel] / chroma_denom_v;
        chroma_distance_sq += delta * delta;
    }
    w_cs = expf(-chroma_alpha * sqrtf(fmaxf(chroma_distance_sq, 0.0f)));
    iw_edge = 0.5f * (
        observed_iw_sum[u] / q_denom_u
        + observed_iw_sum[v] / q_denom_v);
    const float q_edge = edge_confidence[edge];
    reflectance_weight = q_edge * w_cs;
    shading_weight = q_edge * iw_edge * (1.0f - w_cs);
    return true;
}


__global__ void liv_prior_reduce_kernel(
        const int32_t edge_count,
        const int32_t row_count,
        const int32_t* __restrict__ edge_u,
        const int32_t* __restrict__ edge_v,
        const float* __restrict__ edge_confidence,
        const float* __restrict__ rho_data,
        const float* __restrict__ ell_data,
        const float* __restrict__ observed_rgb_sum,
        const float* __restrict__ observed_weight,
        const float* __restrict__ observed_iw_sum,
        const float chroma_alpha,
        const float reflectance_p,
        const float reflectance_eps,
        const float denom_eps,
        float* __restrict__ stats) {
    const int32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
    LivPriorPartial partial = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (edge < edge_count) {
        int32_t u = -1;
        int32_t v = -1;
        float weight_r = 0.0f;
        float weight_s = 0.0f;
        float w_cs = 0.0f;
        float iw_edge = 0.0f;
        if (liv_edge_weights(
                edge,
                row_count,
                edge_u,
                edge_v,
                edge_confidence,
                observed_rgb_sum,
                observed_weight,
                observed_iw_sum,
                chroma_alpha,
                denom_eps,
                u,
                v,
                weight_r,
                weight_s,
                w_cs,
                iw_edge)) {
            float rho_distance_sq = 0.0f;
#pragma unroll
            for (int channel = 0; channel < 3; ++channel) {
                const float delta = rho_data[u * 3 + channel]
                    - rho_data[v * 3 + channel];
                rho_distance_sq += delta * delta;
            }
            const float reflectance_cost = rho_distance_sq == 0.0f
                ? 0.0f
                : powf(
                    rho_distance_sq + reflectance_eps * reflectance_eps,
                    0.5f * reflectance_p)
                    - powf(reflectance_eps, reflectance_p);
            const float ell_delta = ell_data[u] - ell_data[v];
            partial = {
                weight_r * reflectance_cost,
                weight_s * ell_delta * ell_delta,
                weight_r,
                weight_s,
                w_cs,
                iw_edge,
                1.0f,
            };
        }
    }
    using BlockReduce = cub::BlockReduce<LivPriorPartial, kLossThreads>;
    __shared__ typename BlockReduce::TempStorage reduce_storage;
    const LivPriorPartial block_partial = BlockReduce(reduce_storage).Reduce(
        partial, LivPriorPartialAdd());
    if (threadIdx.x == 0) {
        atomicAdd(
            stats + kLivReflectanceNumerator,
            block_partial.reflectance_numerator);
        atomicAdd(
            stats + kLivShadingNumerator,
            block_partial.shading_numerator);
        atomicAdd(
            stats + kLivReflectanceWeight,
            block_partial.reflectance_weight);
        atomicAdd(stats + kLivShadingWeight, block_partial.shading_weight);
        atomicAdd(stats + kLivWcsSum, block_partial.w_cs_sum);
        atomicAdd(stats + kLivIwEdgeSum, block_partial.iw_edge_sum);
        atomicAdd(stats + kLivEdgeCount, block_partial.edge_count);
    }
}


__global__ void liv_prior_gradient_kernel(
        const int32_t edge_count,
        const int32_t row_count,
        const int32_t* __restrict__ edge_u,
        const int32_t* __restrict__ edge_v,
        const float* __restrict__ edge_confidence,
        const float* __restrict__ rho_data,
        const float* __restrict__ ell_data,
        const float* __restrict__ observed_rgb_sum,
        const float* __restrict__ observed_weight,
        const float* __restrict__ observed_iw_sum,
        const float* __restrict__ stats,
        const float loss_scale,
        const float lambda_reflectance,
        const float lambda_shading,
        const float chroma_alpha,
        const float reflectance_p,
        const float reflectance_eps,
        const float denom_eps,
        const bool write_rho,
        const bool write_ell,
        float* __restrict__ grad_rho,
        float* __restrict__ grad_ell) {
    const int32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= edge_count) {
        return;
    }
    int32_t u = -1;
    int32_t v = -1;
    float weight_r = 0.0f;
    float weight_s = 0.0f;
    float w_cs = 0.0f;
    float iw_edge = 0.0f;
    if (!liv_edge_weights(
            edge,
            row_count,
            edge_u,
            edge_v,
            edge_confidence,
            observed_rgb_sum,
            observed_weight,
            observed_iw_sum,
            chroma_alpha,
            denom_eps,
            u,
            v,
            weight_r,
            weight_s,
            w_cs,
            iw_edge)) {
        return;
    }
    if (write_rho) {
        float rho_distance_sq = 0.0f;
#pragma unroll
        for (int channel = 0; channel < 3; ++channel) {
            const float delta = rho_data[u * 3 + channel]
                - rho_data[v * 3 + channel];
            rho_distance_sq += delta * delta;
        }
        const float derivative_scale = loss_scale * lambda_reflectance
            * weight_r * reflectance_p
            * powf(
                rho_distance_sq + reflectance_eps * reflectance_eps,
                0.5f * reflectance_p - 1.0f)
            / (stats[kLivReflectanceWeight] + denom_eps);
#pragma unroll
        for (int channel = 0; channel < 3; ++channel) {
            const float delta = rho_data[u * 3 + channel]
                - rho_data[v * 3 + channel];
            const float contribution = derivative_scale * delta;
            atomicAdd(grad_rho + u * 3 + channel, contribution);
            atomicAdd(grad_rho + v * 3 + channel, -contribution);
        }
    }
    if (write_ell) {
        const float delta = ell_data[u] - ell_data[v];
        const float contribution = loss_scale * lambda_shading
            * weight_s * 2.0f * delta
            / (stats[kLivShadingWeight] + denom_eps);
        atomicAdd(grad_ell + u, contribution);
        atomicAdd(grad_ell + v, -contribution);
    }
}


struct LivChromaPartial {
    float numerator;
    float weight;
    float count;
    float palette_numerator;
    float palette_weight;
    float palette_count;
};


struct LivChromaPartialAdd {
    __host__ __device__ __forceinline__ LivChromaPartial operator()(
            const LivChromaPartial& left,
            const LivChromaPartial& right) const {
        return {
            left.numerator + right.numerator,
            left.weight + right.weight,
            left.count + right.count,
            left.palette_numerator + right.palette_numerator,
            left.palette_weight + right.palette_weight,
            left.palette_count + right.palette_count,
        };
    }
};


__device__ __forceinline__ float bounded_log_exp(const float raw) {
    const float bounded = raw < kLogComponentMin
        ? kLogComponentMin
        : (raw > kLogComponentMax ? kLogComponentMax : raw);
    return expf(bounded);
}


__device__ __forceinline__ bool liv_chroma_row_values(
        const int32_t row,
        const int32_t row_count,
        const float* __restrict__ rho_data,
        const float* __restrict__ observed_rgb_sum,
        const float* __restrict__ observed_weight,
        const float* __restrict__ observed_iw_sum,
        const float* __restrict__ q_hat,
        const float denom_eps,
        float observed_chroma[3],
        float predicted_chroma[3],
        float activated_rho[3],
        float& predicted_denom,
        float& voxel_weight) {
    if (row < 0 || row >= row_count) {
        return false;
    }
    const float q_denom = observed_weight[row] + denom_eps;
    float observed_denom = kChromaEps;
    predicted_denom = kChromaEps;
#pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        observed_chroma[channel] = observed_rgb_sum[row * 3 + channel]
            / q_denom;
        observed_denom += observed_chroma[channel];
        activated_rho[channel] = bounded_log_exp(rho_data[row * 3 + channel]);
        predicted_denom += activated_rho[channel];
    }
#pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        observed_chroma[channel] /= observed_denom;
        predicted_chroma[channel] = activated_rho[channel] / predicted_denom;
    }
    const float iw = observed_iw_sum[row] / q_denom;
    voxel_weight = q_hat[row] * iw;
    return true;
}


__global__ void liv_chroma_reduce_kernel(
        const int32_t eligible_count,
        const int32_t row_count,
        const int32_t* __restrict__ eligible_rows,
        const float* __restrict__ q_hat,
        const float* __restrict__ rho_data,
        const float* __restrict__ observed_rgb_sum,
        const float* __restrict__ observed_weight,
        const float* __restrict__ observed_iw_sum,
        const int32_t* __restrict__ palette_row_to_label,
        const float* __restrict__ palette_centers,
        const float* __restrict__ palette_q_hat,
        const int32_t palette_center_count,
        const float palette_charbonnier_eps,
        const bool need_chroma,
        const bool need_palette,
        const float denom_eps,
        float* __restrict__ palette_block_partials,
        float* __restrict__ stats) {
    const int32_t item = blockIdx.x * blockDim.x + threadIdx.x;
    LivChromaPartial partial = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (item < eligible_count) {
        const int32_t row = eligible_rows[item];
        if (need_chroma) {
            float observed_chroma[3];
            float predicted_chroma[3];
            float activated_rho[3];
            float predicted_denom = 0.0f;
            float voxel_weight = 0.0f;
            if (liv_chroma_row_values(
                    row,
                    row_count,
                    rho_data,
                    observed_rgb_sum,
                    observed_weight,
                    observed_iw_sum,
                    q_hat,
                    denom_eps,
                    observed_chroma,
                    predicted_chroma,
                    activated_rho,
                    predicted_denom,
                    voxel_weight)) {
                float squared_error = 0.0f;
#pragma unroll
                for (int channel = 0; channel < 3; ++channel) {
                    const float delta = predicted_chroma[channel]
                        - observed_chroma[channel];
                    squared_error += delta * delta;
                }
                partial.numerator = voxel_weight * squared_error;
                partial.weight = voxel_weight;
                partial.count = 1.0f;
            }
        }
        if (need_palette && row >= 0 && row < row_count) {
            const int32_t label = palette_row_to_label[row];
            const float voxel_weight = palette_q_hat[row];
            if (label >= 0 && label < palette_center_count
                    && isfinite(voxel_weight) && voxel_weight > 0.0f) {
                float penalty = 0.0f;
#pragma unroll
                for (int channel = 0; channel < 3; ++channel) {
                    const float difference = rho_data[row * 3 + channel]
                        - palette_centers[label * 3 + channel];
                    penalty += sqrtf(
                        difference * difference
                        + palette_charbonnier_eps * palette_charbonnier_eps)
                        - palette_charbonnier_eps;
                }
                partial.palette_numerator = voxel_weight * penalty / 3.0f;
                partial.palette_weight = voxel_weight;
                partial.palette_count = 1.0f;
            }
        }
    }
    using BlockReduce = cub::BlockReduce<LivChromaPartial, kLossThreads>;
    __shared__ typename BlockReduce::TempStorage reduce_storage;
    const LivChromaPartial block_partial = BlockReduce(reduce_storage).Reduce(
        partial, LivChromaPartialAdd());
    if (threadIdx.x == 0) {
        atomicAdd(stats + kLivChromaNumerator, block_partial.numerator);
        atomicAdd(stats + kLivChromaWeight, block_partial.weight);
        atomicAdd(stats + kLivEligibleVoxelCount, block_partial.count);
        if (need_palette) {
            palette_block_partials[blockIdx.x * 3 + 0]
                = block_partial.palette_numerator;
            palette_block_partials[blockIdx.x * 3 + 1]
                = block_partial.palette_weight;
            palette_block_partials[blockIdx.x * 3 + 2]
                = block_partial.palette_count;
        }
    }
}


__global__ void finalize_palette_stats_kernel(
        const float* __restrict__ palette_block_partials,
        const int32_t block_count,
        float* __restrict__ stats) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    float numerator = 0.0f;
    float weight = 0.0f;
    float count = 0.0f;
    for (int32_t block = 0; block < block_count; ++block) {
        numerator += palette_block_partials[block * 3 + 0];
        weight += palette_block_partials[block * 3 + 1];
        count += palette_block_partials[block * 3 + 2];
    }
    stats[kLivPaletteNumerator] = numerator;
    stats[kLivPaletteWeight] = weight;
    stats[kLivPaletteVoxelCount] = count;
}


__global__ void liv_chroma_gradient_kernel(
        const int32_t eligible_count,
        const int32_t row_count,
        const int32_t* __restrict__ eligible_rows,
        const float* __restrict__ q_hat,
        const float* __restrict__ rho_data,
        const float* __restrict__ observed_rgb_sum,
        const float* __restrict__ observed_weight,
        const float* __restrict__ observed_iw_sum,
        const int32_t* __restrict__ palette_row_to_label,
        const float* __restrict__ palette_centers,
        const float* __restrict__ palette_q_hat,
        const int32_t palette_center_count,
        const float* __restrict__ stats,
        const float loss_scale,
        const float lambda_chroma,
        const float palette_coefficient,
        const float palette_charbonnier_eps,
        const bool write_chroma,
        const bool write_palette,
        const float denom_eps,
        float* __restrict__ grad_rho) {
    const int32_t item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= eligible_count) {
        return;
    }
    const int32_t row = eligible_rows[item];
    if (write_chroma) {
        float observed_chroma[3];
        float predicted_chroma[3];
        float activated_rho[3];
        float predicted_denom = 0.0f;
        float voxel_weight = 0.0f;
        if (liv_chroma_row_values(
                row,
                row_count,
                rho_data,
                observed_rgb_sum,
                observed_weight,
                observed_iw_sum,
                q_hat,
                denom_eps,
                observed_chroma,
                predicted_chroma,
                activated_rho,
                predicted_denom,
                voxel_weight)) {
            float error_dot_chroma = 0.0f;
#pragma unroll
            for (int channel = 0; channel < 3; ++channel) {
                error_dot_chroma += (
                    predicted_chroma[channel] - observed_chroma[channel]
                ) * predicted_chroma[channel];
            }
            const float base = loss_scale * lambda_chroma * voxel_weight * 2.0f
                / (stats[kLivChromaWeight] + denom_eps);
#pragma unroll
            for (int channel = 0; channel < 3; ++channel) {
                const float raw = rho_data[row * 3 + channel];
                const float chain = raw >= kLogComponentMin && raw <= kLogComponentMax
                    ? activated_rho[channel] / predicted_denom
                    : 0.0f;
                const float error = predicted_chroma[channel]
                    - observed_chroma[channel];
                atomicAdd(
                    grad_rho + row * 3 + channel,
                    base * chain * (error - error_dot_chroma));
            }
        }
    }
    if (write_palette && row >= 0 && row < row_count) {
        const int32_t label = palette_row_to_label[row];
        const float voxel_weight = palette_q_hat[row];
        if (label >= 0 && label < palette_center_count
                && isfinite(voxel_weight) && voxel_weight > 0.0f) {
            const float base = loss_scale * palette_coefficient * voxel_weight
                / (3.0f * fmaxf(stats[kLivPaletteWeight], 1.0e-12f));
#pragma unroll
            for (int channel = 0; channel < 3; ++channel) {
                const float difference = rho_data[row * 3 + channel]
                    - palette_centers[label * 3 + channel];
                const float denominator = sqrtf(
                    difference * difference
                    + palette_charbonnier_eps * palette_charbonnier_eps);
                atomicAdd(
                    grad_rho + row * 3 + channel,
                    base * difference / denominator);
            }
        }
    }
}


__global__ void finalize_liv_prior_kernel(
        const float* __restrict__ stats,
        const float lambda_reflectance,
        const float lambda_shading,
        const float lambda_chroma,
        const float palette_coefficient,
        const float denom_eps,
        float* __restrict__ terms) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        terms[0] = lambda_reflectance * stats[kLivReflectanceNumerator]
            / (stats[kLivReflectanceWeight] + denom_eps);
        terms[1] = lambda_shading * stats[kLivShadingNumerator]
            / (stats[kLivShadingWeight] + denom_eps);
        terms[2] = lambda_chroma * stats[kLivChromaNumerator]
            / (stats[kLivChromaWeight] + denom_eps);
        terms[3] = palette_coefficient * stats[kLivPaletteNumerator]
            / fmaxf(stats[kLivPaletteWeight], 1.0e-12f);
    }
}

__global__ void cauchy_loss_and_gradient_kernel(
        const float* __restrict__ sigma_data,
        const int32_t n_rows,
        const float loss_scale,
        const bool write_gradient,
        float* __restrict__ grad_sigma,
        float* __restrict__ sum_out) {
    const int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    float loss_contribution = 0.0f;
    if (row < n_rows) {
        const float raw_sigma = sigma_data[row];
        if (raw_sigma > 0.0f) {
            const float sigma_sq = raw_sigma * raw_sigma;
            loss_contribution = log1pf(2.0f * sigma_sq);
            if (write_gradient) {
                grad_sigma[row] += loss_scale * 4.0f * raw_sigma
                    / (static_cast<float>(n_rows) * (1.0f + 2.0f * sigma_sq));
            }
        }
    }
    using BlockReduce = cub::BlockReduce<float, kLossThreads>;
    __shared__ typename BlockReduce::TempStorage reduce_storage;
    const float block_sum = BlockReduce(reduce_storage).Sum(loss_contribution);
    if (threadIdx.x == 0 && block_sum != 0.0f) {
        atomicAdd(sum_out, block_sum);
    }
}

__global__ void finalize_cauchy_kernel(
        const float* __restrict__ sum_out,
        const int32_t n_rows,
        float* __restrict__ loss_out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        loss_out[0] = sum_out[0] / static_cast<float>(n_rows);
    }
}

}  // namespace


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
        const bool write_ell) {
    const int64_t edge_count_64 = edge_u.numel();
    const int64_t eligible_count_64 = eligible_rows.numel();
    c10::cuda::CUDAGuard device_guard(rho_data.device());
    auto options = torch::TensorOptions()
        .dtype(torch::kFloat32)
        .device(rho_data.device());
    auto terms = torch::zeros({4}, options);
    auto stats = torch::zeros({kLivPriorStatCount}, options);
    if (edge_count_64 == 0 && eligible_count_64 == 0) {
        return std::make_tuple(terms, stats);
    }
    const int32_t edge_count = static_cast<int32_t>(edge_count_64);
    const int32_t eligible_count = static_cast<int32_t>(eligible_count_64);
    const int32_t row_count = static_cast<int32_t>(rho_data.size(0));
    const int32_t palette_center_count = palette_enabled
        ? static_cast<int32_t>(palette_centers.size(0))
        : 0;
    const int32_t eligible_block_count = eligible_count_64 > 0
        ? blocks_for(eligible_count_64)
        : 0;
    auto palette_block_partials = palette_enabled
        ? torch::empty({eligible_block_count, 3}, options)
        : torch::empty({0}, options);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (edge_count_64 > 0) {
        liv_prior_reduce_kernel<<<
            blocks_for(edge_count_64), kLossThreads, 0, stream>>>(
            edge_count,
            row_count,
            edge_u.data_ptr<int32_t>(),
            edge_v.data_ptr<int32_t>(),
            edge_confidence.data_ptr<float>(),
            rho_data.data_ptr<float>(),
            ell_data.data_ptr<float>(),
            observed_rgb_sum.data_ptr<float>(),
            observed_weight.data_ptr<float>(),
            observed_iw_sum.data_ptr<float>(),
            chroma_alpha,
            reflectance_p,
            reflectance_eps,
            denom_eps,
            stats.data_ptr<float>());
        AT_CUDA_CHECK(cudaGetLastError());
    }
    if (eligible_count_64 > 0) {
        liv_chroma_reduce_kernel<<<
            blocks_for(eligible_count_64), kLossThreads, 0, stream>>>(
            eligible_count,
            row_count,
            eligible_rows.data_ptr<int32_t>(),
            q_hat.data_ptr<float>(),
            rho_data.data_ptr<float>(),
            observed_rgb_sum.data_ptr<float>(),
            observed_weight.data_ptr<float>(),
            observed_iw_sum.data_ptr<float>(),
            palette_enabled ? palette_row_to_label.data_ptr<int32_t>() : nullptr,
            palette_enabled ? palette_centers.data_ptr<float>() : nullptr,
            palette_enabled ? palette_q_hat.data_ptr<float>() : nullptr,
            palette_center_count,
            palette_charbonnier_eps,
            true,
            palette_enabled,
            denom_eps,
            palette_enabled ? palette_block_partials.data_ptr<float>() : nullptr,
            stats.data_ptr<float>());
        AT_CUDA_CHECK(cudaGetLastError());
        if (palette_enabled) {
            finalize_palette_stats_kernel<<<1, 1, 0, stream>>>(
                palette_block_partials.data_ptr<float>(),
                eligible_block_count,
                stats.data_ptr<float>());
            AT_CUDA_CHECK(cudaGetLastError());
        }
    }
    finalize_liv_prior_kernel<<<1, 1, 0, stream>>>(
        stats.data_ptr<float>(),
        lambda_reflectance,
        lambda_shading,
        lambda_chroma,
        palette_coefficient,
        denom_eps,
        terms.data_ptr<float>());
    AT_CUDA_CHECK(cudaGetLastError());
    if ((write_rho || write_ell) && edge_count_64 > 0) {
        liv_prior_gradient_kernel<<<
            blocks_for(edge_count_64), kLossThreads, 0, stream>>>(
            edge_count,
            row_count,
            edge_u.data_ptr<int32_t>(),
            edge_v.data_ptr<int32_t>(),
            edge_confidence.data_ptr<float>(),
            rho_data.data_ptr<float>(),
            ell_data.data_ptr<float>(),
            observed_rgb_sum.data_ptr<float>(),
            observed_weight.data_ptr<float>(),
            observed_iw_sum.data_ptr<float>(),
            stats.data_ptr<float>(),
            loss_scale,
            lambda_reflectance,
            lambda_shading,
            chroma_alpha,
            reflectance_p,
            reflectance_eps,
            denom_eps,
            write_rho,
            write_ell,
            write_rho ? grad_rho.data_ptr<float>() : nullptr,
            write_ell ? grad_ell.data_ptr<float>() : nullptr);
        AT_CUDA_CHECK(cudaGetLastError());
    }
    if (write_rho && (lambda_chroma != 0.0f || palette_enabled)
            && eligible_count_64 > 0) {
        liv_chroma_gradient_kernel<<<
            blocks_for(eligible_count_64), kLossThreads, 0, stream>>>(
            eligible_count,
            row_count,
            eligible_rows.data_ptr<int32_t>(),
            q_hat.data_ptr<float>(),
            rho_data.data_ptr<float>(),
            observed_rgb_sum.data_ptr<float>(),
            observed_weight.data_ptr<float>(),
            observed_iw_sum.data_ptr<float>(),
            palette_enabled ? palette_row_to_label.data_ptr<int32_t>() : nullptr,
            palette_enabled ? palette_centers.data_ptr<float>() : nullptr,
            palette_enabled ? palette_q_hat.data_ptr<float>() : nullptr,
            palette_center_count,
            stats.data_ptr<float>(),
            loss_scale,
            lambda_chroma,
            palette_coefficient,
            palette_charbonnier_eps,
            lambda_chroma != 0.0f,
            palette_enabled,
            denom_eps,
            grad_rho.data_ptr<float>());
        AT_CUDA_CHECK(cudaGetLastError());
    }
    return std::make_tuple(terms, stats);
}

torch::Tensor voxel_cauchy_forward_backward_cuda(
        torch::Tensor& sigma_data,
        torch::Tensor& grad_sigma,
        const float loss_scale,
        const bool write_gradient) {
    const int64_t n_rows_64 = sigma_data.size(0);
    c10::cuda::CUDAGuard device_guard(sigma_data.device());
    auto options = torch::TensorOptions()
        .dtype(torch::kFloat32)
        .device(sigma_data.device());
    auto loss = torch::zeros({1}, options);
    if (n_rows_64 == 0) {
        return loss;
    }
    const int32_t n_rows = static_cast<int32_t>(n_rows_64);
    auto sum = torch::zeros({1}, options);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cauchy_loss_and_gradient_kernel<<<
        blocks_for(n_rows_64), kLossThreads, 0, stream>>>(
        sigma_data.data_ptr<float>(),
        n_rows,
        loss_scale,
        write_gradient,
        write_gradient ? grad_sigma.data_ptr<float>() : nullptr,
        sum.data_ptr<float>());
    AT_CUDA_CHECK(cudaGetLastError());
    finalize_cauchy_kernel<<<1, 1, 0, stream>>>(
        sum.data_ptr<float>(), n_rows, loss.data_ptr<float>());
    AT_CUDA_CHECK(cudaGetLastError());
    return loss;
}
