#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <algorithm>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 32;

__global__ void sparse_residual_adamw_kernel(
    float* __restrict__ parameter,
    const float* __restrict__ gradient,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    float* __restrict__ row_step,
    const int64_t* __restrict__ row_indices,
    const int64_t index_count,
    const int channels,
    const float learning_rate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weight_decay
) {
    const int64_t index_offset = static_cast<int64_t>(blockIdx.x);
    if (index_offset >= index_count) return;
    const int channel = threadIdx.x;
    const int64_t row = row_indices[index_offset];

    __shared__ float bias_correction1;
    __shared__ float bias_correction2_sqrt;
    if (channel == 0) {
        const float next_step = row_step[row] + 1.0f;
        row_step[row] = next_step;
        bias_correction1 = 1.0f - powf(beta1, next_step);
        bias_correction2_sqrt = sqrtf(1.0f - powf(beta2, next_step));
    }
    __syncthreads();

    if (channel >= channels) return;
    const int64_t offset = row * channels + channel;
    const float grad = gradient[offset];
    const float next_avg = beta1 * exp_avg[offset] + (1.0f - beta1) * grad;
    const float next_avg_sq =
        beta2 * exp_avg_sq[offset] + (1.0f - beta2) * grad * grad;
    float value = parameter[offset] * (1.0f - learning_rate * weight_decay);
    const float denominator = sqrtf(next_avg_sq) / bias_correction2_sqrt + epsilon;
    value -= (learning_rate / bias_correction1) * next_avg / denominator;
    parameter[offset] = value;
    exp_avg[offset] = next_avg;
    exp_avg_sq[offset] = next_avg_sq;
}

}  // namespace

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
) {
    TORCH_CHECK(parameter.is_cuda() && gradient.is_cuda()
                    && exp_avg.is_cuda() && exp_avg_sq.is_cuda()
                    && row_step.is_cuda() && row_indices.is_cuda(),
                "sparse residual AdamW tensors must be CUDA tensors");
    TORCH_CHECK(parameter.scalar_type() == torch::kFloat32
                    && gradient.scalar_type() == torch::kFloat32
                    && exp_avg.scalar_type() == torch::kFloat32
                    && exp_avg_sq.scalar_type() == torch::kFloat32
                    && row_step.scalar_type() == torch::kFloat32,
                "sparse residual AdamW state must be float32");
    TORCH_CHECK(row_indices.scalar_type() == torch::kInt64,
                "row_indices must be int64");
    TORCH_CHECK(parameter.dim() == 2 && (parameter.size(1) == 24 || parameter.size(1) == 27 || parameter.size(1) == 48),
                "residual parameter must have shape [V, 24/27/48]");
    TORCH_CHECK(gradient.sizes() == parameter.sizes(),
                "residual gradient shape mismatch");
    TORCH_CHECK(exp_avg.sizes() == parameter.sizes(),
                "residual first-moment shape mismatch");
    TORCH_CHECK(exp_avg_sq.sizes() == parameter.sizes(),
                "residual second-moment shape mismatch");
    TORCH_CHECK(row_step.dim() == 1 && row_step.size(0) == parameter.size(0),
                "residual row_step must have shape [V]");
    TORCH_CHECK(row_indices.dim() == 1,
                "residual row_indices must be one-dimensional");
    TORCH_CHECK(parameter.is_contiguous() && gradient.is_contiguous()
                    && exp_avg.is_contiguous() && exp_avg_sq.is_contiguous()
                    && row_step.is_contiguous() && row_indices.is_contiguous(),
                "sparse residual AdamW tensors must be contiguous");
    TORCH_CHECK(parameter.device() == gradient.device()
                    && parameter.device() == exp_avg.device()
                    && parameter.device() == exp_avg_sq.device()
                    && parameter.device() == row_step.device()
                    && parameter.device() == row_indices.device(),
                "sparse residual AdamW tensors must share one CUDA device");
    TORCH_CHECK(std::isfinite(learning_rate) && learning_rate >= 0.0,
                "learning_rate must be finite and non-negative");
    TORCH_CHECK(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0,
                "Adam betas must be in [0, 1)");
    TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0.0,
                "epsilon must be finite and positive");
    TORCH_CHECK(std::isfinite(weight_decay) && weight_decay >= 0.0,
                "weight_decay must be finite and non-negative");
    if (row_indices.numel() == 0) return;

    c10::cuda::CUDAGuard device_guard(parameter.device());
    sparse_residual_adamw_kernel<<<
        static_cast<int>(row_indices.numel()),
        parameter.size(1)>32 ? 64 : kThreads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
        parameter.data_ptr<float>(),
        gradient.data_ptr<float>(),
        exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(),
        row_step.data_ptr<float>(),
        row_indices.data_ptr<int64_t>(),
        row_indices.numel(), parameter.size(1),
        static_cast<float>(learning_rate),
        static_cast<float>(beta1),
        static_cast<float>(beta2),
        static_cast<float>(epsilon),
        static_cast<float>(weight_decay));
    AT_CUDA_CHECK(cudaGetLastError());
}

namespace {
// Same update as sparse_residual_adamw_kernel, driven by the bool touch mask instead of a row-index list (no host
// nonzero): one thread per parameter element (coalesced), untouched rows skip; every element reads the old row step,
// and masked_row_step_kernel advances the step afterwards.
__global__ void masked_residual_adamw_kernel(
    float* __restrict__ parameter, const float* __restrict__ gradient, float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq, const float* __restrict__ row_step, const bool* __restrict__ mask,
    const int64_t elements, const int channels, const float learning_rate, const float beta1, const float beta2,
    const float epsilon, const float weight_decay
) {
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (offset >= elements) return;
    const int64_t row = offset / channels;
    if (!mask[row]) return;
    const float next_step = row_step[row] + 1.0f;
    const float bias_correction1 = 1.0f - powf(beta1, next_step);
    const float bias_correction2_sqrt = sqrtf(1.0f - powf(beta2, next_step));
    const float grad = gradient[offset];
    const float next_avg = beta1 * exp_avg[offset] + (1.0f - beta1) * grad;
    const float next_avg_sq = beta2 * exp_avg_sq[offset] + (1.0f - beta2) * grad * grad;
    float value = parameter[offset] * (1.0f - learning_rate * weight_decay);
    const float denominator = sqrtf(next_avg_sq) / bias_correction2_sqrt + epsilon;
    value -= (learning_rate / bias_correction1) * next_avg / denominator;
    parameter[offset] = value;
    exp_avg[offset] = next_avg;
    exp_avg_sq[offset] = next_avg_sq;
}

__global__ void masked_row_step_kernel(float* __restrict__ row_step, const bool* __restrict__ mask, const int64_t rows) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows && mask[row]) row_step[row] += 1.0f;
}

__global__ void masked_density_adamw_kernel(
    float* parameter, const float* gradient, float* avg, float* sq,
    float* step, const bool* mask, int64_t count,
    float lr, float beta1, float beta2, float weight, float variance_weight, float eps
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count || !mask[row]) return;
    const float g = gradient[row];
    const float m = weight < 0.5f ? fmaf(weight, g - avg[row], avg[row])
                                : fmaf(-(1.0f - weight), g - avg[row], g);
    const float v = fmaf(variance_weight * g, g, beta2 * sq[row]);
    const float t = step[row] + 1.0f;
    const float denom = (sqrtf(v) / sqrtf(1.0f - powf(beta2, t)) + eps)
                       * (1.0f - powf(beta1, t));
    parameter[row] = fmaf(-lr, m / denom, parameter[row]);
    avg[row] = m; sq[row] = v; step[row] = t;
}
}  // namespace

void masked_residual_adamw_step_cuda(
    torch::Tensor& parameter, torch::Tensor& gradient, torch::Tensor& exp_avg, torch::Tensor& exp_avg_sq,
    torch::Tensor& row_step, torch::Tensor& mask, double learning_rate, double beta1, double beta2, double epsilon,
    double weight_decay
) {
    TORCH_CHECK(parameter.dim() == 2 && (parameter.size(1) == 24 || parameter.size(1) == 27 || parameter.size(1) == 48),
                "residual parameter must have shape [V, 24/27/48]");
    for (const auto& tensor : {parameter, gradient, exp_avg, exp_avg_sq, row_step}) {
        TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() && tensor.scalar_type() == torch::kFloat32
                    && tensor.device() == parameter.device(),
                    "residual AdamW requires contiguous float32 state on one CUDA device");
    }
    TORCH_CHECK(gradient.sizes() == parameter.sizes() && exp_avg.sizes() == parameter.sizes()
                && exp_avg_sq.sizes() == parameter.sizes()
                && row_step.dim() == 1 && row_step.size(0) == parameter.size(0),
                "residual AdamW state shape mismatch");
    TORCH_CHECK(mask.is_cuda() && mask.device() == parameter.device() && mask.is_contiguous()
                && mask.scalar_type() == torch::kBool && mask.dim() == 1
                && mask.size(0) == parameter.size(0), "invalid residual touch mask");
    TORCH_CHECK(std::isfinite(learning_rate) && learning_rate >= 0.0
                && beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0
                && std::isfinite(epsilon) && epsilon > 0.0
                && std::isfinite(weight_decay) && weight_decay >= 0.0, "invalid residual AdamW scalars");
    if (parameter.size(0) == 0) return;
    c10::cuda::CUDAGuard guard(parameter.device());
    const int64_t threads = 256;
    const int64_t elements = parameter.numel();
    masked_residual_adamw_kernel<<<static_cast<unsigned int>((elements + threads - 1) / threads), threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(parameter.data_ptr<float>(), gradient.data_ptr<float>(),
        exp_avg.data_ptr<float>(), exp_avg_sq.data_ptr<float>(), row_step.data_ptr<float>(), mask.data_ptr<bool>(),
        elements, static_cast<int>(parameter.size(1)), static_cast<float>(learning_rate),
        static_cast<float>(beta1), static_cast<float>(beta2), static_cast<float>(epsilon),
        static_cast<float>(weight_decay));
    AT_CUDA_CHECK(cudaGetLastError());
    masked_row_step_kernel<<<static_cast<unsigned int>((parameter.size(0) + threads - 1) / threads), threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(row_step.data_ptr<float>(), mask.data_ptr<bool>(), parameter.size(0));
    AT_CUDA_CHECK(cudaGetLastError());
}

void masked_density_adamw_step_cuda(
    torch::Tensor& parameter, torch::Tensor& gradient, torch::Tensor& exp_avg,
    torch::Tensor& exp_avg_sq, torch::Tensor& row_step, torch::Tensor& mask,
    double learning_rate, double beta1, double beta2, double epsilon
) {
    TORCH_CHECK(parameter.dim() == 2 && parameter.size(1) == 1,
                "masked density AdamW expects [V, 1]");
    for (const auto& tensor : {parameter, gradient, exp_avg, exp_avg_sq, row_step}) {
        TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous()
                    && tensor.scalar_type() == torch::kFloat32
                    && tensor.device() == parameter.device(),
                    "density AdamW requires contiguous float32 state on one CUDA device");
    }
    TORCH_CHECK(gradient.sizes() == parameter.sizes() && exp_avg.sizes() == parameter.sizes()
                && exp_avg_sq.sizes() == parameter.sizes()
                && row_step.dim() == 1 && row_step.size(0) == parameter.size(0),
                "density AdamW state shape mismatch");
    TORCH_CHECK(mask.is_cuda() && mask.device() == parameter.device() && mask.is_contiguous()
                && mask.scalar_type() == torch::kBool && mask.dim() == 1
                && mask.size(0) == parameter.size(0), "invalid density mask");
    TORCH_CHECK(std::isfinite(learning_rate) && learning_rate >= 0.0
                && beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0
                && std::isfinite(epsilon) && epsilon > 0.0, "invalid density AdamW scalars");
    if (parameter.size(0) == 0) return;
    c10::cuda::CUDAGuard guard(parameter.device());
    masked_density_adamw_kernel<<<(parameter.size(0) + 255) / 256, 256, 0,
        at::cuda::getCurrentCUDAStream()>>>(parameter.data_ptr<float>(), gradient.data_ptr<float>(),
        exp_avg.data_ptr<float>(), exp_avg_sq.data_ptr<float>(), row_step.data_ptr<float>(),
        mask.data_ptr<bool>(), parameter.size(0), learning_rate, beta1, beta2,
        1.0 - beta1, 1.0 - beta2, epsilon);
    AT_CUDA_CHECK(cudaGetLastError());
}

// one sync-free row-local AdamW pass for every trained field (ROW_LOCAL_OPTIMIZER).
// row_compact_kernel lists the active rows (ray-touched, or carrying a nonzero R/S gradient) in a device buffer and a
// device count (bit 31 marks touched rows), with no host nonzero; row_residual_adamw_kernel updates the residual
// channels of the touched rows (one thread per element) and row_field_adamw_kernel log R, log S and density (one thread
// per row; a warp per row with per-field lanes diverged and was 3x slower).
// R/S and residual follow ResidualAdamW._cpu_update_rows_ (decoupled decay; 1 - beta in double as in PyTorch), density follows DensityAdamW (no decay)
// and the touched-row density floor projection. Learning rates and decay are read from a device vector so the step
// can be captured in a CUDA graph: hyper = [lr_density, lr_R, wd_R, lr_S, wd_S, lr_residual, wd_residual].
// the Adam moments (exp_avg, exp_avg_sq) may be stored as float32 or bfloat16 (ADAM_STATE_DTYPE); the update
// arithmetic is float32 either way, parameters, gradients and row steps stay float32.
namespace {
template <typename M>
struct RowFieldT {
    float* parameter; const float* gradient; M* exp_avg; M* exp_avg_sq; float* row_step;
};
__device__ __forceinline__ float load_moment(const float v) { return v; }
__device__ __forceinline__ float load_moment(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void store_moment(float* p, const float v) { *p = v; }
__device__ __forceinline__ void store_moment(__nv_bfloat16* p, const float v) { *p = __float2bfloat16_rn(v); }

__global__ void row_compact_kernel(const bool* __restrict__ touch, const float* __restrict__ grad_r,
                                   const float* __restrict__ grad_s, const int64_t rows,
                                   int32_t* __restrict__ list, int32_t* __restrict__ count) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool touched = false, active = false;
    if (row < rows) {
        touched = touch[row];
        active = touched;
        if (!active && grad_r != nullptr)
            active = grad_r[3*row] != 0.f || grad_r[3*row+1] != 0.f || grad_r[3*row+2] != 0.f;
        if (!active && grad_s != nullptr) active = grad_s[row] != 0.f;
    }
    const unsigned ballot = __ballot_sync(0xffffffffu, active);
    if (ballot == 0u) return;
    const int lane = threadIdx.x & 31;
    int base = 0;
    if (lane == __ffs(ballot) - 1) base = atomicAdd(count, __popc(ballot));
    base = __shfl_sync(0xffffffffu, base, __ffs(ballot) - 1);
    if (active)
        list[base + __popc(ballot & ((1u << lane) - 1u))] = static_cast<int32_t>(row) | (touched ? INT32_MIN : 0);
}

template <typename M>
__device__ __forceinline__ void adamw_decay_element(const RowFieldT<M>& f, const int64_t row, const int64_t offset,
                                                    const float lr, const float decay, const float beta1,
                                                    const float beta2, const float eps, const float one_minus_beta1,
                                                    const float one_minus_beta2) {
    const float next_step = f.row_step[row] + 1.0f;
    const float bias_correction1 = 1.0f - powf(beta1, next_step);
    const float bias_correction2_sqrt = sqrtf(1.0f - powf(beta2, next_step));
    const float grad = f.gradient[offset];
    const float next_avg = beta1 * load_moment(f.exp_avg[offset]) + one_minus_beta1 * grad;
    const float next_avg_sq = beta2 * load_moment(f.exp_avg_sq[offset]) + one_minus_beta2 * grad * grad;
    float value = f.parameter[offset] * (1.0f - lr * decay);
    const float denominator = sqrtf(next_avg_sq) / bias_correction2_sqrt + eps;
    value -= (lr / bias_correction1) * next_avg / denominator;
    f.parameter[offset] = value;
    store_moment(f.exp_avg + offset, next_avg);
    store_moment(f.exp_avg_sq + offset, next_avg_sq);
}

// Residual channels, one thread per (listed row, channel): reads the old row step; the row kernel advances it.
template <typename M>
__global__ void row_residual_adamw_kernel(
    const int32_t* __restrict__ list, const int32_t* __restrict__ count, const float* __restrict__ hyper,
    RowFieldT<M> residual, const int channels, const float beta1, const float beta2, const float eps, const float c1,
    const float c2
) {
    const int64_t total = static_cast<int64_t>(*count) * channels;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t element = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; element < total;
         element += stride) {
        const int32_t entry = list[element / channels];
        if (entry >= 0) continue;  // listed for R/S only
        const int64_t row = entry & INT32_MAX;
        adamw_decay_element(residual, row, row*channels + element % channels, hyper[5], hyper[6], beta1, beta2, eps,
                            c1, c2);
    }
}

// log R (3 channels), log S and density, one thread per listed row; advances the residual row step afterwards.
template <typename M>
__global__ void row_field_adamw_kernel(
    const int32_t* __restrict__ list, const int32_t* __restrict__ count, const float* __restrict__ hyper,
    RowFieldT<M> residual, RowFieldT<M> albedo, RowFieldT<M> shading, RowFieldT<M> density,
    const float field_beta1, const float field_beta2, const float field_eps, const float field_c1, const float field_c2,
    const float density_beta1, const float density_beta2, const float density_eps, const float density_c1,
    const float density_c2, const float density_floor
) {
    const int total = *count;
    const int stride = gridDim.x * blockDim.x;
    for (int item = blockIdx.x * blockDim.x + threadIdx.x; item < total; item += stride) {
        const int32_t entry = list[item];
        const bool touched = entry < 0;
        const int64_t row = entry & INT32_MAX;
        if (albedo.parameter != nullptr) {
            for (int c = 0; c < 3; ++c)
                adamw_decay_element(albedo, row, row*3 + c, hyper[1], hyper[2], field_beta1, field_beta2, field_eps,
                                    field_c1, field_c2);
            albedo.row_step[row] += 1.0f;
        }
        if (shading.parameter != nullptr) {
            adamw_decay_element(shading, row, row, hyper[3], hyper[4], field_beta1, field_beta2, field_eps,
                                field_c1, field_c2);
            shading.row_step[row] += 1.0f;
        }
        if (!touched) continue;
        if (residual.parameter != nullptr) residual.row_step[row] += 1.0f;
        if (density.parameter != nullptr) {
            const float g = density.gradient[row], a = load_moment(density.exp_avg[row]);
            const float m = density_c1 < 0.5f ? fmaf(density_c1, g - a, a) : fmaf(-density_beta1, g - a, g);
            const float v = fmaf(density_c2 * g, g, density_beta2 * load_moment(density.exp_avg_sq[row]));
            const float t = density.row_step[row] + 1.0f;
            const float denom = (sqrtf(v) / sqrtf(1.0f - powf(density_beta2, t)) + density_eps)
                               * (1.0f - powf(density_beta1, t));
            const float value = fmaf(-hyper[0], m / denom, density.parameter[row]);
            density.parameter[row] = fmaxf(value, density_floor);
            store_moment(density.exp_avg + row, m); store_moment(density.exp_avg_sq + row, v);
            density.row_step[row] = t;
        }
    }
}

template <typename M>
RowFieldT<M> make_row_field(const std::vector<torch::Tensor>& state, const int64_t rows, const int64_t width,
                            const char* name, const torch::ScalarType moment_type) {
    if (state.empty()) return RowFieldT<M>{nullptr, nullptr, nullptr, nullptr, nullptr};
    TORCH_CHECK(state.size() == 5, name, ": expected (parameter, grad, exp_avg, exp_avg_sq, row_step)");
    for (int i = 0; i < 5; ++i) {
        const auto& tensor = state[i];
        const auto expected = (i == 2 || i == 3) ? moment_type : torch::kFloat32;
        TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() && tensor.scalar_type() == expected,
                    name, ": contiguous CUDA tensors required (float32; moments float32 or bfloat16, all fields alike)");
        TORCH_CHECK(tensor.size(0) == rows, name, ": row count mismatch");
        TORCH_CHECK(i == 4 ? tensor.numel() == rows : tensor.numel() == rows * width, name, ": shape mismatch");
    }
    return RowFieldT<M>{state[0].data_ptr<float>(), state[1].data_ptr<float>(),
                        reinterpret_cast<M*>(state[2].data_ptr()), reinterpret_cast<M*>(state[3].data_ptr()),
                        state[4].data_ptr<float>()};
}

template <typename M>
void launch_fused_row_adamw(
    torch::Tensor& touch, const std::vector<torch::Tensor>& residual, const std::vector<torch::Tensor>& albedo,
    const std::vector<torch::Tensor>& shading, const std::vector<torch::Tensor>& density, torch::Tensor& hyper,
    torch::Tensor& list, torch::Tensor& count, const std::vector<double>& field_adam,
    const std::vector<double>& density_adam, const std::vector<double>& residual_adam, const double density_floor,
    const torch::ScalarType moment_type
) {
    const int64_t rows = touch.size(0);
    const int channels = residual.empty() ? 27 : static_cast<int>(residual[0].size(1));
    const RowFieldT<M> r = make_row_field<M>(residual, rows, channels, "residual", moment_type);
    const RowFieldT<M> a = make_row_field<M>(albedo, rows, 3, "albedo", moment_type);
    const RowFieldT<M> s = make_row_field<M>(shading, rows, 1, "shading", moment_type);
    const RowFieldT<M> d = make_row_field<M>(density, rows, 1, "density", moment_type);
    if (rows == 0) return;
    c10::cuda::CUDAGuard guard(touch.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_CUDA_CHECK(cudaMemsetAsync(count.data_ptr<int32_t>(), 0, sizeof(int32_t), stream));
    row_compact_kernel<<<static_cast<unsigned int>((rows + 255) / 256), 256, 0, stream>>>(
        touch.data_ptr<bool>(), a.gradient, s.gradient, rows, list.data_ptr<int32_t>(), count.data_ptr<int32_t>());
    AT_CUDA_CHECK(cudaGetLastError());
    // Fixed launch sizes (the row count stays on the device): grid-stride loops over the listed rows.
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    if (r.parameter != nullptr) {
        row_residual_adamw_kernel<M><<<sms * 16, 256, 0, stream>>>(
            list.data_ptr<int32_t>(), count.data_ptr<int32_t>(), hyper.data_ptr<float>(), r, channels,
            residual_adam[0], residual_adam[1], residual_adam[2], 1.0 - residual_adam[0], 1.0 - residual_adam[1]);
        AT_CUDA_CHECK(cudaGetLastError());
    }
    row_field_adamw_kernel<M><<<sms * 8, 256, 0, stream>>>(
        list.data_ptr<int32_t>(), count.data_ptr<int32_t>(), hyper.data_ptr<float>(), r, a, s, d,
        field_adam[0], field_adam[1], field_adam[2], 1.0 - field_adam[0], 1.0 - field_adam[1],
        density_adam[0], density_adam[1], density_adam[2], 1.0 - density_adam[0], 1.0 - density_adam[1],
        static_cast<float>(density_floor));
    AT_CUDA_CHECK(cudaGetLastError());
}
}  // namespace

void fused_row_adamw_step_cuda(
    torch::Tensor& touch, std::vector<torch::Tensor> residual, std::vector<torch::Tensor> albedo,
    std::vector<torch::Tensor> shading, std::vector<torch::Tensor> density, torch::Tensor& hyper,
    torch::Tensor& list, torch::Tensor& count, std::vector<double> field_adam, std::vector<double> density_adam,
    std::vector<double> residual_adam, double density_floor
) {
    const int64_t rows = touch.size(0);
    TORCH_CHECK(touch.is_cuda() && touch.is_contiguous() && touch.scalar_type() == torch::kBool && touch.dim() == 1,
                "touch must be a contiguous bool CUDA vector");
    TORCH_CHECK(rows < INT32_MAX, "row count exceeds the int32 row list");
    TORCH_CHECK(hyper.is_cuda() && hyper.scalar_type() == torch::kFloat32 && hyper.numel() >= 7, "hyper: float32[7]");
    TORCH_CHECK(list.is_cuda() && list.scalar_type() == torch::kInt32 && list.numel() >= rows, "list: int32[rows]");
    TORCH_CHECK(count.is_cuda() && count.scalar_type() == torch::kInt32 && count.numel() == 1, "count: int32[1]");
    TORCH_CHECK(field_adam.size() == 3 && density_adam.size() == 3 && residual_adam.size() == 3,
                "Adam settings are (beta1, beta2, eps)");
    // Moment storage type from the first present field (every field must use the same one).
    torch::ScalarType moment_type = torch::kFloat32;
    for (const auto* field : {&residual, &albedo, &shading, &density})
        if (!field->empty()) { moment_type = (*field)[2].scalar_type(); break; }
    TORCH_CHECK(moment_type == torch::kFloat32 || moment_type == torch::kBFloat16,
                "Adam moments must be float32 or bfloat16");
    if (moment_type == torch::kBFloat16)
        launch_fused_row_adamw<__nv_bfloat16>(touch, residual, albedo, shading, density, hyper, list, count,
                                              field_adam, density_adam, residual_adam, density_floor, moment_type);
    else
        launch_fused_row_adamw<float>(touch, residual, albedo, shading, density, hyper, list, count,
                                      field_adam, density_adam, residual_adam, density_floor, moment_type);
}
