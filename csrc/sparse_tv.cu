// Plenoxels sparse total variation (igrid.model tv_grad_sparse) for density and an OPTIONAL colour field in ONE launch
// over ONE block of cells. Thread = (cell, channel); channel 0 is density (sigma_data, 1 column), channels 1..C are the
// optional colour field, so consecutive threads read
// consecutive coefficients of the same row. Without a colour field (lambda_color = 0 or an empty tensor) each cell is
// one thread (density only, the default for the decomposition pipeline).
// For a cell (x, y, z) and channel c with forward differences to +x/+y/+z (missing or out-of-range value = 0):
// g = scale_c / sqrt(1e-9 + dx^2 + dy^2 + dz^2), centre -= g (sx dx + sy dy + sz dz), +x += g sx dx,...
// with (sx, sy, sz) = (nx, ny, nz) / 256 and scale_c = lambda_c / n_cells, exactly as Plenoxels. Rows receiving a
// gradient are marked in the sparse update mask. All row and element indices are 64-bit.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
constexpr int kThreads = 256;

__device__ __forceinline__ float value_at(const float* __restrict__ data, int64_t row, int64_t width, int64_t col) {
    return row >= 0 ? data[row * width + col] : 0.f;
}

__device__ __forceinline__ void add_grad(float* __restrict__ grad, bool* __restrict__ mask, int64_t row, int64_t width,
                                         int64_t col, float value) {
    if (row >= 0 && value != 0.f) {
        atomicAdd(grad + row * width + col, value);
        if (mask != nullptr) mask[row] = true;
    }
}

__global__ void tv_kernel(const int32_t* __restrict__ links, int64_t nx, int64_t ny, int64_t nz,
                          int64_t start, int64_t n_cells, int64_t channels,
                          const float* __restrict__ sigma, float* __restrict__ grad_sigma, float scale_sigma,
                          const float* __restrict__ color, float* __restrict__ grad_color, float scale_color,
                          float sx, float sy, float sz, bool* __restrict__ mask) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t lanes = channels + 1;
    if (tid >= n_cells * lanes) return;
    const int64_t total = nx * ny * nz;
    const int64_t cell = (start + tid / lanes) % total;
    const int64_t ch = tid % lanes;
    const bool dens = ch == 0;
    if (dens ? scale_sigma == 0.f : scale_color == 0.f) return;
    const int64_t z = cell % nz, y = (cell / nz) % ny, x = cell / (ny * nz);
    const int64_t l000 = links[cell];
    const int64_t l001 = z + 1 < nz ? links[cell + 1] : -1;
    const int64_t l010 = y + 1 < ny ? links[cell + nz] : -1;
    const int64_t l100 = x + 1 < nx ? links[cell + ny * nz] : -1;
    if (l000 < 0 && l001 < 0 && l010 < 0 && l100 < 0) return;
    const float* data = dens ? sigma : color;
    float* grad = dens ? grad_sigma : grad_color;
    const int64_t width = dens ? 1 : channels, col = dens ? 0 : ch - 1;
    const float v000 = value_at(data, l000, width, col);
    float dx = value_at(data, l100, width, col) - v000;
    float dy = value_at(data, l010, width, col) - v000;
    float dz = value_at(data, l001, width, col) - v000;
    const float g = (dens ? scale_sigma : scale_color) * rsqrtf(1e-9f + dx * dx + dy * dy + dz * dz);
    dx *= sx * g; dy *= sy * g; dz *= sz * g;
    add_grad(grad, mask, l000, width, col, -(dx + dy + dz));
    add_grad(grad, mask, l001, width, col, dz);
    add_grad(grad, mask, l010, width, col, dy);
    add_grad(grad, mask, l100, width, col, dx);
}
}  // namespace

void sparse_tv(torch::Tensor links, int64_t start, int64_t n_cells,
               torch::Tensor sigma, torch::Tensor grad_sigma, double lambda_sigma,
               torch::Tensor color, torch::Tensor grad_color, double lambda_color, torch::Tensor mask) {
    TORCH_CHECK(links.is_cuda() && links.dim() == 3 && links.scalar_type() == torch::kInt32 && links.is_contiguous(),
                "links: contiguous int32 CUDA (nx, ny, nz)");
    const bool use_color = lambda_color != 0. && color.numel() > 0;
    for (auto t : {sigma, grad_sigma})
        TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.scalar_type() == torch::kFloat32 && t.is_contiguous(),
                    "density and gradient: contiguous float32 CUDA (rows, 1)");
    TORCH_CHECK(sigma.size(1) == 1 && grad_sigma.sizes() == sigma.sizes(), "density shape mismatch");
    if (use_color) {
        for (auto t : {color, grad_color})
            TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.scalar_type() == torch::kFloat32 && t.is_contiguous(),
                        "colour field and gradient: contiguous float32 CUDA (rows, channels)");
        TORCH_CHECK(grad_color.sizes() == color.sizes() && color.size(0) == sigma.size(0), "colour shape mismatch");
    }
    TORCH_CHECK(mask.numel() == 0 || (mask.is_cuda() && mask.scalar_type() == torch::kBool && mask.numel() == sigma.size(0)),
                "mask: empty or bool CUDA per row");
    c10::cuda::CUDAGuard guard(links.device());
    const int64_t nx = links.size(0), ny = links.size(1), nz = links.size(2), channels = use_color ? color.size(1) : 0;
    const int64_t threads = n_cells * (channels + 1);
    if (n_cells <= 0 || threads == 0) return;
    const int64_t blocks = (threads + kThreads - 1) / kThreads;
    tv_kernel<<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        links.data_ptr<int32_t>(), nx, ny, nz, start, n_cells, channels,
        sigma.data_ptr<float>(), grad_sigma.data_ptr<float>(), static_cast<float>(lambda_sigma / n_cells),
        use_color ? color.data_ptr<float>() : nullptr, use_color ? grad_color.data_ptr<float>() : nullptr,
        static_cast<float>(use_color ? lambda_color / n_cells : 0.),
        nx / 256.f, ny / 256.f, nz / 256.f, mask.numel() ? mask.data_ptr<bool>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void register_sparse_tv(pybind11::module_& m) { m.def("sparse_tv", &sparse_tv); }
