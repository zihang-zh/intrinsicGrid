#include <stdint.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ int clamp_int(int value, int lower, int upper) {
    return value < lower ? lower : (value > upper ? upper : value);
}

__device__ __forceinline__ float clamp_float(
        float value, float lower, float upper) {
    return fminf(fmaxf(value, lower), upper);
}

__device__ __forceinline__ void atomic_max_float(
        float* address, float value) {
    int* address_as_int = reinterpret_cast<int*>(address);
    int old = *address_as_int;
    while (value > __int_as_float(old)) {
        const int assumed = old;
        old = atomicCAS(address_as_int, assumed, __float_as_int(value));
        if (old == assumed) {
            break;
        }
    }
}

__global__ void grid_weight_render_kernel(
        const float* __restrict__ origins,
        const float* __restrict__ dirs_grid,
        const float* __restrict__ sigma_grid,
        float* __restrict__ grid_weight_out,
        int32_t n_rays,
        int32_t grid_nx,
        int32_t grid_ny,
        int32_t grid_nz,
        float step_size,
        float stop_thresh,
        float near_clip,
        bool last_sample_opaque) {
    const int32_t ray_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_id >= n_rays) {
        return;
    }

    const float ox = origins[ray_id * 3 + 0];
    const float oy = origins[ray_id * 3 + 1];
    const float oz = origins[ray_id * 3 + 2];
    float dx = dirs_grid[ray_id * 3 + 0];
    float dy = dirs_grid[ray_id * 3 + 1];
    float dz = dirs_grid[ray_id * 3 + 2];

    const float dir_norm_sq = dx * dx + dy * dy + dz * dz;
    if (!(dir_norm_sq > 0.0f)) {
        return;
    }
    const float delta_scale = rsqrtf(dir_norm_sq);
    dx *= delta_scale;
    dy *= delta_scale;
    dz *= delta_scale;
    const float world_step = step_size * delta_scale;

    float t = near_clip;
    float tmax = 2.0e3f;
    const float upper[3] = {
        static_cast<float>(grid_nx) - 0.5f,
        static_cast<float>(grid_ny) - 0.5f,
        static_cast<float>(grid_nz) - 0.5f,
    };
    const float origin[3] = {ox, oy, oz};
    const float dir[3] = {dx, dy, dz};

#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        if (dir[axis] == 0.0f) {
            if (origin[axis] < -0.5f || origin[axis] > upper[axis]) {
                return;
            }
            continue;
        }
        const float invdir = 1.0f / dir[axis];
        const float t1 = (-0.5f - origin[axis]) * invdir;
        const float t2 = (upper[axis] - origin[axis]) * invdir;
        t = fmaxf(t, fminf(t1, t2));
        tmax = fminf(tmax, fmaxf(t1, t2));
    }
    if (t > tmax) {
        return;
    }

    const int32_t stride_x = grid_ny * grid_nz;
    const int32_t stride_y = grid_nz;
    float log_transmittance = 0.0f;

    while (t <= tmax && expf(log_transmittance) >= stop_thresh) {
        const float px = clamp_float(
            ox + t * dx, 0.0f, static_cast<float>(grid_nx - 1));
        const float py = clamp_float(
            oy + t * dy, 0.0f, static_cast<float>(grid_ny - 1));
        const float pz = clamp_float(
            oz + t * dz, 0.0f, static_cast<float>(grid_nz - 1));

        const int32_t x0 = clamp_int(
            static_cast<int32_t>(floorf(px)), 0, grid_nx - 2);
        const int32_t y0 = clamp_int(
            static_cast<int32_t>(floorf(py)), 0, grid_ny - 2);
        const int32_t z0 = clamp_int(
            static_cast<int32_t>(floorf(pz)), 0, grid_nz - 2);
        const float fx = px - static_cast<float>(x0);
        const float fy = py - static_cast<float>(y0);
        const float fz = pz - static_cast<float>(z0);

        const float wx[2] = {1.0f - fx, fx};
        const float wy[2] = {1.0f - fy, fy};
        const float wz[2] = {1.0f - fz, fz};

        float sigma = 0.0f;
#pragma unroll
        for (int ix = 0; ix < 2; ++ix) {
#pragma unroll
            for (int iy = 0; iy < 2; ++iy) {
#pragma unroll
                for (int iz = 0; iz < 2; ++iz) {
                    const int32_t grid_idx =
                        (x0 + ix) * stride_x
                        + (y0 + iy) * stride_y
                        + (z0 + iz);
                    sigma +=
                        wx[ix] * wy[iy] * wz[iz] * sigma_grid[grid_idx];
                }
            }
        }

        sigma = fmaxf(sigma, 0.0f);
        if (last_sample_opaque && t + step_size > tmax) {
            sigma += 1.0e9f;
        }

        if (sigma > 1.0e-8f) {
            const float log_att = -world_step * sigma;
            const float transmittance = expf(log_transmittance);
            const float weight =
                transmittance * (1.0f - expf(log_att));
            log_transmittance += log_att;

#pragma unroll
            for (int ix = 0; ix < 2; ++ix) {
#pragma unroll
                for (int iy = 0; iy < 2; ++iy) {
#pragma unroll
                    for (int iz = 0; iz < 2; ++iz) {
                        const int32_t grid_idx =
                            (x0 + ix) * stride_x
                            + (y0 + iy) * stride_y
                            + (z0 + iz);
                        atomic_max_float(
                            grid_weight_out + grid_idx, weight);
                    }
                }
            }
        }

        t += step_size;
    }
}

__global__ void observed_chroma_cache_kernel(
        const float* __restrict__ origins,
        const float* __restrict__ dirs_grid,
        const float* __restrict__ foreground_feature,
        const float* __restrict__ ray_confidence,
        const float* __restrict__ ray_iw,
        const int32_t* __restrict__ links,
        const float* __restrict__ sigma_data,
        float* __restrict__ feature_sum,
        float* __restrict__ weight_sum,
        float* __restrict__ iw_sum,
        int32_t* __restrict__ view_count,
        int32_t* __restrict__ dominant_rows,
        float* __restrict__ dominant_confidence,
        int32_t* __restrict__ dominant_sample_indices,
        float* __restrict__ dominant_weights,
        int32_t* __restrict__ dominant_corner_rows,
        float* __restrict__ dominant_corner_basis,
        float* __restrict__ valid_basis_mass,
        int32_t n_rays,
        int32_t grid_nx,
        int32_t grid_ny,
        int32_t grid_nz,
        float step_size,
        float stop_thresh,
        float near_clip,
        float min_sample_weight,
        float valid_basis_mass_min,
        bool all_valid_trilinear) {
    const int32_t ray_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_id >= n_rays) {
        return;
    }

    const float ox = origins[ray_id * 3 + 0];
    const float oy = origins[ray_id * 3 + 1];
    const float oz = origins[ray_id * 3 + 2];
    float dx = dirs_grid[ray_id * 3 + 0];
    float dy = dirs_grid[ray_id * 3 + 1];
    float dz = dirs_grid[ray_id * 3 + 2];

    const float dir_norm = sqrtf(dx * dx + dy * dy + dz * dz);
    if (!(dir_norm > 0.0f)) {
        return;
    }
    const float delta_scale = 1.0f / dir_norm;
    dx *= delta_scale;
    dy *= delta_scale;
    dz *= delta_scale;

    const float invx = dx == 0.0f ? 0.0f : 1.0f / dx;
    const float invy = dy == 0.0f ? 0.0f : 1.0f / dy;
    const float invz = dz == 0.0f ? 0.0f : 1.0f / dz;

    const float t1x = (-0.5f - ox) * invx;
    const float t1y = (-0.5f - oy) * invy;
    const float t1z = (-0.5f - oz) * invz;
    const float t2x = (static_cast<float>(grid_nx) - 0.5f - ox) * invx;
    const float t2y = (static_cast<float>(grid_ny) - 0.5f - oy) * invy;
    const float t2z = (static_cast<float>(grid_nz) - 0.5f - oz) * invz;

    float tx_min = dx == 0.0f ? -1.0e9f : fminf(t1x, t2x);
    float ty_min = dy == 0.0f ? -1.0e9f : fminf(t1y, t2y);
    float tz_min = dz == 0.0f ? -1.0e9f : fminf(t1z, t2z);
    float t = fmaxf(fmaxf(fmaxf(tx_min, ty_min), tz_min), near_clip);

    float tx_max = dx == 0.0f ? 1.0e9f : fmaxf(t1x, t2x);
    float ty_max = dy == 0.0f ? 1.0e9f : fmaxf(t1y, t2y);
    float tz_max = dz == 0.0f ? 1.0e9f : fmaxf(t1z, t2z);
    const float tmax = fminf(fminf(tx_max, ty_max), tz_max);
    if (t > tmax) {
        return;
    }

    const float feature_r = foreground_feature[ray_id * 3 + 0];
    const float feature_g = foreground_feature[ray_id * 3 + 1];
    const float feature_b = foreground_feature[ray_id * 3 + 2];
    const float confidence = fmaxf(ray_confidence[ray_id], 0.0f);
    const float intensity_reliability = ray_iw[ray_id];
    float log_transmittance = 0.0f;
    float best_weight = -1.0f;
    int32_t best_link = -1;
    int32_t best_sample_index = -1;
    int32_t best_corner_rows[8];
    float best_corner_basis[8];
#pragma unroll
    for (int corner = 0; corner < 8; ++corner) {
        best_corner_rows[corner] = -1;
        best_corner_basis[corner] = 0.0f;
    }
    int32_t sample_index = 0;

    while (t <= tmax && expf(log_transmittance) >= stop_thresh) {
        const float px = fminf(
            fmaxf(0.0f, __fadd_rn(ox, __fmul_rn(t, dx))),
            static_cast<float>(grid_nx - 1));
        const float py = fminf(
            fmaxf(0.0f, __fadd_rn(oy, __fmul_rn(t, dy))),
            static_cast<float>(grid_ny - 1));
        const float pz = fminf(
            fmaxf(0.0f, __fadd_rn(oz, __fmul_rn(t, dz))),
            static_cast<float>(grid_nz - 1));

        const int32_t x0 = clamp_int(static_cast<int32_t>(px), 0, grid_nx - 2);
        const int32_t y0 = clamp_int(static_cast<int32_t>(py), 0, grid_ny - 2);
        const int32_t z0 = clamp_int(static_cast<int32_t>(pz), 0, grid_nz - 2);
        const float fx = px - static_cast<float>(x0);
        const float fy = py - static_cast<float>(y0);
        const float fz = pz - static_cast<float>(z0);

        const float wx0 = 1.0f - fx;
        const float wy0 = 1.0f - fy;
        const float wz0 = 1.0f - fz;

        const int32_t idx000 = links[(x0 * grid_ny + y0) * grid_nz + z0];
        const int32_t idx001 = links[(x0 * grid_ny + y0) * grid_nz + z0 + 1];
        const int32_t idx010 = links[(x0 * grid_ny + y0 + 1) * grid_nz + z0];
        const int32_t idx011 = links[(x0 * grid_ny + y0 + 1) * grid_nz + z0 + 1];
        const int32_t idx100 = links[((x0 + 1) * grid_ny + y0) * grid_nz + z0];
        const int32_t idx101 = links[((x0 + 1) * grid_ny + y0) * grid_nz + z0 + 1];
        const int32_t idx110 = links[((x0 + 1) * grid_ny + y0 + 1) * grid_nz + z0];
        const int32_t idx111 = links[((x0 + 1) * grid_ny + y0 + 1) * grid_nz + z0 + 1];

        const int32_t corner_rows[8] = {
            idx000, idx001, idx010, idx011,
            idx100, idx101, idx110, idx111};
        const float corner_basis[8] = {
            wx0 * wy0 * wz0,
            wx0 * wy0 * fz,
            wx0 * fy * wz0,
            wx0 * fy * fz,
            fx * wy0 * wz0,
            fx * wy0 * fz,
            fx * fy * wz0,
            fx * fy * fz};

        float sigma = 0.0f;
        sigma += idx000 >= 0 ? wx0 * wy0 * wz0 * sigma_data[idx000] : 0.0f;
        sigma += idx001 >= 0 ? wx0 * wy0 * fz * sigma_data[idx001] : 0.0f;
        sigma += idx010 >= 0 ? wx0 * fy * wz0 * sigma_data[idx010] : 0.0f;
        sigma += idx011 >= 0 ? wx0 * fy * fz * sigma_data[idx011] : 0.0f;
        sigma += idx100 >= 0 ? fx * wy0 * wz0 * sigma_data[idx100] : 0.0f;
        sigma += idx101 >= 0 ? fx * wy0 * fz * sigma_data[idx101] : 0.0f;
        sigma += idx110 >= 0 ? fx * fy * wz0 * sigma_data[idx110] : 0.0f;
        sigma += idx111 >= 0 ? fx * fy * fz * sigma_data[idx111] : 0.0f;
        sigma = fmaxf(sigma, 0.0f);

        const float log_att = -step_size * sigma * delta_scale;
        const float sample_weight =
            expf(log_transmittance) * (1.0f - expf(log_att));

        const int32_t sx = x0 + (fx >= 0.5f ? 1 : 0);
        const int32_t sy = y0 + (fy >= 0.5f ? 1 : 0);
        const int32_t sz = z0 + (fz >= 0.5f ? 1 : 0);
        const int32_t sample_link =
            links[(sx * grid_ny + sy) * grid_nz + sz];
        // Strictly greater preserves the first marched sample on exact ties.
        // Do not filter invalid links or sub-threshold weights here: the
        // selected dominant sample has no runner-up fallback.
        if (sample_weight > best_weight) {
            best_weight = sample_weight;
            best_link = sample_link;
            best_sample_index = sample_index;
#pragma unroll
            for (int corner = 0; corner < 8; ++corner) {
                best_corner_rows[corner] = corner_rows[corner];
                best_corner_basis[corner] = corner_basis[corner];
            }
        }

        log_transmittance += log_att;
        t += step_size;
        ++sample_index;
    }

    const bool nearest_accepted =
        best_link >= 0 && best_weight > min_sample_weight;
    if (best_weight > min_sample_weight) {
        float mass = 0.0f;
#pragma unroll
        for (int corner = 0; corner < 8; ++corner) {
            const int output_index = ray_id * 8 + corner;
            dominant_corner_rows[output_index] = best_corner_rows[corner];
            dominant_corner_basis[output_index] = best_corner_basis[corner];
            if (best_corner_rows[corner] >= 0) {
                mass += best_corner_basis[corner];
            }
        }
        dominant_rows[ray_id] = best_link;
        dominant_weights[ray_id] = best_weight;
        valid_basis_mass[ray_id] = mass;
        const bool accepted = all_valid_trilinear
            ? mass >= valid_basis_mass_min
            : nearest_accepted;
        if (accepted) {
            const float base_write_weight = confidence * best_weight;
            dominant_sample_indices[ray_id] = best_sample_index;
            dominant_confidence[ray_id] = base_write_weight;
            if (base_write_weight > 0.0f) {
                if (all_valid_trilinear) {
#pragma unroll
                    for (int corner = 0; corner < 8; ++corner) {
                        const int32_t row = best_corner_rows[corner];
                        const float basis = best_corner_basis[corner];
                        if (row >= 0 && basis > 0.0f) {
                            const float write_weight = base_write_weight * basis;
                            const int32_t base = row * 3;
                            atomicAdd(
                                feature_sum + base + 0,
                                feature_r * write_weight);
                            atomicAdd(
                                feature_sum + base + 1,
                                feature_g * write_weight);
                            atomicAdd(
                                feature_sum + base + 2,
                                feature_b * write_weight);
                            atomicAdd(weight_sum + row, write_weight);
                            atomicAdd(
                                iw_sum + row,
                                intensity_reliability * write_weight);
                            atomicAdd(view_count + row, 1);
                        }
                    }
                } else {
                    const int32_t base = best_link * 3;
                    atomicAdd(
                        feature_sum + base + 0,
                        feature_r * base_write_weight);
                    atomicAdd(
                        feature_sum + base + 1,
                        feature_g * base_write_weight);
                    atomicAdd(
                        feature_sum + base + 2,
                        feature_b * base_write_weight);
                    atomicAdd(weight_sum + best_link, base_write_weight);
                }
            }
        }
    }
}

}  // namespace

void grid_weight_render_forward(
        torch::Tensor origins,
        torch::Tensor dirs_grid,
        torch::Tensor sigma_grid,
        torch::Tensor grid_weight_out,
        double step_size,
        double stop_thresh,
        double near_clip,
        bool last_sample_opaque) {
    TORCH_CHECK(origins.is_cuda(), "origins must be CUDA");
    TORCH_CHECK(dirs_grid.is_cuda(), "dirs_grid must be CUDA");
    TORCH_CHECK(sigma_grid.is_cuda(), "sigma_grid must be CUDA");
    TORCH_CHECK(grid_weight_out.is_cuda(), "grid_weight_out must be CUDA");
    TORCH_CHECK(
        origins.scalar_type() == torch::kFloat32,
        "origins must be float32");
    TORCH_CHECK(
        dirs_grid.scalar_type() == torch::kFloat32,
        "dirs_grid must be float32");
    TORCH_CHECK(
        sigma_grid.scalar_type() == torch::kFloat32,
        "sigma_grid must be float32");
    TORCH_CHECK(
        grid_weight_out.scalar_type() == torch::kFloat32,
        "grid_weight_out must be float32");
    TORCH_CHECK(
        origins.dim() == 2 && origins.size(1) == 3,
        "origins must have shape (N, 3)");
    TORCH_CHECK(
        dirs_grid.dim() == 2 && dirs_grid.size(1) == 3,
        "dirs_grid must have shape (N, 3)");
    TORCH_CHECK(
        origins.size(0) == dirs_grid.size(0),
        "origins and dirs_grid batch sizes must match");
    TORCH_CHECK(sigma_grid.dim() == 3, "sigma_grid must be 3D");
    TORCH_CHECK(
        sigma_grid.size(0) >= 2
            && sigma_grid.size(1) >= 2
            && sigma_grid.size(2) >= 2,
        "sigma_grid dimensions must all be at least 2");
    TORCH_CHECK(
        sigma_grid.sizes() == grid_weight_out.sizes(),
        "sigma_grid and grid_weight_out shapes must match");
    TORCH_CHECK(
        origins.get_device() == dirs_grid.get_device()
            && origins.get_device() == sigma_grid.get_device()
            && origins.get_device() == grid_weight_out.get_device(),
        "all tensors must be on the same CUDA device");
    TORCH_CHECK(step_size > 0.0, "step_size must be positive");
    TORCH_CHECK(
        stop_thresh >= 0.0 && stop_thresh <= 1.0,
        "stop_thresh must be in [0, 1]");
    TORCH_CHECK(near_clip >= 0.0, "near_clip must be non-negative");
    TORCH_CHECK(
        grid_weight_out.is_contiguous(),
        "grid_weight_out must be contiguous");

    const int32_t n_rays = static_cast<int32_t>(origins.size(0));
    if (n_rays == 0) {
        return;
    }

    auto origins_c = origins.contiguous();
    auto dirs_grid_c = dirs_grid.contiguous();
    auto sigma_grid_c = sigma_grid.contiguous();

    c10::cuda::CUDAGuard device_guard(origins.device());
    const int blocks = (n_rays + kThreads - 1) / kThreads;
    grid_weight_render_kernel<<<
        blocks,
        kThreads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
        origins_c.data_ptr<float>(),
        dirs_grid_c.data_ptr<float>(),
        sigma_grid_c.data_ptr<float>(),
        grid_weight_out.data_ptr<float>(),
        n_rays,
        static_cast<int32_t>(sigma_grid.size(0)),
        static_cast<int32_t>(sigma_grid.size(1)),
        static_cast<int32_t>(sigma_grid.size(2)),
        static_cast<float>(step_size),
        static_cast<float>(stop_thresh),
        static_cast<float>(near_clip),
        last_sample_opaque);
    AT_CUDA_CHECK(cudaGetLastError());
}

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
        bool all_valid_trilinear) {
    TORCH_CHECK(origins.is_cuda(), "origins must be CUDA");
    TORCH_CHECK(dirs_grid.is_cuda(), "dirs_grid must be CUDA");
    TORCH_CHECK(foreground_feature.is_cuda(), "foreground_feature must be CUDA");
    TORCH_CHECK(ray_confidence.is_cuda(), "ray_confidence must be CUDA");
    TORCH_CHECK(ray_iw.is_cuda(), "ray_iw must be CUDA");
    TORCH_CHECK(links.is_cuda(), "links must be CUDA");
    TORCH_CHECK(sigma_data.is_cuda(), "sigma_data must be CUDA");
    TORCH_CHECK(feature_sum.is_cuda(), "feature_sum must be CUDA");
    TORCH_CHECK(weight_sum.is_cuda(), "weight_sum must be CUDA");
    TORCH_CHECK(iw_sum.is_cuda(), "iw_sum must be CUDA");
    TORCH_CHECK(view_count.is_cuda(), "view_count must be CUDA");
    TORCH_CHECK(dominant_rows.is_cuda(), "dominant_rows must be CUDA");
    TORCH_CHECK(dominant_confidence.is_cuda(), "dominant_confidence must be CUDA");
    TORCH_CHECK(dominant_sample_indices.is_cuda(), "dominant_sample_indices must be CUDA");
    TORCH_CHECK(dominant_weights.is_cuda(), "dominant_weights must be CUDA");
    TORCH_CHECK(dominant_corner_rows.is_cuda(), "dominant_corner_rows must be CUDA");
    TORCH_CHECK(dominant_corner_basis.is_cuda(), "dominant_corner_basis must be CUDA");
    TORCH_CHECK(valid_basis_mass.is_cuda(), "valid_basis_mass must be CUDA");
    TORCH_CHECK(origins.scalar_type() == torch::kFloat32, "origins must be float32");
    TORCH_CHECK(dirs_grid.scalar_type() == torch::kFloat32, "dirs_grid must be float32");
    TORCH_CHECK(foreground_feature.scalar_type() == torch::kFloat32, "foreground_feature must be float32");
    TORCH_CHECK(ray_confidence.scalar_type() == torch::kFloat32, "ray_confidence must be float32");
    TORCH_CHECK(ray_iw.scalar_type() == torch::kFloat32, "ray_iw must be float32");
    TORCH_CHECK(links.scalar_type() == torch::kInt32, "links must be int32");
    TORCH_CHECK(sigma_data.scalar_type() == torch::kFloat32, "sigma_data must be float32");
    TORCH_CHECK(feature_sum.scalar_type() == torch::kFloat32, "feature_sum must be float32");
    TORCH_CHECK(weight_sum.scalar_type() == torch::kFloat32, "weight_sum must be float32");
    TORCH_CHECK(iw_sum.scalar_type() == torch::kFloat32, "iw_sum must be float32");
    TORCH_CHECK(view_count.scalar_type() == torch::kInt32, "view_count must be int32");
    TORCH_CHECK(dominant_rows.scalar_type() == torch::kInt32, "dominant_rows must be int32");
    TORCH_CHECK(dominant_confidence.scalar_type() == torch::kFloat32, "dominant_confidence must be float32");
    TORCH_CHECK(dominant_sample_indices.scalar_type() == torch::kInt32, "dominant_sample_indices must be int32");
    TORCH_CHECK(dominant_weights.scalar_type() == torch::kFloat32, "dominant_weights must be float32");
    TORCH_CHECK(dominant_corner_rows.scalar_type() == torch::kInt32, "dominant_corner_rows must be int32");
    TORCH_CHECK(dominant_corner_basis.scalar_type() == torch::kFloat32, "dominant_corner_basis must be float32");
    TORCH_CHECK(valid_basis_mass.scalar_type() == torch::kFloat32, "valid_basis_mass must be float32");
    TORCH_CHECK(origins.dim() == 2 && origins.size(1) == 3,
                "origins must have shape (N, 3)");
    TORCH_CHECK(dirs_grid.dim() == 2 && dirs_grid.size(1) == 3,
                "dirs_grid must have shape (N, 3)");
    TORCH_CHECK(foreground_feature.dim() == 2 && foreground_feature.size(1) == 3,
                "foreground_feature must have shape (N, 3)");
    TORCH_CHECK(ray_confidence.dim() == 2 && ray_confidence.size(1) == 1,
                "ray_confidence must have shape (N, 1)");
    TORCH_CHECK(ray_iw.dim() == 2 && ray_iw.size(1) == 1,
                "ray_iw must have shape (N, 1)");
    TORCH_CHECK(origins.size(0) == dirs_grid.size(0)
                && origins.size(0) == foreground_feature.size(0)
                && origins.size(0) == ray_confidence.size(0)
                && origins.size(0) == ray_iw.size(0),
                "observed-cache ray tensor batch sizes must match");
    TORCH_CHECK(links.dim() == 3, "links must be 3D");
    TORCH_CHECK(links.size(0) >= 2 && links.size(1) >= 2 && links.size(2) >= 2,
                "links dimensions must all be at least 2");
    TORCH_CHECK(sigma_data.dim() == 2 && sigma_data.size(1) == 1,
                "sigma_data must have shape (capacity, 1)");
    TORCH_CHECK(feature_sum.dim() == 2 && feature_sum.size(1) == 3,
                "feature_sum must have shape (capacity, 3)");
    TORCH_CHECK(weight_sum.dim() == 2 && weight_sum.size(1) == 1,
                "weight_sum must have shape (capacity, 1)");
    TORCH_CHECK(iw_sum.dim() == 2 && iw_sum.size(1) == 1,
                "iw_sum must have shape (capacity, 1)");
    TORCH_CHECK(view_count.dim() == 2 && view_count.size(1) == 1,
                "view_count must have shape (capacity, 1)");
    TORCH_CHECK(sigma_data.size(0) == feature_sum.size(0)
                && sigma_data.size(0) == weight_sum.size(0)
                && sigma_data.size(0) == iw_sum.size(0)
                && sigma_data.size(0) == view_count.size(0),
                "observed-cache accumulator capacities must match");
    TORCH_CHECK(dominant_rows.dim() == 1 && dominant_rows.size(0) == origins.size(0),
                "dominant_rows must have shape (N,)");
    TORCH_CHECK(dominant_confidence.dim() == 2 && dominant_confidence.size(0) == origins.size(0)
                && dominant_confidence.size(1) == 1,
                "dominant_confidence must have shape (N, 1)");
    TORCH_CHECK(dominant_sample_indices.dim() == 1
                && dominant_sample_indices.size(0) == origins.size(0),
                "dominant_sample_indices must have shape (N,)");
    TORCH_CHECK(dominant_weights.dim() == 2
                && dominant_weights.size(0) == origins.size(0)
                && dominant_weights.size(1) == 1,
                "dominant_weights must have shape (N, 1)");
    TORCH_CHECK(dominant_corner_rows.dim() == 2
                && dominant_corner_rows.size(0) == origins.size(0)
                && dominant_corner_rows.size(1) == 8,
                "dominant_corner_rows must have shape (N, 8)");
    TORCH_CHECK(dominant_corner_basis.dim() == 2
                && dominant_corner_basis.size(0) == origins.size(0)
                && dominant_corner_basis.size(1) == 8,
                "dominant_corner_basis must have shape (N, 8)");
    TORCH_CHECK(valid_basis_mass.dim() == 2
                && valid_basis_mass.size(0) == origins.size(0)
                && valid_basis_mass.size(1) == 1,
                "valid_basis_mass must have shape (N, 1)");
    TORCH_CHECK(origins.get_device() == dirs_grid.get_device()
                && origins.get_device() == foreground_feature.get_device()
                && origins.get_device() == ray_confidence.get_device()
                && origins.get_device() == ray_iw.get_device()
                && origins.get_device() == links.get_device()
                && origins.get_device() == sigma_data.get_device()
                && origins.get_device() == feature_sum.get_device()
                && origins.get_device() == weight_sum.get_device()
                && origins.get_device() == iw_sum.get_device()
                && origins.get_device() == view_count.get_device()
                && origins.get_device() == dominant_rows.get_device()
                && origins.get_device() == dominant_confidence.get_device()
                && origins.get_device() == dominant_sample_indices.get_device()
                && origins.get_device() == dominant_weights.get_device()
                && origins.get_device() == dominant_corner_rows.get_device()
                && origins.get_device() == dominant_corner_basis.get_device()
                && origins.get_device() == valid_basis_mass.get_device(),
                "all tensors must be on the same CUDA device");
    TORCH_CHECK(feature_sum.is_contiguous(), "feature_sum must be contiguous");
    TORCH_CHECK(weight_sum.is_contiguous(), "weight_sum must be contiguous");
    TORCH_CHECK(iw_sum.is_contiguous(), "iw_sum must be contiguous");
    TORCH_CHECK(view_count.is_contiguous(), "view_count must be contiguous");
    TORCH_CHECK(dominant_rows.is_contiguous(), "dominant_rows must be contiguous");
    TORCH_CHECK(dominant_confidence.is_contiguous(), "dominant_confidence must be contiguous");
    TORCH_CHECK(dominant_sample_indices.is_contiguous(), "dominant_sample_indices must be contiguous");
    TORCH_CHECK(dominant_weights.is_contiguous(), "dominant_weights must be contiguous");
    TORCH_CHECK(dominant_corner_rows.is_contiguous(), "dominant_corner_rows must be contiguous");
    TORCH_CHECK(dominant_corner_basis.is_contiguous(), "dominant_corner_basis must be contiguous");
    TORCH_CHECK(valid_basis_mass.is_contiguous(), "valid_basis_mass must be contiguous");
    TORCH_CHECK(step_size > 0.0, "step_size must be positive");
    TORCH_CHECK(stop_thresh >= 0.0 && stop_thresh <= 1.0,
                "stop_thresh must be in [0, 1]");
    TORCH_CHECK(near_clip >= 0.0, "near_clip must be non-negative");
    TORCH_CHECK(min_sample_weight >= 0.0,
                "min_sample_weight must be non-negative");
    TORCH_CHECK(valid_basis_mass_min >= 0.0 && valid_basis_mass_min <= 1.0,
                "valid_basis_mass_min must be in [0, 1]");

    const int32_t n_rays = static_cast<int32_t>(origins.size(0));
    if (n_rays == 0) {
        return;
    }

    auto origins_c = origins.contiguous();
    auto dirs_grid_c = dirs_grid.contiguous();
    auto foreground_feature_c = foreground_feature.contiguous();
    auto ray_confidence_c = ray_confidence.contiguous();
    auto ray_iw_c = ray_iw.contiguous();
    auto links_c = links.contiguous();
    auto sigma_data_c = sigma_data.contiguous();

    c10::cuda::CUDAGuard device_guard(origins.device());
    const int blocks = (n_rays + kThreads - 1) / kThreads;
    observed_chroma_cache_kernel<<<
        blocks,
        kThreads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
        origins_c.data_ptr<float>(),
        dirs_grid_c.data_ptr<float>(),
        foreground_feature_c.data_ptr<float>(),
        ray_confidence_c.data_ptr<float>(),
        ray_iw_c.data_ptr<float>(),
        links_c.data_ptr<int32_t>(),
        sigma_data_c.data_ptr<float>(),
        feature_sum.data_ptr<float>(),
        weight_sum.data_ptr<float>(),
        iw_sum.data_ptr<float>(),
        view_count.data_ptr<int32_t>(),
        dominant_rows.data_ptr<int32_t>(),
        dominant_confidence.data_ptr<float>(),
        dominant_sample_indices.data_ptr<int32_t>(),
        dominant_weights.data_ptr<float>(),
        dominant_corner_rows.data_ptr<int32_t>(),
        dominant_corner_basis.data_ptr<float>(),
        valid_basis_mass.data_ptr<float>(),
        n_rays,
        static_cast<int32_t>(links.size(0)),
        static_cast<int32_t>(links.size(1)),
        static_cast<int32_t>(links.size(2)),
        static_cast<float>(step_size),
        static_cast<float>(stop_thresh),
        static_cast<float>(near_clip),
        static_cast<float>(min_sample_weight),
        static_cast<float>(valid_basis_mass_min),
        all_valid_trilinear);
    AT_CUDA_CHECK(cudaGetLastError());
}
