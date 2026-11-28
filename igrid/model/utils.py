"""Shared constants and helpers of the model: component modes, chromaticity constants, the DC-separated SH basis of
the residual, Morton codes and the NDC conversion."""

from typing import Union

import torch

# Component modes (SparseGrid.component_mode_id; the same constants in csrc/include/component_mode.h).
MODE_LOG_INTRINSIC = 8  # log R and log S, no residual (prefix before the residual is added)
MODE_LOG_INTRINSIC_RESIDUAL = 9  # plus the residual without its DC term (24 coefficients)
MODE_LOG_INTRINSIC_RESIDUAL_DC = 10  # plus the residual with DC (27 coefficients; final stage)
BASIS_TYPE_SH = 1  # basis type tag written to the checkpoints

# Observed-colour cache: the dominant foreground observation of each ray is spread to every valid trilinear corner.
OBSERVED_INTENSITY_CHANNEL_WEIGHTS = (0.299, 0.587, 0.114)
OBSERVED_INTENSITY_RELIABILITY_STRENGTH = 0.8
# 'working': the run's working RGB space.
OBSERVED_CHROMA_COLOR_SPACES = ("working", "linear", "srgb")


def dcsh9(dirs):
    """DC-separated SH basis (degree <= 2) of unit directions (..., 3) -> (..., 9), the residual basis of the
    renderer."""
    x, y, z = dirs.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    out = torch.empty((*dirs.shape[:-1], 9), device=dirs.device, dtype=dirs.dtype)
    out[..., 0] = 0.28209479177387814
    out[..., 1] = 1.7320508076 * y
    out[..., 2] = 1.7320508076 * z
    out[..., 3] = 1.7320508076 * x
    out[..., 4] = 3.8729833462 * xy
    out[..., 5] = 3.8729833462 * yz
    out[..., 6] = 1.1180339887 * (2 * zz - xx - yy)
    out[..., 7] = 3.8729833462 * xz
    out[..., 8] = 1.1180339887 * (xx - yy)
    return out


def is_pow2(x: int):
    return x > 0 and (x & (x - 1)) == 0


def _expand_bits(v):
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def morton_code_3(x, y, z):
    xx = _expand_bits(x)
    yy = _expand_bits(y)
    zz = _expand_bits(z)
    return (xx << 2) + (yy << 1) + zz


def gen_morton(D, device: Union[torch.device, str] = 'cpu', dtype=torch.long):
    assert is_pow2(D), "Morton code requires power of 2 reso"
    arr = torch.arange(D, device=device, dtype=dtype)
    X, Y, Z = torch.meshgrid(arr, arr, arr)
    mort = morton_code_3(X, Y, Z)
    return mort


def convert_to_ndc(origins, directions, ndc_coeffs, near: float = 1.0):
    """Convert a set of rays to NDC coordinates."""
    # Shift ray origins to the near plane.
    t = (near - origins[Ellipsis, 2]) / directions[Ellipsis, 2]
    origins = origins + t[Ellipsis, None] * directions

    dx, dy, dz = directions.unbind(-1)
    ox, oy, oz = origins.unbind(-1)

    # Projection
    o0 = ndc_coeffs[0] * (ox / oz)
    o1 = ndc_coeffs[1] * (oy / oz)
    o2 = 1 - 2 * near / oz

    d0 = ndc_coeffs[0] * (dx / dz - ox / oz)
    d1 = ndc_coeffs[1] * (dy / dz - oy / oz)
    d2 = 2 * near / oz
    origins = torch.stack([o0, o1, o2], -1)
    directions = torch.stack([d0, d1, d2], -1)
    return origins, directions
