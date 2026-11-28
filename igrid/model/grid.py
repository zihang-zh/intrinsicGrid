"""SparseGrid: the sparse voxel grid of IntrinsicGrid (density, log R, log S and the view-dependent residual), with
sampling and the CUDA renderers; checkpoint files (save / load) and the resampling at the phase transitions."""

import math
from dataclasses import dataclass
from functools import reduce
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from igrid.model import utils
from igrid.model.cuda_ops import _C
from igrid.model.utils import (
    BASIS_TYPE_SH,
    MODE_LOG_INTRINSIC,
    MODE_LOG_INTRINSIC_RESIDUAL,
    MODE_LOG_INTRINSIC_RESIDUAL_DC,
    OBSERVED_CHROMA_COLOR_SPACES,
    OBSERVED_INTENSITY_RELIABILITY_STRENGTH,
)

# Component representations = component modes 8, 9 and 10 of the CUDA renderer (csrc/include/component_mode.h):
# log R and log S, plus the view-dependent residual without its DC term, plus the residual with DC (final stage).
LOG_INTRINSIC_COMPONENT_REPRESENTATION = (
    "log_view_independent_rgb_albedo+log_view_independent_scalar_shading+zero_residual+unclamped_rgb"
)
LOG_INTRINSIC_RESIDUAL_FULL_NO_DC_COMPONENT_REPRESENTATION = (
    "log_view_independent_rgb_albedo"
    "+log_view_independent_scalar_shading"
    "+scaled_tanh_view_dependent_rgb_residual_sh_l2_no_dc"
    "+unclamped_rgb"
)
LOG_INTRINSIC_RESIDUAL_FULL_COMPONENT_REPRESENTATION = (
    "log_view_independent_rgb_albedo"
    "+log_view_independent_scalar_shading"
    "+scaled_tanh_view_dependent_rgb_residual_sh_l2"
    "+unclamped_rgb"
)
SUPPORTED_COMPONENT_REPRESENTATIONS = frozenset(
    {
        LOG_INTRINSIC_COMPONENT_REPRESENTATION,
        LOG_INTRINSIC_RESIDUAL_FULL_NO_DC_COMPONENT_REPRESENTATION,
        LOG_INTRINSIC_RESIDUAL_FULL_COMPONENT_REPRESENTATION,
    }
)
LOG_COMPONENT_MIN = -12.0
LOG_COMPONENT_MAX = 4.0
WORKING_RGB_SPACES = frozenset({"srgb", "linear"})
OBSERVED_CHROMA_BUFFER_MODES = frozenset({"chroma", "rgb"})
# The interpolation of the log reflectance: trilinear weights renormalised over the stored corners.
REFLECTANCE_INTERPOLATION = "valid_corner"
# The observed-colour cache of the training runs: per-voxel RGB sums spread to every valid trilinear corner.
TRILINEAR_CACHE = "all_valid_trilinear"


@dataclass
class RenderOptions:
    """Renderer options of a grid: background brightness in [0, 1], step size in voxels, the remaining transmittance
    at which rendering stops, near clip."""

    background_brightness: float = 1.0
    step_size: float = 0.5
    sigma_thresh: float = 1e-10
    stop_thresh: float = 1e-7
    near_clip: float = 0.0


@dataclass
class Rays:
    origins: torch.Tensor
    dirs: torch.Tensor

    def __getitem__(self, key):
        return Rays(self.origins[key], self.dirs[key])

    @property
    def is_cuda(self) -> bool:
        return self.origins.is_cuda and self.dirs.is_cuda


@dataclass
class Camera:
    c2w: torch.Tensor  # OpenCV
    fx: float = 1111.11
    fy: Optional[float] = None
    cx: Optional[float] = None
    cy: Optional[float] = None
    width: int = 800
    height: int = 800

    ndc_coeffs: Union[Tuple[float, float], List[float]] = (-1.0, -1.0)

    @property
    def fx_val(self):
        return self.fx

    @property
    def fy_val(self):
        return self.fx if self.fy is None else self.fy

    @property
    def cx_val(self):
        return self.width * 0.5 if self.cx is None else self.cx

    @property
    def cy_val(self):
        return self.height * 0.5 if self.cy is None else self.cy

    @property
    def using_ndc(self):
        return self.ndc_coeffs[0] > 0.0

    @property
    def is_cuda(self) -> bool:
        return self.c2w.is_cuda

    def gen_rays(self) -> Rays:
        """The rays of every pixel: origins (H*W, 3), unit directions (H*W, 3)."""
        origins = self.c2w[None, :3, 3].expand(self.height * self.width, -1).contiguous()
        yy, xx = torch.meshgrid(
            torch.arange(self.height, dtype=torch.float64, device=self.c2w.device) + 0.5,
            torch.arange(self.width, dtype=torch.float64, device=self.c2w.device) + 0.5,
            indexing="ij",
        )
        xx = (xx - self.cx_val) / self.fx_val
        yy = (yy - self.cy_val) / self.fy_val
        zz = torch.ones_like(xx)
        dirs = torch.stack((xx, yy, zz), dim=-1)  # OpenCV
        del xx, yy, zz
        dirs /= torch.norm(dirs, dim=-1, keepdim=True)
        dirs = dirs.reshape(-1, 3, 1)
        dirs = (self.c2w[None, :3, :3].double() @ dirs)[..., 0]
        dirs = dirs.reshape(-1, 3).float()

        if self.ndc_coeffs[0] > 0.0:
            origins, dirs = utils.convert_to_ndc(origins, dirs, self.ndc_coeffs)
            dirs /= torch.norm(dirs, dim=-1, keepdim=True)
        return Rays(origins, dirs)


class SparseGrid(nn.Module):
    """Sparse voxel grid: links (X, Y, Z) map voxels to rows of the field tensors (-1: empty). Initially dense (or
    restricted to the inscribed sphere) at resolution reso inside the box center +- radius; float32 only.
    use_z_order stores the initial rows in Morton order (cubic power-of-2 grids only)."""

    COMPONENT_INTERP_TYPES = ['trilinear', 'nearest']

    def __init__(
        self,
        reso: Union[int, List[int], Tuple[int, int, int]] = 128,
        radius: Union[float, List[Union[float, int]], torch.Tensor] = 1.0,
        center: Union[float, List[float], torch.Tensor] = [0.0, 0.0, 0.0],
        basis_dim: int = 9,
        use_z_order: bool = False,
        use_sphere_bound: bool = False,
        device: Union[torch.device, str] = "cpu",
        stop_thresh: float = 1e-7,  # Stop rendering if the remaining light intensity is <= this much
        interp_type: str = 'trilinear',
        albedo_interp_type: Optional[str] = None,
        region_interp_type: str = 'nearest',
        act_fn: str = 'relu',
        component_representation: str = LOG_INTRINSIC_COMPONENT_REPRESENTATION,
        shading_scale: float = 1.0,
        residual_scale: float = 1.0,
        working_rgb_space: Optional[str] = None,
    ):
        super().__init__()
        self.basis_dim = basis_dim

        if isinstance(reso, int):
            reso = [reso] * 3
        else:
            assert len(reso) == 3, "reso must be an integer or indexable object of 3 ints"

        if use_z_order and not (reso[0] == reso[1] and reso[0] == reso[2] and utils.is_pow2(reso[0])):
            print("Morton code requires a cube grid of power-of-2 size, ignoring...")
            use_z_order = False

        if isinstance(radius, float) or isinstance(radius, int):
            radius = [radius] * 3
        if isinstance(radius, torch.Tensor):
            radius = radius.to(device="cpu", dtype=torch.float32)
        else:
            radius = torch.tensor(radius, dtype=torch.float32, device="cpu")
        if isinstance(center, torch.Tensor):
            center = center.to(device="cpu", dtype=torch.float32)
        else:
            center = torch.tensor(center, dtype=torch.float32, device="cpu")

        self.radius: torch.Tensor = radius  # CPU
        self.center: torch.Tensor = center  # CPU
        self._offset = 0.5 * (1.0 - self.center / self.radius)
        self._scaling = 0.5 / self.radius

        n3: int = reduce(lambda x, y: x * y, reso)
        if use_z_order:
            init_links = utils.gen_morton(reso[0], device=device, dtype=torch.int32).flatten()
        else:
            init_links = torch.arange(n3, device=device, dtype=torch.int32)

        if use_sphere_bound:
            X = torch.arange(reso[0], dtype=torch.float32, device=device) - 0.5
            Y = torch.arange(reso[1], dtype=torch.float32, device=device) - 0.5
            Z = torch.arange(reso[2], dtype=torch.float32, device=device) - 0.5
            X, Y, Z = torch.meshgrid(X, Y, Z, indexing="ij")
            points = torch.stack((X, Y, Z), dim=-1).view(-1, 3)
            gsz = torch.tensor(reso)
            roffset = 1.0 / gsz - 1.0
            rscaling = 2.0 / gsz
            points = torch.addcmul(
                roffset.to(device=points.device),
                points,
                rscaling.to(device=points.device),
            )

            norms = points.norm(dim=-1)
            mask = norms <= 1.0 + (3**0.5) / gsz.max()
            self.capacity: int = int(mask.sum())

            data_mask = torch.zeros(n3, dtype=torch.int32, device=device)
            idxs = init_links[mask].long()
            data_mask[idxs] = 1
            data_mask = torch.cumsum(data_mask, dim=0) - 1

            init_links[mask] = data_mask[idxs].int()
            init_links[~mask] = -1
        else:
            self.capacity = n3

        self.density_data = nn.Parameter(torch.zeros(self.capacity, 1, dtype=torch.float32, device=device))
        self.albedo_data = nn.Parameter(torch.zeros(self.capacity, 3, dtype=torch.float32, device=device))
        self.shading_data = nn.Parameter(torch.zeros(self.capacity, 1, dtype=torch.float32, device=device))
        if component_representation == LOG_INTRINSIC_COMPONENT_REPRESENTATION:
            self.register_buffer("residual_data", torch.empty((0, 0), dtype=torch.float32, device=device))
        else:
            self.residual_data = nn.Parameter(
                torch.zeros(
                    self.capacity,
                    self._residual_channels_for_representation(component_representation),
                    dtype=torch.float32,
                    device=device,
                )
            )
        self.register_buffer("obs_chroma_data", torch.zeros(self.capacity, 3, dtype=torch.float32, device=device))
        self.register_buffer("obs_weight_data", torch.zeros(self.capacity, 1, dtype=torch.float32, device=device))
        self.register_buffer("obs_rgb_sum", torch.zeros(self.capacity, 3, dtype=torch.float32, device=device))
        self.register_buffer("obs_iw_sum", torch.zeros(self.capacity, 1, dtype=torch.float32, device=device))
        self.register_buffer("obs_view_count", torch.zeros(self.capacity, 1, dtype=torch.int32, device=device))
        self.observed_chroma_buffer_mode = "chroma"
        self.observed_chroma_color_space = "working"
        self.observed_chroma_scatter_mode = "nearest"
        self.observed_valid_basis_mass_min = 0.0
        self.observed_intensity_reliability_strength = OBSERVED_INTENSITY_RELIABILITY_STRENGTH
        self.observed_q_scale_sigma_thresh = 0.1
        self.observed_q_scale = 0.0
        self.observed_cache_version = 0  # version tag of the cache build (igrid.train.priors)

        self.register_buffer("links", init_links.view(reso))
        self.links: torch.Tensor
        self.opt = RenderOptions()
        self.sparse_grad_indexer: Optional[torch.Tensor] = None
        self.stop_thresh = stop_thresh

        self.register_buffer(
            "link_coord_offset",
            torch.tensor(
                [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
                device=device,
                dtype=torch.long,
            ),
        )

        self.configure_interpolation(
            interp_type=interp_type,
            albedo_interp_type=albedo_interp_type,
            region_interp_type=region_interp_type,
        )
        self.device = device
        if component_representation not in SUPPORTED_COMPONENT_REPRESENTATIONS:
            raise ValueError(f"Unsupported component representation: '{component_representation}'")
        self.component_representation = component_representation
        self.residual_scale = float(residual_scale)
        self.shading_scale = float(shading_scale)
        self.log_component_min = LOG_COMPONENT_MIN
        self.log_component_max = LOG_COMPONENT_MAX
        if self.shading_scale != 1.0:
            raise ValueError("Log-intrinsic representation requires shading_scale=1")
        self.training_mode = "intrinsic"
        if act_fn != 'relu':
            raise ValueError(f"Unsupported density activation '{act_fn}' (the CUDA kernels use ReLU)")
        self.density_activation = act_fn
        self.act_fn = nn.ReLU()
        self.working_rgb_space = working_rgb_space
        # Residual basis: DC-separated SH (utils.dcsh9); recorded in the checkpoints.
        self.native_residual_basis = 'dcsh'
        self.enforce_component_trainability_()

    def configure_working_rgb_space(self, working_rgb_space: str):
        """Bind rendering/evaluation to the checkpoint's color-space contract."""
        if working_rgb_space not in WORKING_RGB_SPACES:
            raise ValueError(f"Unsupported working RGB space: {working_rgb_space!r}")
        self.working_rgb_space = working_rgb_space

    @property
    def uses_log_intrinsic_residual(self) -> bool:
        """Mode 9 or 10: the view-dependent residual is allocated and rendered."""
        return self.component_representation != LOG_INTRINSIC_COMPONENT_REPRESENTATION

    @property
    def residual_basis_dim(self) -> int:
        if self.component_representation == LOG_INTRINSIC_RESIDUAL_FULL_COMPONENT_REPRESENTATION:
            return 9
        return 8 if self.uses_log_intrinsic_residual else 0

    @property
    def residual_basis_start(self) -> int:
        """First SH coefficient of the residual (1: no DC term)."""
        return 1 if self.component_representation == LOG_INTRINSIC_RESIDUAL_FULL_NO_DC_COMPONENT_REPRESENTATION else 0

    @property
    def component_mode_id(self) -> int:
        if self.component_representation == LOG_INTRINSIC_RESIDUAL_FULL_COMPONENT_REPRESENTATION:
            return MODE_LOG_INTRINSIC_RESIDUAL_DC
        if self.uses_log_intrinsic_residual:
            return MODE_LOG_INTRINSIC_RESIDUAL
        return MODE_LOG_INTRINSIC

    @staticmethod
    def _residual_channels_for_representation(component_representation: str) -> int:
        if component_representation == LOG_INTRINSIC_RESIDUAL_FULL_COMPONENT_REPRESENTATION:
            return 27
        if component_representation == LOG_INTRINSIC_RESIDUAL_FULL_NO_DC_COMPONENT_REPRESENTATION:
            return 24
        return 0

    def _replace_residual_storage_(self, tensor: torch.Tensor, *, trainable: bool) -> None:
        """Replace residual storage without retaining a stale parameter/buffer."""
        if "residual_data" in self._parameters:
            del self._parameters["residual_data"]
        if "residual_data" in self._buffers:
            del self._buffers["residual_data"]
        if trainable:
            self.residual_data = nn.Parameter(tensor, requires_grad=True)
        else:
            self.register_buffer("residual_data", tensor)

    @property
    def has_residual_parameter(self) -> bool:
        return isinstance(self.residual_data, nn.Parameter)

    def _ensure_component_storage(self):
        """Allocate zero residual storage of the current representation when the stored shape does not match."""
        expected_residual_channels = self._residual_channels_for_representation(self.component_representation)
        residual_matches = (
            self.residual_data.shape == (0, 0)
            if expected_residual_channels == 0
            else self.residual_data.shape == (self.capacity, expected_residual_channels)
        )
        if residual_matches:
            return
        old_residual = self.residual_data
        residual = torch.zeros(
            (0, 0) if expected_residual_channels == 0 else (self.capacity, expected_residual_channels),
            dtype=old_residual.dtype,
            device=old_residual.device,
        )
        self._replace_residual_storage_(residual, trainable=expected_residual_channels > 0)

    def enforce_component_trainability_(self):
        """Keep the log-intrinsic base mode free of residual allocation."""
        if not hasattr(self, "residual_data"):
            return self
        if self.component_representation == LOG_INTRINSIC_COMPONENT_REPRESENTATION:
            if self.residual_data.shape != (0, 0) or self.has_residual_parameter:
                self._replace_residual_storage_(
                    torch.empty((0, 0), dtype=self.albedo_data.dtype, device=self.albedo_data.device),
                    trainable=False,
                )
        return self

    def reset_component_parameters(self, initial_albedo: float = 0.5, initial_shading: float = 0.5):
        """Reset component fields without changing geometry."""
        self._ensure_component_storage()
        with torch.no_grad():
            self.shading_data.zero_()
            self.residual_data.zero_()
            self.albedo_data.fill_(math.log(initial_albedo))
            self.shading_data[:, 0].fill_(math.log(initial_shading))
        self.enforce_component_trainability_()

    def promote_log_intrinsic_residual_(self, include_dc: bool = False) -> nn.Parameter:
        """Allocate the zero RGB residual (without or with its DC term) and make every component field trainable."""
        representation = (
            LOG_INTRINSIC_RESIDUAL_FULL_COMPONENT_REPRESENTATION
            if include_dc
            else LOG_INTRINSIC_RESIDUAL_FULL_NO_DC_COMPONENT_REPRESENTATION
        )
        changed = self.component_representation != representation
        self.component_representation = representation
        self.residual_scale = 1.0
        self._ensure_component_storage()
        self.enforce_component_trainability_()
        if changed:
            self.albedo_data.requires_grad_(True)
            self.shading_data.requires_grad_(True)
            self.residual_data.requires_grad_(True)
        return self.residual_data

    @property
    def albedo_interp_mode_id(self) -> int:
        return 1 if self.albedo_interp_type == "nearest" else 0

    def configure_interpolation(
        self,
        interp_type: Optional[str] = None,
        albedo_interp_type: Optional[str] = None,
        region_interp_type: Optional[str] = None,
    ):
        """Set the interpolation modes (density, shading and residual: trilinear only; reflectance, regions:
        trilinear or nearest)."""
        if interp_type is not None:
            if interp_type != 'trilinear':
                raise ValueError(f"Invalid interp_type '{interp_type}': the renderer interpolates trilinearly")
            self.interp_type = interp_type
        elif not hasattr(self, "interp_type"):
            self.interp_type = "trilinear"

        if albedo_interp_type is None:
            albedo_interp_type = getattr(self, "albedo_interp_type", None) or "trilinear"
        if albedo_interp_type not in self.COMPONENT_INTERP_TYPES:
            raise ValueError(
                f"Invalid albedo_interp_type '{albedo_interp_type}'. Must be one of {self.COMPONENT_INTERP_TYPES}"
            )
        self.albedo_interp_type = albedo_interp_type

        if region_interp_type is None:
            region_interp_type = getattr(self, "region_interp_type", "nearest")
        if region_interp_type not in self.COMPONENT_INTERP_TYPES:
            raise ValueError(
                f"Invalid region_interp_type '{region_interp_type}'. Must be one of {self.COMPONENT_INTERP_TYPES}"
            )
        self.region_interp_type = region_interp_type

    def _sync_auxiliary_tensors_device(self):
        """Keep non-parameter tensors aligned after manual checkpoint loads."""
        device = self.links.device
        if self.link_coord_offset.device != device:
            self.link_coord_offset = self.link_coord_offset.to(device=device)
        if self.obs_chroma_data.device != device:
            self.obs_chroma_data = self.obs_chroma_data.to(device=device)
        if self.obs_weight_data.device != device:
            self.obs_weight_data = self.obs_weight_data.to(device=device)
        if self.obs_rgb_sum.device != device:
            self.obs_rgb_sum = self.obs_rgb_sum.to(device=device)
        if self.obs_iw_sum.device != device:
            self.obs_iw_sum = self.obs_iw_sum.to(device=device)
        if self.obs_view_count.device != device:
            self.obs_view_count = self.obs_view_count.to(device=device)

    def offload_observed_cache(self):
        """Move the observed-RGB caches that the fit and residual steps never read (chroma, rgb_sum, iw_sum,
        view_count; ~1 GB on the largest LLFF grid) to host memory; obs_weight_data stays on the GPU (labels).
        _sync_auxiliary_tensors_device brings them back."""
        for name in ("obs_chroma_data", "obs_rgb_sum", "obs_iw_sum", "obs_view_count"):
            value = getattr(self, name, None)
            if value is not None and value.is_cuda:
                setattr(self, name, value.cpu())

    def _set_observed_cache_modes(self, buffer_mode: str, color_space: str, scatter_mode: str):
        if buffer_mode not in OBSERVED_CHROMA_BUFFER_MODES:
            raise ValueError(f"Unsupported observed chroma buffer mode '{buffer_mode}'")
        if color_space not in OBSERVED_CHROMA_COLOR_SPACES:
            raise ValueError(f"Unsupported observed cache color space '{color_space}'")
        self.observed_chroma_buffer_mode = buffer_mode
        self.observed_chroma_color_space = color_space
        self.observed_chroma_scatter_mode = scatter_mode

    def reset_observed_chroma(self, buffer_mode: str = None, color_space: str = None, scatter_mode: str = None):
        """Clear non-trainable observed-RGB voxel statistics."""
        device = self.links.device
        self._set_observed_cache_modes(
            buffer_mode if buffer_mode is not None else getattr(self, "observed_chroma_buffer_mode", "chroma"),
            color_space if color_space is not None else getattr(self, "observed_chroma_color_space", "working"),
            scatter_mode if scatter_mode is not None else getattr(self, "observed_chroma_scatter_mode", "nearest"),
        )
        self.obs_chroma_data = torch.zeros(self.capacity, 3, dtype=torch.float32, device=device)
        self.obs_weight_data = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)
        self.obs_rgb_sum = torch.zeros(self.capacity, 3, dtype=torch.float32, device=device)
        self.obs_iw_sum = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)
        self.obs_view_count = torch.zeros(self.capacity, 1, dtype=torch.int32, device=device)
        self.observed_valid_basis_mass_min = 0.0
        self.observed_intensity_reliability_strength = OBSERVED_INTENSITY_RELIABILITY_STRENGTH
        self.observed_q_scale_sigma_thresh = 0.1
        self.observed_q_scale = 0.0
        self.observed_cache_version = 0

    def set_observed_chroma(
        self,
        chroma_data: torch.Tensor,
        weight_data: torch.Tensor,
        rgb_sum: torch.Tensor,
        iw_sum: torch.Tensor,
        view_count: torch.Tensor,
        buffer_mode: str = "rgb",
        color_space: str = "working",
        valid_basis_mass_min: float = 0.0,
        intensity_reliability_strength: float = OBSERVED_INTENSITY_RELIABILITY_STRENGTH,
        q_scale_sigma_thresh: float = 0.1,
        q_scale: float = 0.0,
        version: int = 0,
    ):
        """Install detached observed-RGB statistics (the all-valid-trilinear cache of igrid.train.priors)."""
        self._set_observed_cache_modes(buffer_mode, color_space, TRILINEAR_CACHE)
        device = self.links.device
        self.obs_chroma_data = chroma_data.detach().to(device=device, dtype=torch.float32)
        self.obs_weight_data = weight_data.detach().to(device=device, dtype=torch.float32)
        self.obs_rgb_sum = rgb_sum.detach().to(device=device, dtype=torch.float32)
        self.obs_iw_sum = iw_sum.detach().to(device=device, dtype=torch.float32)
        self.obs_view_count = view_count.detach().to(device=device, dtype=torch.int32)
        self.observed_valid_basis_mass_min = float(valid_basis_mass_min)
        self.observed_intensity_reliability_strength = float(intensity_reliability_strength)
        self.observed_q_scale_sigma_thresh = float(q_scale_sigma_thresh)
        self.observed_q_scale = float(q_scale)
        self.observed_cache_version = int(version)

    def _init_grids(self, init_density: float = 3):
        """Constant initial density and the initial component values."""
        self.density_data.data[:] = init_density
        self.reset_component_parameters()

    # --- interpolation ---

    def _compute_trilinear_weights(self, pos):
        """Trilinear weights (N, 8) of fractional positions pos (N, 3) in [0, 1], corners in link_coord_offset order."""
        wa, wb = 1.0 - pos, pos
        weights = torch.stack(
            [
                wa[:, 0] * wa[:, 1] * wa[:, 2],  # 000
                wa[:, 0] * wa[:, 1] * wb[:, 2],  # 001
                wa[:, 0] * wb[:, 1] * wa[:, 2],  # 010
                wa[:, 0] * wb[:, 1] * wb[:, 2],  # 011
                wb[:, 0] * wa[:, 1] * wa[:, 2],  # 100
                wb[:, 0] * wa[:, 1] * wb[:, 2],  # 101
                wb[:, 0] * wb[:, 1] * wa[:, 2],  # 110
                wb[:, 0] * wb[:, 1] * wb[:, 2],  # 111
            ],
            dim=1,
        )
        return weights

    def _compute_nearest_weights(self, pos):
        """One-hot nearest-corner weights in the corner order of _compute_trilinear_weights."""
        nearest = (pos >= 0.5).to(torch.long)
        index = nearest[:, 0] * 4 + nearest[:, 1] * 2 + nearest[:, 2]
        weights = torch.zeros((pos.size(0), 8), dtype=pos.dtype, device=pos.device)
        weights.scatter_(1, index.unsqueeze(-1), 1.0)
        return weights

    def _reflectance_interp_weights(self, pos, links):
        """Reflectance weights: trilinear weights renormalised over the stored corners (or nearest corner)."""
        if self.albedo_interp_type == "nearest":
            return self._compute_nearest_weights(pos)
        base = self._compute_trilinear_weights(pos)
        valid = links >= 0  # Stored row zero and Q=0 are valid.
        mass = (base * valid).sum(-1, keepdim=True)
        denominator = torch.where(mass >= 1e-8, mass, torch.ones_like(mass))
        return torch.where(mass >= 1e-8, base * valid / denominator, base)

    def _fetch_links_batch(self, links):
        """Raw field rows of links (zeros for -1)."""
        results_sigma = torch.zeros((links.size(0), 1), device=links.device, dtype=torch.float32)
        results_albedo = torch.zeros((links.size(0), 3), device=links.device, dtype=torch.float32)
        results_shading = torch.zeros(
            (links.size(0), self.shading_data.size(1)), device=links.device, dtype=torch.float32
        )
        results_residual = torch.zeros(
            (links.size(0), self.residual_data.size(1)), device=links.device, dtype=torch.float32
        )

        mask = links >= 0
        if torch.any(mask):
            idxs = links[mask].long()
            results_sigma[mask] = self.density_data[idxs]
            results_albedo[mask] = self.albedo_data[idxs]
            results_shading[mask] = self.shading_data[idxs]
            if self.residual_data.numel() > 0:
                results_residual[mask] = self.residual_data[idxs]

        return results_sigma, results_albedo, results_shading, results_residual

    def _grid_weight_render_cuda(
        self,
        sigma_grid: torch.Tensor,
        camera: Camera,
        step_size: float,
        stop_thresh: float,
        offset: torch.Tensor,
        scaling: torch.Tensor,
        grid_weight_out: torch.Tensor,
    ):
        """Accumulate into grid_weight_out (X, Y, Z) the largest compositing weight of every voxel over the rays of
        camera, for the dense density grid sigma_grid (X, Y, Z) of the new resolution."""
        rays = camera.gen_rays()
        origins = torch.addcmul(offset, rays.origins, scaling)
        dirs = rays.dirs / torch.norm(rays.dirs, dim=-1, keepdim=True)

        gsz = torch.tensor(sigma_grid.shape, device=origins.device, dtype=torch.float32)
        dirs_grid = dirs * (scaling * gsz).to(device=dirs.device)
        _C.grid_weight_render_forward(
            origins.contiguous(),
            dirs_grid.contiguous(),
            sigma_grid.contiguous(),
            grid_weight_out,
            float(step_size),
            float(stop_thresh),
            float(self.opt.near_clip),
            False,
        )

    @staticmethod
    def _dilate(grid: torch.Tensor) -> torch.Tensor:
        """One round of 27-neighbour binary dilation of a 3D mask."""
        grid_input = grid.unsqueeze(0).unsqueeze(0).float()
        kernel = torch.ones(1, 1, 3, 3, 3, dtype=grid_input.dtype, device=grid_input.device)
        dilated = F.conv3d(grid_input, kernel, padding=1)
        result = (dilated > 0).squeeze(0).squeeze(0)
        return result.to(grid.dtype)

    def sample(self, points: torch.Tensor, grid_coords: bool = False, want_colors: bool = True):
        """Interpolated raw fields (density, log R, log S, residual) at points (N, 3); empty voxels count as zeros.
        grid_coords: points in grid coordinates ([-0.5, reso - 0.5] per axis) instead of world coordinates;
        want_colors=False returns the density and empty component tensors."""
        with torch.no_grad():
            if not grid_coords:
                points = self.world2grid(points)
            points.clamp_min_(0.0)
            for i in range(3):
                points[:, i].clamp_max_(self.links.size(i) - 1)
            l = points.to(torch.long)
            for i in range(3):
                l[:, i].clamp_max_(self.links.size(i) - 2)
            wb = points - l

            coords = l.unsqueeze(1) + self.link_coord_offset.unsqueeze(0)  # (N, 8, 3)
            neighbor_links = self.links[coords[..., 0], coords[..., 1], coords[..., 2]]  # (N, 8)
            results_sigma, results_albedo, results_shading, results_residual = self._fetch_links_batch(
                neighbor_links.view(-1)
            )

            N = neighbor_links.size(0)
            sigma_neighbors = results_sigma.view(N, 8, 1)
            albedo_neighbors = results_albedo.view(N, 8, 3)
            shading_neighbors = results_shading.view(N, 8, self.shading_data.size(-1))
            residual_neighbors = results_residual.view(N, 8, self.residual_data.size(-1))

            weights = self._compute_trilinear_weights(wb)

            samples_sigma = torch.sum(weights.unsqueeze(-1) * sigma_neighbors, dim=1)
            if want_colors:
                albedo_weights = self._reflectance_interp_weights(wb, neighbor_links)
                samples_albedo = torch.sum(albedo_weights.unsqueeze(-1) * albedo_neighbors, dim=1)
                samples_shading = torch.sum(weights.unsqueeze(-1) * shading_neighbors, dim=1)
                samples_residual = torch.sum(weights.unsqueeze(-1) * residual_neighbors, dim=1)
            else:
                samples_albedo = torch.empty_like(self.albedo_data[:0])
                samples_shading = torch.empty_like(self.shading_data[:0])
                samples_residual = torch.empty_like(self.residual_data[:0])

        return samples_sigma, samples_albedo, samples_shading, samples_residual

    def forward(self, points: torch.Tensor):
        return self.sample(points)

    # --- rendering ---

    def component_bases(self, directions):
        """Residual basis of unit view directions (..., 3) -> (..., 9): DC-separated SH, as in the renderer."""
        return utils.dcsh9(directions)

    def _render_inputs(self, rays: Rays):
        """Grid-space origins, grid-scaled directions and the residual basis of rays."""
        origins = self.world2grid(rays.origins)
        viewdirs = rays.dirs / torch.norm(rays.dirs, dim=-1, keepdim=True)
        gsz = self._grid_size()
        dirs = viewdirs * self._const(self._scaling * gsz, viewdirs.device)
        return origins, dirs, self.component_bases(viewdirs)

    def _check_renderable(self, rays: Rays):
        on_gpu = (
            rays.is_cuda
            and self.links.is_cuda
            and self.density_data.is_cuda
            and self.albedo_data.is_cuda
            and self.shading_data.is_cuda
            and self.residual_data.is_cuda
        )
        if not on_gpu or self.interp_type != 'trilinear':
            raise RuntimeError("The CUDA renderer needs CUDA tensors and trilinear interpolation")

    def _volume_render_cuda_with_opacity(self, rays: Rays):
        """Forward-only render: (rgb, albedo, shading, residual, opacity), components premultiplied by opacity."""
        from igrid.model.cuda_ops import render_forward

        origins, dirs, sh_mult = self._render_inputs(rays)
        return render_forward(
            float(self.opt.step_size),
            float(self.stop_thresh),
            float(self.opt.near_clip),
            float(self.opt.background_brightness if self.opt.background_brightness else 0.0),
            self.component_mode_id,
            self.residual_scale,
            self.shading_scale,
            origins,
            dirs,
            sh_mult,
            self.links,
            self.density_data,
            self.albedo_data,
            self.shading_data,
            self.residual_data,
            self.albedo_interp_mode_id,
        )

    def _volume_render_cuda_orbit_diagnostics(self, rays: Rays):
        """Inference-only render with the dominant sample of every ray (depth and weight; used by the editor)."""
        from igrid.model.cuda_ops import render_orbit_diagnostics

        origins, dirs, sh_mult = self._render_inputs(rays)
        rgb, opacity, dominant_depth, dominant_weight = render_orbit_diagnostics(
            float(self.opt.step_size),
            float(self.opt.stop_thresh),
            float(self.opt.near_clip),
            float(self.opt.background_brightness if self.opt.background_brightness else 0.0),
            self.component_mode_id,
            self.residual_scale,
            self.shading_scale,
            origins,
            dirs,
            sh_mult,
            self.links,
            self.density_data,
            self.albedo_data,
            self.shading_data,
            self.residual_data,
            self.albedo_interp_mode_id,
        )
        return {
            "rgb": rgb,
            "accumulated_opacity": opacity,
            "dominant_depth": dominant_depth,
            "dominant_weight": dominant_weight,
            "dominant_concentration": dominant_weight / (opacity + 1.0e-8),
            "dominant_valid_mask": (dominant_weight > 0.0).to(rgb.dtype),
        }

    @torch.no_grad()
    def volume_render_visibility(self, rays: Rays):
        """Density-only opacity, dominant depth and weight; no component rendering."""
        from igrid.model.cuda_ops import render_visibility

        origins = self.world2grid(rays.origins)
        viewdirs = rays.dirs / torch.norm(rays.dirs, dim=-1, keepdim=True)
        dirs = viewdirs * self._const(self._scaling * self._grid_size(), viewdirs.device)
        return render_visibility(
            float(self.opt.step_size),
            float(self.opt.stop_thresh),
            float(self.opt.near_clip),
            origins,
            dirs,
            self.links,
            self.density_data,
        )

    def volume_render_training(
        self,
        rays: Rays,
        return_flag: int = 1,
        background_brightness: float = None,
        distortion_rays: int = 0,
        albedo_from_rgb: bool = True,
    ):
        """Render RGB and the opacity-normalised components in one ray march: (rgb, albedo, shading, residual,
        opacity[, distortion]). The CUDA backward sends the RGB loss gradients to density and every component field,
        component losses only to the component fields (detached geometry); albedo_from_rgb=False keeps the RGB loss
        away from the albedo gradient."""
        self._check_renderable(rays)
        from igrid.model.cuda_ops import iGridRenderFunction

        bkgd_brightness = self.opt.background_brightness if background_brightness is None else background_brightness
        origins, dirs, sh_mult = self._render_inputs(rays)
        outputs = iGridRenderFunction.apply(
            float(self.opt.step_size),
            float(self.opt.stop_thresh),
            float(self.opt.near_clip),
            float(bkgd_brightness if bkgd_brightness else 0.0),
            self.component_mode_id,
            self.residual_scale,
            self.shading_scale,
            True,
            origins,
            dirs,
            sh_mult,
            self.links,
            self.density_data,
            self.albedo_data,
            self.shading_data,
            self.residual_data,
            self.albedo_interp_mode_id,
            self._get_sparse_grad_indexer(),
            distortion_rays,
            albedo_from_rgb,
        )
        rgb, albedo_pm, shading_pm, residual_pm, opacity = outputs[:5]
        denom = opacity.detach() + 1e-8
        return (
            rgb,
            albedo_pm / denom,
            shading_pm / denom,
            residual_pm / denom,
            opacity,
        ) + outputs[5:]

    # --- geometry and files ---

    def resample(
        self,
        reso: Union[int, List[int]],
        sigma_thresh: float = 5.0,
        weight_thresh: float = 0.01,
        dilate: int = 2,
        cameras: Optional[List[Camera]] = None,
        weight_render_stop_thresh: float = 0.2,
        max_elements: int = 0,
        bounds: Optional[Tuple[List[float], List[float]]] = None,
    ):
        """Resample to a new resolution (module function resample)."""
        return resample(
            self, reso, sigma_thresh, weight_thresh, dilate, cameras, weight_render_stop_thresh, max_elements, bounds
        )

    def world2grid(self, points):
        """World coordinates (N, 3) to grid coordinates (voxel centres at integers, [-0.5, reso - 0.5])."""
        gsz = self._grid_size()
        offset = self._offset * gsz - 0.5
        scaling = self._scaling * gsz
        return torch.addcmul(self._const(offset, points.device), points, self._const(scaling, points.device))

    def save(self, path: str, compress: bool = False):
        """Write the checkpoint file (module function save)."""
        return save(self, path, compress)

    @classmethod
    def load(cls, path, device: Union[torch.device, str] = 'cpu', reflectance_interpolation: Optional[str] = None):
        """Read a checkpoint file (module function load)."""
        return load(cls, path, device, reflectance_interpolation)

    def __repr__(self):
        return (
            f"igrid.model.SparseGrid(basis_dim={self.basis_dim}, reso={list(self.links.shape)}, "
            f"capacity:{self.albedo_data.size(0) + self.shading_data.size(0) + self.residual_data.size(0)})"
        )

    def _grid_size(self):
        return torch.tensor(self.links.shape, device="cpu", dtype=torch.float32)

    def _const(self, value, device):
        """Small CPU constant on ``device``, cached by value: avoids a blocking host-to-device copy per render."""
        device = torch.device(device)
        if device.type == "cpu" or value.device == device:
            return value
        if value.device.type != "cpu":
            return value.to(device=device)
        key = (str(device), value.dtype, tuple(value.shape), tuple(value.reshape(-1).tolist()))
        cache = self.__dict__.setdefault("_device_constants", {})
        hit = cache.get(key)
        if hit is None:
            if len(cache) > 64:
                cache.clear()
            hit = cache[key] = value.to(device=device)
        return hit

    def _resolution(self):
        return self.links.shape[0]

    def _get_sparse_grad_indexer(self):
        indexer = self.sparse_grad_indexer
        if indexer is None:
            indexer = torch.empty((0,), dtype=torch.bool, device=self.density_data.device)
        return indexer

    def begin_density_touch(self):
        self.sparse_grad_indexer = torch.zeros(
            (self.density_data.size(0),),
            dtype=torch.bool,
            device=self.density_data.device,
        )
        return self.sparse_grad_indexer

    def clear_density_touch(self):
        self.sparse_grad_indexer = None


# --- checkpoint files ---


def save(grid, path: str, compress: bool = False):
    """Write grid to the .npz checkpoint path: links, field rows, the observed-colour cache and the representation
    metadata (the format read by load and by earlier versions of the code)."""
    save_fn = np.savez_compressed if compress else np.savez
    trilinear = getattr(grid, 'observed_chroma_scatter_mode', 'nearest') == TRILINEAR_CACHE
    data = {
        'radius': grid.radius.numpy(),
        'center': grid.center.numpy(),
        'links': grid.links.cpu().numpy(),
        'density_data': grid.density_data.data.cpu().numpy(),
        'albedo_data': grid.albedo_data.data.cpu().numpy().astype(np.float32),
        'shading_data': grid.shading_data.data.cpu().numpy().astype(np.float32),
        'residual_data': grid.residual_data.data.cpu().numpy().astype(np.float32),
        'obs_chroma_data': grid.obs_chroma_data.detach().cpu().numpy().astype(np.float32 if trilinear else np.float16),
        'obs_weight_data': grid.obs_weight_data.detach().cpu().numpy(),
        'obs_rgb_sum': grid.obs_rgb_sum.detach().cpu().numpy().astype(np.float32),
        'obs_iw_sum': grid.obs_iw_sum.detach().cpu().numpy().astype(np.float32),
        'obs_view_count': grid.obs_view_count.detach().cpu().numpy().astype(np.int32),
        'observed_chroma_buffer_mode': np.asarray(getattr(grid, 'observed_chroma_buffer_mode', 'chroma')),
        'observed_chroma_color_space': np.asarray(getattr(grid, 'observed_chroma_color_space', 'working')),
        'observed_chroma_scatter_mode': np.asarray(getattr(grid, 'observed_chroma_scatter_mode', 'nearest')),
        'observed_valid_basis_mass_min': np.asarray(grid.observed_valid_basis_mass_min, dtype=np.float32),
        'observed_intensity_reliability_strength': np.asarray(
            grid.observed_intensity_reliability_strength, dtype=np.float32
        ),
        'observed_q_scale_sigma_thresh': np.asarray(grid.observed_q_scale_sigma_thresh, dtype=np.float32),
        'observed_q_scale': np.asarray(grid.observed_q_scale, dtype=np.float32),
        'observed_cache_version': np.asarray(grid.observed_cache_version, dtype=np.int64),
        'density_activation': np.asarray(grid.density_activation),
        'component_representation': np.asarray(grid.component_representation),
        'component_layout_version': np.asarray(grid.component_mode_id, dtype=np.int32),
        'residual_basis_dim': np.asarray(grid.residual_basis_dim, dtype=np.int32),
        'residual_basis_start': np.asarray(grid.residual_basis_start, dtype=np.int32),
        'basis_dim': np.asarray(grid.basis_dim, dtype=np.int32),
        'residual_scale': np.asarray(grid.residual_scale, dtype=np.float32),
        'shading_scale': np.asarray(grid.shading_scale, dtype=np.float32),
        'training_mode': np.asarray(grid.training_mode),
        'interp_type': np.asarray(grid.interp_type),
        'albedo_interp_type': np.asarray(grid.albedo_interp_type),
        'reflectance_interpolation': np.asarray(REFLECTANCE_INTERPOLATION),
        'region_interp_type': np.asarray(grid.region_interp_type),
        'native_residual_basis': np.asarray(grid.native_residual_basis),
        'albedo_storage': np.asarray('rho_log_rgb'),
        'shading_storage': np.asarray('ell_log_scalar'),
        'albedo_activation': np.asarray('exp_clamp'),
        'shading_activation': np.asarray('exp_clamp'),
        'residual_activation': np.asarray('tanh' if grid.uses_log_intrinsic_residual else 'zero'),
        'residual_enabled': np.asarray(grid.uses_log_intrinsic_residual, dtype=np.uint8),
        'log_component_min': np.asarray(grid.log_component_min, dtype=np.float32),
        'log_component_max': np.asarray(grid.log_component_max, dtype=np.float32),
    }
    if grid.working_rgb_space is not None:
        data['working_rgb_space'] = np.asarray(grid.working_rgb_space)
    data['basis_type'] = BASIS_TYPE_SH
    save_fn(path, **data)


def _scalar(z, key, kind, default):
    """A 0-d entry of the checkpoint z, or default when the file has none (editor skeletons carry no cache keys)."""
    return kind(z[key].item()) if key in z.files else default


def _read_observed_cache(grid, z):
    """Install the observed-colour cache of checkpoint z on grid, or clear the cache when the file has none."""
    trilinear = _scalar(z, 'observed_chroma_scatter_mode', str, 'nearest') == TRILINEAR_CACHE
    present = all(
        key in z.files for key in ('obs_chroma_data', 'obs_weight_data', 'obs_rgb_sum', 'obs_iw_sum', 'obs_view_count')
    )
    if not (
        trilinear
        and present
        and z['obs_chroma_data'].shape == (grid.capacity, 3)
        and z['obs_weight_data'].shape == (grid.capacity, 1)
    ):
        grid.reset_observed_chroma()
        return
    grid.set_observed_chroma(
        torch.from_numpy(z['obs_chroma_data'].astype(np.float32)),
        torch.from_numpy(z['obs_weight_data'].astype(np.float32)),
        rgb_sum=torch.from_numpy(z['obs_rgb_sum']),
        iw_sum=torch.from_numpy(z['obs_iw_sum']),
        view_count=torch.from_numpy(z['obs_view_count']),
        buffer_mode=_scalar(z, 'observed_chroma_buffer_mode', str, 'chroma'),
        color_space=_scalar(z, 'observed_chroma_color_space', str, 'working'),
        valid_basis_mass_min=_scalar(z, 'observed_valid_basis_mass_min', float, 0.0),
        intensity_reliability_strength=_scalar(
            z, 'observed_intensity_reliability_strength', float, OBSERVED_INTENSITY_RELIABILITY_STRENGTH
        ),
        q_scale_sigma_thresh=_scalar(z, 'observed_q_scale_sigma_thresh', float, 0.1),
        q_scale=_scalar(z, 'observed_q_scale', float, 0.0),
        version=_scalar(z, 'observed_cache_version', int, 0),
    )


def load(cls, path, device: Union[torch.device, str] = 'cpu', reflectance_interpolation: Optional[str] = None):
    """Read a checkpoint written by save (path: file name or file object). reflectance_interpolation: None or
    'valid_corner' (the only reflectance interpolation)."""
    if reflectance_interpolation not in (None, REFLECTANCE_INTERPOLATION):
        raise ValueError(f"Unsupported reflectance interpolation {reflectance_interpolation!r}")
    z = np.load(path)
    component_representation = _scalar(z, 'component_representation', str, None)
    if component_representation not in SUPPORTED_COMPONENT_REPRESENTATIONS:
        raise ValueError(
            f"Checkpoint '{path}' uses the component representation {component_representation!r}; this version "
            "renders only the log-intrinsic representations (modes 8-10)"
        )
    native_residual_basis = str(z['native_residual_basis']) if 'native_residual_basis' in z.files else 'sh'
    if native_residual_basis != 'dcsh' and component_representation != LOG_INTRINSIC_COMPONENT_REPRESENTATION:
        raise ValueError(f"Checkpoint '{path}': residual basis {native_residual_basis!r}, expected 'dcsh'")
    interp_type = _scalar(z, 'interp_type', str, 'trilinear')
    grid = cls(
        1,
        radius=z['radius'].tolist(),
        center=z['center'].tolist(),
        basis_dim=_scalar(z, 'basis_dim', int, 9),
        use_z_order=False,
        device=device,
        act_fn=str(z['density_activation'].item()),
        component_representation=component_representation,
        shading_scale=_scalar(z, 'shading_scale', float, 1.0),
        residual_scale=_scalar(z, 'residual_scale', float, 1.0),
        working_rgb_space=_scalar(z, 'working_rgb_space', str, None),
        interp_type=interp_type,
        albedo_interp_type=_scalar(z, 'albedo_interp_type', str, interp_type),
        region_interp_type=_scalar(z, 'region_interp_type', str, 'nearest'),
    )
    grid.training_mode = _scalar(z, 'training_mode', str, 'intrinsic')
    density_data = z['density_data'].astype(np.float32, copy=False)
    albedo_data = z['albedo_data'].astype(np.float32, copy=False)
    shading_data = z['shading_data'].astype(np.float32, copy=False)
    residual_data = z['residual_data'].astype(np.float32, copy=False)
    if shading_data.shape[1] != 1:
        raise ValueError(f'{path}: scalar shading storage expected, got {shading_data.shape}')
    grid.density_data = nn.Parameter(torch.from_numpy(density_data).to(device=device))
    grid.albedo_data = nn.Parameter(torch.from_numpy(albedo_data).to(device=device))
    grid.shading_data = nn.Parameter(torch.from_numpy(shading_data).to(device=device))
    grid._replace_residual_storage_(
        torch.from_numpy(residual_data).to(device=device),
        trainable=component_representation != LOG_INTRINSIC_COMPONENT_REPRESENTATION,
    )
    grid.enforce_component_trainability_()
    grid.links = torch.from_numpy(z['links']).to(device=device)
    grid.capacity = grid.shading_data.size(0)
    grid._sync_auxiliary_tensors_device()
    _read_observed_cache(grid, z)
    return grid


# --- resampling ---


def _resample_axes(grid, reso, bounds):
    """Voxel-centre coordinates (X, Y, Z) of the new resolution in the current grid coordinates, and with bounds the
    new world box (lo, hi) (None otherwise)."""
    curr_reso = grid.links.shape
    dtype = torch.float32
    reso_facts = [0.5 * curr_reso[i] / reso[i] for i in range(3)]
    X, Y, Z = (
        torch.linspace(reso_facts[i] - 0.5, curr_reso[i] - reso_facts[i] - 0.5, reso[i], dtype=dtype) for i in range(3)
    )
    if bounds is None:
        return X, Y, Z, None
    # New voxel centres of the box [lo, hi] in the current grid coordinates (world2grid of the current box).
    new_lo = torch.tensor(bounds[0], dtype=torch.float64)
    new_hi = torch.tensor(bounds[1], dtype=torch.float64)
    old_lo = (grid.center - grid.radius).double()
    old_hi = (grid.center + grid.radius).double()
    curr = torch.tensor(list(curr_reso), dtype=torch.float64)
    n_new = torch.tensor(list(reso), dtype=torch.float64)
    first = new_lo + 0.5 * (new_hi - new_lo) / n_new
    last = new_hi - 0.5 * (new_hi - new_lo) / n_new
    g_first = (first - old_lo) / (old_hi - old_lo) * curr - 0.5
    g_last = (last - old_lo) / (old_hi - old_lo) * curr - 0.5
    X, Y, Z = (torch.linspace(float(g_first[i]), float(g_last[i]), reso[i], dtype=dtype) for i in range(3))
    return X, Y, Z, (new_lo, new_hi)


def _point_batches(axes, reso, device):
    """point_batch(index): the points (len(index), 3) of flat indices of the new grid in meshgrid ('ij') order, built
    per batch from the axis vectors instead of a dense [N, 3] array (2.5 GB at LLFF's 1408x1156x128)."""
    axes = [a.to(device=device) for a in axes]
    plane = reso[1] * reso[2]

    def point_batch(index):
        return torch.stack(
            (axes[0][index // plane], axes[1][(index // reso[2]) % reso[1]], axes[2][index % reso[2]]),
            dim=-1,
        )

    return point_batch


def _write_rows(out, start, values, total):
    """Write a batch result into one preallocated tensor (allocated at the first batch)."""
    if out is None:
        out = values.new_empty((total,) + tuple(values.shape[1:]))
    out[start : start + len(values)] = values
    return out


def _keep_mask(grid, reso, density, sigma_thresh, weight_thresh, cameras, weight_render_stop_thresh, max_elements):
    """Voxels of the new grid kept before dilation: largest compositing weight over the cameras >= weight_thresh, or
    without cameras activated density >= sigma_thresh; max_elements > 0 raises the threshold to bound the count."""
    device = grid.links.device
    if cameras is not None:
        gsz = torch.tensor(reso)
        offset = (grid._offset * gsz - 0.5).to(device=device)
        scaling = (grid._scaling * gsz).to(device=device)
        max_wt_grid = torch.zeros(reso, dtype=torch.float32, device=device)
        for cam in tqdm(cameras, total=len(cameras)):
            grid._grid_weight_render_cuda(density, cam, 0.5, weight_render_stop_thresh, offset, scaling, max_wt_grid)
        mask = max_wt_grid >= weight_thresh
        if max_elements > 0 and max_elements < max_wt_grid.numel() and max_elements < torch.count_nonzero(mask):
            bounded = torch.topk(max_wt_grid.view(-1), k=max_elements, sorted=False).values.min().item()
            weight_thresh = max(weight_thresh, bounded)
            print(' Readjusted weight thresh to fit to memory:', weight_thresh)
            mask = max_wt_grid >= weight_thresh
        return mask
    sigma = grid.act_fn(density)
    mask = sigma >= sigma_thresh
    if max_elements > 0 and max_elements < density.numel() and max_elements < torch.count_nonzero(mask):
        bounded = torch.topk(sigma.view(-1), k=max_elements, sorted=False).values.min().item()
        sigma_thresh = max(sigma_thresh, bounded)
        print(' Readjusted sigma thresh to fit to memory:', sigma_thresh)
        mask = sigma >= sigma_thresh
    return mask


def resample(
    grid,
    reso: Union[int, List[int]],
    sigma_thresh: float = 5.0,
    weight_thresh: float = 0.01,
    dilate: int = 2,
    cameras: Optional[List[Camera]] = None,
    weight_render_stop_thresh: float = 0.2,
    max_elements: int = 0,
    bounds: Optional[Tuple[List[float], List[float]]] = None,
):
    """Resample and sparsify the grid to resolution reso (int or 3 ints).

    Voxels are kept by their largest compositing weight over cameras (>= weight_thresh; OpenCV cameras, rendering
    stops at the transmittance weight_render_stop_thresh) or, without cameras, by activated density (>= sigma_thresh);
    the kept set is dilated `dilate` times (27 neighbours). bounds: optional (lo, hi) world box of the new grid inside
    the current one (density thresholding only). The observed-colour cache is cleared (rows are remapped)."""
    with torch.no_grad():
        device = grid.links.device
        if isinstance(reso, int):
            reso = [reso] * 3
        else:
            assert len(reso) == 3, "reso must be an integer or indexable object of 3 ints"

        grid.capacity = reduce(lambda x, y: x * y, reso)
        X, Y, Z, box = _resample_axes(grid, reso, bounds)
        n_points = grid.capacity
        point_batch = _point_batches((X, Y, Z), reso, device)

        batch_size = 720720
        density = None
        for i in tqdm(range(0, n_points, batch_size)):
            index = torch.arange(i, min(i + batch_size, n_points), device=device)
            batch_density, _, _, _ = grid.sample(point_batch(index), grid_coords=True, want_colors=False)
            density = _write_rows(density, i, batch_density, n_points)
        del index, batch_density
        grid.density_data.grad = None
        grid.albedo_data.grad = None
        grid.shading_data.grad = None
        if grid.has_residual_parameter:
            grid.residual_data.grad = None
        grid.sparse_grad_indexer = None

        density = density.view(reso)
        mask = _keep_mask(
            grid, reso, density, sigma_thresh, weight_thresh, cameras, weight_render_stop_thresh, max_elements
        )
        for _ in range(int(dilate)):
            mask = grid._dilate(mask)

        mask = mask.view(-1)
        density = density.view(-1)[mask]
        cnz = torch.count_nonzero(mask).item()

        # Components of the kept voxels.
        active_index = torch.nonzero(mask).squeeze(1)
        albedo = shading = residual = None
        for i in tqdm(range(0, len(active_index), batch_size)):
            _, batch_albedo, batch_shading, batch_residual = grid.sample(
                point_batch(active_index[i : i + batch_size]), grid_coords=True, want_colors=True
            )
            albedo = _write_rows(albedo, i, batch_albedo, cnz)
            shading = _write_rows(shading, i, batch_shading, cnz)
            same_rows = len(batch_residual) == len(batch_albedo)
            residual = _write_rows(residual, i, batch_residual, cnz) if same_rows else batch_residual
        del active_index

        albedo = albedo if albedo is not None else torch.empty_like(grid.albedo_data[:0])
        shading = shading if shading is not None else torch.empty_like(grid.shading_data[:0])
        residual = residual if residual is not None else torch.empty_like(grid.residual_data[:0])
        shading_channels = grid.shading_data.size(-1)
        residual_channels = grid.residual_data.size(-1)
        del grid.density_data
        del grid.albedo_data
        del grid.shading_data
        del grid.residual_data

        init_links = torch.cumsum(mask.to(torch.int32), dim=-1).int() - 1
        init_links[~mask] = -1

        grid.capacity = int(cnz)
        del mask
        grid.density_data = nn.Parameter(density.view(-1, 1).to(device=device))
        grid.albedo_data = nn.Parameter(albedo.view(-1, 3).to(device=device))
        grid.shading_data = nn.Parameter(shading.view(-1, shading_channels).to(device=device))
        if residual_channels == 0:
            residual_storage = torch.empty((0, 0), dtype=albedo.dtype, device=device)
        else:
            residual_storage = residual.view(-1, residual_channels).to(device=device)
        grid._replace_residual_storage_(residual_storage, trainable=residual_channels > 0)
        grid.enforce_component_trainability_()
        grid.links = init_links.view(reso).to(device=device)
        if box is not None:
            new_lo, new_hi = box
            grid.center = ((new_lo + new_hi) / 2).float()
            grid.radius = ((new_hi - new_lo) / 2).float()
            grid._offset = 0.5 * (1.0 - grid.center / grid.radius)
            grid._scaling = 0.5 / grid.radius
        grid._sync_auxiliary_tensors_device()
        grid.reset_observed_chroma()  # rows were remapped; the cache is rebuilt after upsampling
