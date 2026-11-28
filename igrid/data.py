"""Datasets and training rays: the image formation and ray batches shared by every dataset (DatasetBase), the
NeRF-Synthetic layout (NeRF-Synthetic, Synthetic4Relight, own object captures), LLFF (forward-facing, NDC), and the
cached training inputs of the pipelines (RGB and alpha caches, predicted-opacity confidence)."""

import copy
import json
import os
import time
from dataclasses import dataclass
from os import path
from pathlib import Path
from typing import List, Optional, Sequence, Union

import imageio
import numpy as np
import torch
import torch.cuda
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from igrid.model.utils import convert_to_ndc
from igrid.paths import DATA_CACHE

# --- image formation, rays and the dataset base class ---

RGB_COLOR_SPACES = ("srgb", "linear")


def validate_rgb_color_space(color_space: str) -> str:
    if color_space not in RGB_COLOR_SPACES:
        raise ValueError(f"Unsupported RGB color space {color_space!r}; expected one of {RGB_COLOR_SPACES}")
    return color_space


def srgb_to_linear(values: Union[np.ndarray, torch.Tensor]):
    """Decode unit-range standard sRGB values with the IEC 61966-2-1 EOTF."""
    if isinstance(values, torch.Tensor):
        return torch.where(
            values <= 0.04045,
            values / 12.92,
            torch.pow((values + 0.055) / 1.055, 2.4),
        )
    values = np.asarray(values)
    return np.where(
        values <= 0.04045,
        values / 12.92,
        np.power((values + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(values: Union[np.ndarray, torch.Tensor], *, clamp: bool = False):
    """Encode linear-light RGB values with the standard sRGB OETF.

    ``clamp=True`` is appropriate for display/metric images. Raw linear arrays
    should remain unclamped so out-of-range model output is still inspectable.
    """
    if isinstance(values, torch.Tensor):
        if clamp:
            values = values.clamp(0.0, 1.0)
        # ``torch.where`` evaluates both branches. Clamping the inactive
        # power branch at the OETF breakpoint (rather than zero) keeps its
        # fractional-power derivative finite for zero/negative predictions.
        # The selected linear branch remains the differentiable, unclamped
        # extension used by the display-loss path.
        nonlinear_values = values.clamp_min(0.0031308)
        return torch.where(
            values <= 0.0031308,
            12.92 * values,
            1.055 * torch.pow(nonlinear_values, 1.0 / 2.4) - 0.055,
        )
    values = np.asarray(values)
    if clamp:
        values = np.clip(values, 0.0, 1.0)
    # Match the tensor path: NumPy also evaluates both branches of ``where``.
    nonlinear_values = np.maximum(values, 0.0031308)
    return np.where(
        values <= 0.0031308,
        12.92 * values,
        1.055 * np.power(nonlinear_values, 1.0 / 2.4) - 0.055,
    )


@dataclass
class Rays:
    origins: Union[torch.Tensor, List[torch.Tensor]]
    dirs: Union[torch.Tensor, List[torch.Tensor]]
    # gt: alias of composited_gt (the reconstruction target).
    gt: Union[torch.Tensor, List[torch.Tensor]]
    alpha: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
    foreground_gt: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
    composited_gt: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
    image_alpha: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
    has_image_alpha: bool = False

    def __post_init__(self):
        if self.composited_gt is None:
            self.composited_gt = self.gt
        self.gt = self.composited_gt
        if self.foreground_gt is None:
            # Without source alpha the observed target serves both roles (no alpha is inferred).
            self.foreground_gt = self.composited_gt
        if self.has_image_alpha:
            if self.image_alpha is None:
                self.image_alpha = self.alpha
            if self.image_alpha is None:
                raise ValueError("has_image_alpha=True requires image_alpha")
            # alpha: alias of the declared source alpha.
            self.alpha = self.image_alpha
        else:
            # Without declared source alpha any alpha tensor is discarded (its values never declare alpha).
            self.image_alpha = None
            self.alpha = None

    def to(self, *args, **kwargs):
        origins = self.origins.to(*args, **kwargs)
        dirs = self.dirs.to(*args, **kwargs)
        foreground_gt = self.foreground_gt.to(*args, **kwargs)
        composited_gt = self.composited_gt.to(*args, **kwargs)
        image_alpha = self.image_alpha.to(*args, **kwargs) if self.image_alpha is not None else None
        return Rays(
            origins=origins,
            dirs=dirs,
            gt=composited_gt,
            foreground_gt=foreground_gt,
            composited_gt=composited_gt,
            image_alpha=image_alpha,
            has_image_alpha=self.has_image_alpha,
        )

    def __getitem__(self, key):
        origins = self.origins[key]
        dirs = self.dirs[key]
        foreground_gt = self.foreground_gt[key]
        composited_gt = self.composited_gt[key]
        image_alpha = self.image_alpha[key] if self.image_alpha is not None else None
        return Rays(
            origins=origins,
            dirs=dirs,
            gt=composited_gt,
            foreground_gt=foreground_gt,
            composited_gt=composited_gt,
            image_alpha=image_alpha,
            has_image_alpha=self.has_image_alpha,
        )

    def __len__(self):
        return self.origins.size(0)


@dataclass
class Intrin:
    fx: Union[float, torch.Tensor]
    fy: Union[float, torch.Tensor]
    cx: Union[float, torch.Tensor]
    cy: Union[float, torch.Tensor]

    def scale(self, scaling: float):
        return Intrin(self.fx * scaling, self.fy * scaling, self.cx * scaling, self.cy * scaling)

    def get(self, field: str, image_id: int = 0):
        val = self.__dict__[field]
        return val if isinstance(val, float) else val[image_id].item()


def select_or_shuffle_rays(
    rays_init: Rays,
    permutation: int = False,
    epoch_size: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
):
    n_rays = rays_init.origins.size(0)
    n_samp = n_rays if (epoch_size is None) else epoch_size
    if permutation:
        indexer = torch.randperm(n_rays, device='cpu')[:n_samp]
    else:
        indexer = torch.randint(n_rays, (n_samp,), device='cpu')
    return rays_init[indexer].to(device=device)


def compute_ssim(
    img0,
    img1,
    max_val=1.0,
    filter_size=11,
    filter_sigma=1.5,
    k1=0.01,
    k2=0.03,
    return_map=False,
):
    """Computes SSIM from two images.

    This function was modeled after tf.image.ssim, and should produce comparable
    output.

    Args:
      img0: torch.tensor. An image of size [..., width, height, num_channels].
      img1: torch.tensor. An image of size [..., width, height, num_channels].
      max_val: float > 0. The maximum magnitude that `img0` or `img1` can have.
      filter_size: int >= 1. Window size.
      filter_sigma: float > 0. The bandwidth of the Gaussian used for filtering.
      k1: float > 0. One of the SSIM dampening parameters.
      k2: float > 0. One of the SSIM dampening parameters.
      return_map: Bool. If True, will cause the per-pixel SSIM "map" to returned

    Returns:
      Each image's mean SSIM, or a tensor of individual values if `return_map`.
    """
    device = img0.device
    ori_shape = img0.size()
    width, height, num_channels = ori_shape[-3:]
    img0 = img0.view(-1, width, height, num_channels).permute(0, 3, 1, 2)
    img1 = img1.view(-1, width, height, num_channels).permute(0, 3, 1, 2)
    batch_size = img0.shape[0]

    # Construct a 1D Gaussian blur filter.
    hw = filter_size // 2
    shift = (2 * hw - filter_size + 1) / 2
    f_i = ((torch.arange(filter_size, device=device) - hw + shift) / filter_sigma) ** 2
    filt = torch.exp(-0.5 * f_i)
    filt /= torch.sum(filt)

    # Blur in x and y (faster than the 2D convolution).
    # z is a tensor of size [B, H, W, C]
    filt_fn1 = lambda z: F.conv2d(
        z, filt.view(1, 1, -1, 1).repeat(num_channels, 1, 1, 1), padding=[hw, 0], groups=num_channels
    )
    filt_fn2 = lambda z: F.conv2d(
        z, filt.view(1, 1, 1, -1).repeat(num_channels, 1, 1, 1), padding=[0, hw], groups=num_channels
    )

    # Vmap the blurs to the tensor size, and then compose them.
    filt_fn = lambda z: filt_fn1(filt_fn2(z))
    mu0 = filt_fn(img0)
    mu1 = filt_fn(img1)
    mu00 = mu0 * mu0
    mu11 = mu1 * mu1
    mu01 = mu0 * mu1
    sigma00 = filt_fn(img0**2) - mu00
    sigma11 = filt_fn(img1**2) - mu11
    sigma01 = filt_fn(img0 * img1) - mu01

    # Clip the variances and covariances to valid values.
    # Variance must be non-negative:
    sigma00 = torch.clamp(sigma00, min=0.0)
    sigma11 = torch.clamp(sigma11, min=0.0)
    sigma01 = torch.sign(sigma01) * torch.min(torch.sqrt(sigma00 * sigma11), torch.abs(sigma01))

    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2
    numer = (2 * mu01 + c1) * (2 * sigma01 + c2)
    denom = (mu00 + mu11 + c1) * (sigma00 + sigma11 + c2)
    ssim_map = numer / denom
    ssim = torch.mean(ssim_map.reshape([-1, num_channels * width * height]), dim=-1)
    return ssim_map if return_map else ssim


# Rather ugly pose generation code, derived from NeRF
def _trans_t(t):
    return np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, t],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def _rot_phi(phi):
    return np.array(
        [
            [1, 0, 0, 0],
            [0, np.cos(phi), -np.sin(phi), 0],
            [0, np.sin(phi), np.cos(phi), 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def _rot_theta(th):
    return np.array(
        [
            [np.cos(th), 0, -np.sin(th), 0],
            [0, 1, 0, 0],
            [np.sin(th), 0, np.cos(th), 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def pose_spherical(
    theta: float, phi: float, radius: float, offset: Optional[np.ndarray] = None, vec_up: Optional[np.ndarray] = None
):
    """
        Generate spherical rendering poses, from NeRF. Forgive the code horror
    :return: r (3,), t (3,)
    """
    c2w = _trans_t(radius)
    c2w = _rot_phi(phi / 180.0 * np.pi) @ c2w
    c2w = _rot_theta(theta / 180.0 * np.pi) @ c2w
    c2w = (
        np.array(
            [[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        @ c2w
    )
    if vec_up is not None:
        vec_up = vec_up / np.linalg.norm(vec_up)
        vec_1 = np.array([vec_up[0], -vec_up[2], vec_up[1]])
        vec_2 = np.cross(vec_up, vec_1)

        trans = np.eye(4, 4, dtype=np.float32)
        trans[:3, 0] = vec_1
        trans[:3, 1] = vec_2
        trans[:3, 2] = vec_up
        c2w = trans @ c2w
    c2w = c2w @ np.diag(np.array([1, -1, -1, 1], dtype=np.float32))
    if offset is not None:
        c2w[:3, 3] += offset
    return c2w


SOURCE_RGB_ALPHA_MODES = ("straight", "premultiplied")


@dataclass(frozen=True)
class ImageTargets:
    """Working-space targets for one image.

    ``image_alpha`` is ``None`` for a source without alpha, even when the
    image is fully opaque. This distinction is semantic: callers must not
    infer source-alpha provenance from pixel values.
    """

    foreground_gt: torch.Tensor
    composited_gt: torch.Tensor
    image_alpha: Optional[torch.Tensor]
    has_image_alpha: bool


def _area_resize(image: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Area-resize one HWC image without changing its target semantics."""
    height, width = (int(size[0]), int(size[1]))
    if tuple(image.shape[:2]) == (height, width):
        return image
    return (
        F.interpolate(
            image.permute(2, 0, 1).unsqueeze(0),
            size=(height, width),
            mode="area",
        )
        .squeeze(0)
        .permute(1, 2, 0)
    )


def _unpremultiply_source(
    rgb: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Recover straight source RGB while making transparent garbage harmless."""
    positive = alpha > 0.0
    safe_alpha = alpha.clamp_min(torch.finfo(rgb.dtype).eps)
    return torch.where(positive, rgb / safe_alpha, torch.zeros_like(rgb))


def alpha_aware_resize(
    foreground_gt: torch.Tensor,
    image_alpha: Optional[torch.Tensor],
    size: Sequence[int],
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Area-resize straight foreground without mixing transparent RGB.

    The foreground is premultiplied by coverage before filtering, then safely
    unpremultiplied only where the resulting coverage is positive. This is
    the same operation for source straight RGB and for foreground already
    recovered from an explicitly declared premultiplied source.
    """
    if image_alpha is None:
        return _area_resize(foreground_gt, size), None
    if image_alpha.shape != foreground_gt.shape[:-1] + (1,):
        raise ValueError(
            "image_alpha must have shape HxWx1 matching foreground RGB; got "
            f"{tuple(image_alpha.shape)} for {tuple(foreground_gt.shape)}"
        )
    filtered_alpha = _area_resize(image_alpha, size)
    filtered_premultiplied = _area_resize(foreground_gt * image_alpha, size)
    safe_alpha = filtered_alpha.clamp_min(torch.finfo(foreground_gt.dtype).eps)
    filtered_foreground = torch.where(
        filtered_alpha > 0.0,
        filtered_premultiplied / safe_alpha,
        torch.zeros_like(filtered_premultiplied),
    )
    return filtered_foreground, filtered_alpha


def compose_foreground(
    foreground_gt: torch.Tensor,
    image_alpha: Optional[torch.Tensor],
    background_rgb: torch.Tensor,
) -> torch.Tensor:
    """Return the background-composited target in the working RGB space."""
    if image_alpha is None:
        return foreground_gt
    background_rgb = background_rgb.to(
        device=foreground_gt.device,
        dtype=foreground_gt.dtype,
    ).reshape(1, 1, 3)
    return image_alpha * foreground_gt + (1.0 - image_alpha) * background_rgb


def build_image_targets(
    image: torch.Tensor,
    *,
    rgb_color_space: str,
    background_rgb: torch.Tensor,
    source_rgb_alpha_mode: str,
    size: Optional[Sequence[int]] = None,
) -> ImageTargets:
    """Decode, resize, and split one 3/4-channel source image.

    Source RGB is declared as either straight or premultiplied. The latter is
    safely unpremultiplied before the optional sRGB EOTF so no arbitrary RGB
    stored below transparent pixels reaches foreground losses or caches.
    """
    validate_rgb_color_space(rgb_color_space)
    if source_rgb_alpha_mode not in SOURCE_RGB_ALPHA_MODES:
        raise ValueError(
            f"source_rgb_alpha_mode must be one of {SOURCE_RGB_ALPHA_MODES}, got {source_rgb_alpha_mode!r}"
        )
    if image.ndim != 3 or image.size(-1) not in (3, 4):
        raise ValueError(f"image must be an HxWx3 or HxWx4 tensor, got {tuple(image.shape)}")

    image = image.to(dtype=torch.float32)
    foreground = image[..., :3]
    has_image_alpha = image.size(-1) == 4
    image_alpha = image[..., 3:4] if has_image_alpha else None
    if image_alpha is not None and source_rgb_alpha_mode == "premultiplied":
        foreground = _unpremultiply_source(foreground, image_alpha)
    if rgb_color_space == "linear":
        foreground = srgb_to_linear(foreground)
    if size is not None:
        foreground, image_alpha = alpha_aware_resize(foreground, image_alpha, size)
    composited = compose_foreground(foreground, image_alpha, background_rgb)
    return ImageTargets(
        foreground_gt=foreground,
        composited_gt=composited,
        image_alpha=image_alpha,
        has_image_alpha=has_image_alpha,
    )


class DatasetBase:
    split: str
    permutation: bool
    epoch_size: Optional[int]
    n_images: int
    h_full: int
    w_full: int
    intrins_full: Intrin
    c2w: torch.Tensor  # C2W OpenCV poses
    gt: Union[torch.Tensor, List[torch.Tensor]]  # RGB images
    device: Union[str, torch.device]

    def __init__(self):
        self.ndc_coeffs = (-1, -1)
        self.use_sphere_bound = False
        self.should_use_background = True  # a hint
        self.use_sphere_bound = True
        self.scene_center = [0.0, 0.0, 0.0]
        self.scene_radius = [1.0, 1.0, 1.0]
        self.permutation = False

    def shuffle_rays(self):
        """
        Shuffle all rays
        """
        if self.split == "train":
            del self.rays
            self.rays = select_or_shuffle_rays(self.rays_init, self.permutation, self.epoch_size, self.device)

    def gen_rays(self, factor=1):
        # Generate rays
        self.factor = factor
        self.h = self.h_full // factor
        self.w = self.w_full // factor
        true_factor = self.h_full / self.h
        self.intrins = self.intrins_full.scale(1.0 / true_factor)
        yy, xx = torch.meshgrid(
            torch.arange(self.h, dtype=torch.float32) + 0.5,
            torch.arange(self.w, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        xx = (xx - self.intrins.cx) / self.intrins.fx
        yy = (yy - self.intrins.cy) / self.intrins.fy
        zz = torch.ones_like(xx)
        dirs = torch.stack((xx, yy, zz), dim=-1)  # OpenCV convention
        dirs /= torch.norm(dirs, dim=-1, keepdim=True)
        dirs = dirs.reshape(1, -1, 3, 1)
        del xx, yy, zz
        dirs = (self.c2w[:, None, :3, :3] @ dirs)[..., 0]

        composited_images = getattr(self, "composited_gt", self.gt)
        foreground_images = getattr(self, "foreground_gt", composited_images)
        has_image_alpha = bool(getattr(self, "has_image_alpha", False))
        image_alpha = getattr(self, "image_alpha", None)
        background_rgb = getattr(
            self,
            "background_rgb",
            torch.zeros(3, dtype=composited_images.dtype),
        )
        if has_image_alpha and image_alpha is None:
            raise ValueError("has_image_alpha=True requires dataset image_alpha")

        if factor != 1:
            foreground_rows = []
            composited_rows = []
            alpha_rows = []
            for image_id in range(self.n_images):
                resized_foreground, resized_alpha = alpha_aware_resize(
                    foreground_images[image_id],
                    image_alpha[image_id] if has_image_alpha else None,
                    (self.h, self.w),
                )
                resized_composited = compose_foreground(
                    resized_foreground,
                    resized_alpha,
                    background_rgb,
                )
                foreground_rows.append(resized_foreground)
                composited_rows.append(resized_composited)
                if resized_alpha is not None:
                    alpha_rows.append(resized_alpha)
            foreground_gt = torch.stack(foreground_rows).reshape(self.n_images, -1, 3)
            composited_gt = torch.stack(composited_rows).reshape(self.n_images, -1, 3)
            image_alpha_rows = torch.stack(alpha_rows).reshape(self.n_images, -1, 1) if has_image_alpha else None
        else:
            foreground_gt = foreground_images.reshape(self.n_images, -1, 3)
            composited_gt = composited_images.reshape(self.n_images, -1, 3)
            image_alpha_rows = image_alpha.reshape(self.n_images, -1, 1) if has_image_alpha else None
        origins = self.c2w[:, None, :3, 3].expand(-1, self.h * self.w, -1).contiguous()
        if self.split == "train":
            origins = origins.view(-1, 3)
            dirs = dirs.view(-1, 3)
            foreground_gt = foreground_gt.reshape(-1, 3)
            composited_gt = composited_gt.reshape(-1, 3)
            if image_alpha_rows is not None:
                image_alpha_rows = image_alpha_rows.reshape(-1, 1)

        self.rays_init = Rays(
            origins=origins,
            dirs=dirs,
            gt=composited_gt,
            foreground_gt=foreground_gt,
            composited_gt=composited_gt,
            image_alpha=image_alpha_rows,
            has_image_alpha=has_image_alpha,
        )
        self.rays = self.rays_init

    def get_image_size(self, i: int):
        # H, W
        if hasattr(self, 'image_size'):
            return tuple(self.image_size[i])
        else:
            return self.h, self.w


# --- NeRF-Synthetic layout ---


def image_path(folder, frame):
    path = Path(folder) / frame['file_path']
    standard = path if path.suffix else path.with_suffix('.png')
    if standard.is_file():
        return standard
    synthetic_path = s4r_image_path

    return synthetic_path(path) or standard


def read_image(path):
    """Unit-range RGB(A); Synthetic4Relight training EXR is precomposited RGB."""
    import imageio.v2 as imageio
    import numpy as np

    if Path(path).name.endswith('_rgb.exr'):
        return read_white_rgb(path)
    return np.asarray(imageio.imread(path), dtype=np.float32) / 255.0


def image_size(path):
    from PIL import Image

    if Path(path).name.endswith('_rgb.exr'):
        path = mask_path(path)
    with Image.open(path) as image:
        return image.size


def s4r_image_path(stem):
    stem = Path(stem)
    for suffix in ('_rgb.exr', '_rgba.png'):
        candidate = stem.with_name(stem.name + suffix)
        if candidate.is_file():
            return candidate
    return None


def mask_path(path):
    path = Path(path)
    return path.with_name(path.name.removesuffix('_rgb.exr') + '_mask.png')


def read_white_rgb(path):
    """Offline EXR+mask -> finite float32 sRGB (standard curve) RGB, with no returned alpha."""
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
    import cv2

    path = Path(path)
    linear = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if linear is None or linear.ndim != 3 or linear.shape[2] != 3 or not np.isfinite(linear).all():
        raise ValueError(f'Expected finite RGB EXR: {path}')
    with Image.open(mask_path(path)) as image:
        if image.mode != 'L':
            raise ValueError(f'Expected grayscale coverage mask: {path}')
        alpha = np.asarray(image, dtype=np.float32)[..., None] / 255.0
    if alpha.shape[:2] != linear.shape[:2]:
        raise ValueError(f'RGB/mask size mismatch: {path}')
    # Standard sRGB curve, not gamma 2.2.
    x = np.clip(linear[..., ::-1], 0.0, 1.0)
    rgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-12) ** np.float32(1 / 2.4) - 0.055).astype(
        np.float32
    )
    return (rgb * alpha + 1.0 - alpha).astype(np.float32)


def albedo_paths(root, frames):
    """Evaluation-only RGB/albedo pairs share transforms_test.json cameras."""
    root = Path(root)
    paths = []
    for frame in frames:
        stem = root / frame['file_path']
        rgb = stem.with_name(stem.name + '_rgba.png')
        albedo = stem.with_name(stem.name + '_albedo.png')
        if not rgb.is_file() or not albedo.is_file():
            return None
        with Image.open(rgb) as a, Image.open(albedo) as b:
            if a.mode != 'RGBA' or b.mode != 'RGBA' or a.size != b.size:
                raise ValueError(f'Expected matching evaluation RGBA pair: {stem}')
        paths.append(albedo)
    return paths


def read_albedo(path, shape):
    """Evaluation-only gamma PNG -> linear white GT and RGB alpha mask.

    Synthetic4Relight albedo PNG is display/gamma encoded, unlike the
    linear albedo PNG convention in our NeRF-synthetic evaluator.
    """
    path = Path(path)
    height, width = shape
    rgb_path = path.with_name(path.name.removesuffix('_albedo.png') + '_rgba.png')
    with Image.open(path) as image:
        if image.mode != 'RGBA':
            raise ValueError('Expected Synthetic4Relight albedo RGBA')
        rgba = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    with Image.open(rgb_path) as image:
        if image.mode != 'RGBA':
            raise ValueError('Expected Synthetic4Relight RGB RGBA')
        alpha = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32)[..., 3] / 255.0
    return rgba[..., :3] ** np.float32(2.2) * rgba[..., 3:4] + 1.0 - rgba[..., 3:4], alpha > 0


class NeRFDataset(DatasetBase):
    """
    NeRF dataset loader

    WARNING: this is only intended for use with NeRF Blender data!!!!
    """

    focal: float
    c2w: torch.Tensor  # (n_images, 4, 4)
    gt: torch.Tensor  # alias of composited_gt (n_images, h, w, 3)
    foreground_gt: torch.Tensor  # Straight foreground target
    composited_gt: torch.Tensor  # Reconstruction target
    h: int
    w: int
    n_images: int
    rays: Optional[Rays]
    split: str

    def __init__(
        self,
        root,
        split,
        epoch_size: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
        scene_scale: Optional[float] = None,
        factor: int = 1,
        scale: Optional[float] = None,
        permutation: bool = True,
        white_bkgd: bool = True,
        rgb_color_space: str = "srgb",
        n_images=None,
        **kwargs,
    ):
        super().__init__()
        assert path.isdir(root), f"'{root}' is not a directory"

        if scene_scale is None:
            scene_scale = 2 / 3
        if scale is None:
            scale = 1.0
        if rgb_color_space not in RGB_COLOR_SPACES:
            raise ValueError(f"rgb_color_space must be one of {RGB_COLOR_SPACES}, got {rgb_color_space!r}")
        self.device = device
        self.rgb_color_space = rgb_color_space
        self.permutation = permutation
        self.epoch_size = epoch_size
        all_c2w = []
        all_foreground = []
        all_composited = []
        all_alpha = []
        alpha_presence = []
        self.source_rgb_alpha_mode = "straight"
        self.background_rgb = torch.full((3,), 1.0 if white_bkgd else 0.0, dtype=torch.float32)

        split_name = split if split != "test_train" else "train"
        data_json = path.join(root, "transforms_" + split_name + ".json")

        j = json.load(open(data_json, "r"))

        # OpenGL -> OpenCV
        cam_trans = torch.diag(torch.tensor([1, -1, -1, 1], dtype=torch.float32))

        # decode every frame in a thread pool (the image decoders release the GIL), then build the targets in order
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, min(16, len(os.sched_getaffinity(0))))) as pool:
            decoded = list(pool.map(read_image, [image_path(root, frame) for frame in j["frames"]]))
        for frame, image in zip(j["frames"], decoded):
            c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
            c2w = c2w @ cam_trans  # To OpenCV

            source_image = torch.from_numpy(image)
            target_size = None
            if scale < 1.0:
                full_size = list(source_image.shape[:2])
                target_size = tuple(round(hw * scale) for hw in full_size)
            targets = build_image_targets(
                source_image,
                rgb_color_space=rgb_color_space,
                background_rgb=self.background_rgb,
                source_rgb_alpha_mode=self.source_rgb_alpha_mode,
                size=target_size,
            )
            all_foreground.append(targets.foreground_gt)
            all_composited.append(targets.composited_gt)
            alpha_presence.append(targets.has_image_alpha)
            if targets.has_image_alpha:
                all_alpha.append(targets.image_alpha)

            all_c2w.append(c2w)
        focal = float(0.5 * all_composited[0].shape[1] / np.tan(0.5 * j["camera_angle_x"]))
        self.c2w = torch.stack(all_c2w)
        self.c2w[:, :3, 3] *= scene_scale

        if len(set(alpha_presence)) != 1:
            raise ValueError(
                "NeRF source frames mix RGB and RGBA payloads; declare one alpha convention for the entire dataset"
            )
        self.has_image_alpha = alpha_presence[0]
        self.foreground_gt = torch.stack(all_foreground)
        self.composited_gt = torch.stack(all_composited)
        self.gt = self.composited_gt
        self.image_alpha = torch.stack(all_alpha) if self.has_image_alpha else None
        if self.has_image_alpha:
            self.alpha = self.image_alpha

        self.n_images, self.h_full, self.w_full, _ = self.gt.shape
        # Choose a subset of training images
        if n_images is not None:
            if n_images > self.n_images:
                print(f'using {self.n_images} available training views instead of the requested {n_images}.')
                n_images = self.n_images
            self.n_images = n_images
            self.foreground_gt = self.foreground_gt[0:n_images, ...]
            self.composited_gt = self.composited_gt[0:n_images, ...]
            self.gt = self.composited_gt
            if self.has_image_alpha:
                self.image_alpha = self.image_alpha[0:n_images, ...]
                self.alpha = self.image_alpha
            self.c2w = self.c2w[0:n_images, ...]

        self.intrins_full: Intrin = Intrin(focal, focal, self.w_full * 0.5, self.h_full * 0.5)

        self.split = split
        self.scene_scale = scene_scale
        if self.split == "train":
            self.gen_rays(factor=factor)
        else:
            # Rays are not needed for testing
            self.h, self.w = self.h_full, self.w_full
            self.intrins: Intrin = self.intrins_full

        self.should_use_background = False  # Give warning


# --- LLFF (forward-facing, NDC) ---


def _load_data(basedir):
    """Poses (3, 4, N), depth bounds (2, N) and intrinsics (h, w, f or h, w, fx, fy, cx, cy) of an LLFF scene."""
    poses_arr = np.load(os.path.join(basedir, "poses_bounds.npy"))
    shape = 5

    # poses_bounds rows: [R | T | intrinsic] (3 x shape) and the two depth bounds; intrinsics shared by all images
    if os.path.isfile(os.path.join(basedir, "hwf_cxcy.npy")):
        shape = 4
        # h, w, fx, fy, cx, cy
        intrinsic_arr = np.load(os.path.join(basedir, "hwf_cxcy.npy"))

    poses = poses_arr[:, :-2].reshape([-1, 3, shape]).transpose([1, 2, 0])
    bds = poses_arr[:, -2:].transpose([1, 0])

    if not os.path.isfile(os.path.join(basedir, "hwf_cxcy.npy")):
        intrinsic_arr = poses[:, 4, 0]
        poses = poses[:, :4, :]

    imgdir = os.path.join(basedir, "images")
    imgfiles = [f for f in sorted(os.listdir(imgdir)) if f.endswith("JPG") or f.endswith("jpg") or f.endswith("png")]
    if poses.shape[-1] != len(imgfiles):
        raise ValueError(f"{basedir}: {len(imgfiles)} images but {poses.shape[-1]} poses")
    return poses, bds, intrinsic_arr


def normalize(x):
    return x / np.linalg.norm(x)


def viewmatrix(z, up, pos):
    vec2 = normalize(z)
    vec1_avg = up
    vec0 = normalize(np.cross(vec1_avg, vec2))
    vec1 = normalize(np.cross(vec2, vec0))
    m = np.stack([vec0, vec1, vec2, pos], 1)
    return m


def poses_avg(poses):
    # poses [images, 3, 4] not [images, 3, 5]
    # hwf = poses[0,:3, -1:]

    center = poses[:, :3, 3].mean(0)
    vec2 = normalize(poses[:, :3, 2].sum(0))
    up = poses[:, :3, 1].sum(0)
    c2w = np.concatenate([viewmatrix(vec2, up, center)], 1)

    return c2w


def render_path_spiral(c2w, up, rads, focal, zrate, rots, N):
    render_poses = []
    rads = np.array(list(rads) + [1.0])
    # hwf = c2w[:,4:5]

    for theta in np.linspace(0.0, 2.0 * np.pi * rots, N + 1)[:-1]:
        c = np.dot(
            c2w[:3, :4],
            np.array([np.cos(theta), -np.sin(theta), -np.sin(theta * zrate), 1.0]) * rads,
        )
        z = normalize(c - np.dot(c2w[:3, :4], np.array([0, 0, -focal, 1.0])))
        # render_poses.append(np.concatenate([viewmatrix(z, up, c), hwf], 1))
        render_poses.append(viewmatrix(z, up, c))
    return render_poses


def recenter_poses(poses):
    # poses [images, 3, 4]
    poses_ = poses + 0
    bottom = np.reshape([0, 0, 0, 1.0], [1, 4])
    c2w = poses_avg(poses)
    c2w = np.concatenate([c2w[:3, :4], bottom], -2)

    bottom = np.tile(np.reshape(bottom, [1, 1, 4]), [poses.shape[0], 1, 1])
    poses = np.concatenate([poses[:, :3, :4], bottom], -2)

    poses = np.linalg.inv(c2w) @ poses
    poses_[:, :3, :4] = poses[:, :3, :4]
    poses = poses_
    return poses


def load_llff_data(basedir, bd_factor=0.75, split_train_val=8):
    """LLFF poses (N, 3, 4; recentred, scaled so the nearest bound is 1 / bd_factor), the spiral render path and the
    reference view (training view closest to the mean pose) with its depth bounds."""
    poses, bds, intrinsic = _load_data(basedir)

    # Correct rotation matrix ordering and move variable dim to axis 0: [3, 4, images] -> [images, 3, 4]
    poses = np.concatenate([poses[:, 1:2, :], -poses[:, 0:1, :], poses[:, 2:, :]], 1)
    poses = np.moveaxis(poses, -1, 0).astype(np.float32)
    bds = np.moveaxis(bds, -1, 0).astype(np.float32)

    # Rescale if bd_factor is provided
    sc = 1.0 if bd_factor is None else 1.0 / (bds.min() * bd_factor)
    poses[:, :3, 3] *= sc
    bds *= sc

    poses = recenter_poses(poses)
    c2w = poses_avg(poses)
    up = normalize(poses[:, :3, 1].sum(0))

    # focus depth of the spiral path
    close_depth, inf_depth = bds.min() * 0.9, bds.max() * 5.0
    dt = 0.75
    mean_dz = 1.0 / ((1.0 - dt) / close_depth + dt / inf_depth)
    focal = mean_dz

    # Get radii for spiral path
    tt = poses[:, :3, 3]
    rads = np.percentile(np.abs(tt), 90, 0)
    render_poses = render_path_spiral(c2w, up, rads, focal, zrate=0.5, rots=2, N=120)

    render_poses = np.array(render_poses).astype(np.float32)
    # reference_view_id should stay in train set only
    validation_ids = np.arange(poses.shape[0])
    validation_ids[::split_train_val] = -1
    validation_ids = validation_ids < 0
    train_ids = np.logical_not(validation_ids)
    train_poses = poses[train_ids]
    train_bds = bds[train_ids]
    c2w = poses_avg(train_poses)

    dists = np.sum(np.square(c2w[:3, 3] - train_poses[:, :3, 3]), -1)
    reference_view_id = np.argmin(dists)
    reference_depth = train_bds[reference_view_id]

    return (reference_depth, reference_view_id, render_poses, poses, intrinsic)


class LLFFDataset(DatasetBase):
    """
    LLFF dataset loader adapted from NeX code
    Some arguments are inherited from them and not super useful in our case
    """

    def __init__(
        self,
        root: str,
        split: str,
        epoch_size: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
        permutation: bool = True,
        factor: int = 1,
        ref_img: str = "",
        scale: Optional[float] = 1.0 / 4.0,  # 4x downsample
        dmin: float = -1,
        dmax: int = -1,
        invz: int = 0,
        transform=None,
        hold_every=8,
        offset=250,
        white_bkgd: bool = True,
        rgb_color_space: str = "srgb",
        **kwargs,
    ):
        super().__init__()
        if scale is None:
            scale = 1.0 / 4.0  # Default 1/4 size for LLFF data since it's huge
        if rgb_color_space not in RGB_COLOR_SPACES:
            raise ValueError(f"rgb_color_space must be one of {RGB_COLOR_SPACES}, got {rgb_color_space!r}")
        self.scale = scale
        self.rgb_color_space = rgb_color_space
        self.source_rgb_alpha_mode = "straight"
        self.background_rgb = torch.full((3,), 1.0 if white_bkgd else 0.0, dtype=torch.float32)
        self.dataset = root
        self.epoch_size = epoch_size
        self.device = device
        self.permutation = permutation
        self.split = split
        self.transform = transform
        self.sfm = SfMData(
            root,
            ref_img=ref_img,
            dmin=dmin,
            dmax=dmax,
            invz=invz,
            scale=scale,
            offset=offset,
            hold_every=hold_every,
        )

        assert len(self.sfm.cams) == 1, "Currently assuming 1 camera for simplicity, please feel free to extend"

        self.imgs = []
        is_train_split = split.endswith('train')
        for i, ind in enumerate(self.sfm.imgs):
            img = self.sfm.imgs[ind]
            img_train_split = ind % hold_every > 0
            if is_train_split == img_train_split:
                self.imgs.append(img)
        self.is_train_split = is_train_split

        self._load_images()
        self.n_images, self.h_full, self.w_full, _ = self.gt.shape
        assert self.h_full == self.sfm.ref_cam["height"]
        assert self.w_full == self.sfm.ref_cam["width"]

        self.intrins_full = Intrin(
            self.sfm.ref_cam['fx'], self.sfm.ref_cam['fy'], self.sfm.ref_cam['px'], self.sfm.ref_cam['py']
        )

        self.ndc_coeffs = (2 * self.intrins_full.fx / self.w_full, 2 * self.intrins_full.fy / self.h_full)
        if self.split == "train":
            self.gen_rays(factor=factor)
        else:
            # Rays are not needed for testing
            self.h, self.w = self.h_full, self.w_full
            self.intrins = self.intrins_full
        self.should_use_background = False  # Give warning

    def _load_images(self):
        scale = self.scale

        all_foreground = []
        all_composited = []
        all_alpha = []
        alpha_presence = []
        all_c2w = []
        bottom = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        global_w2rc = np.concatenate([self.sfm.ref_img['r'], self.sfm.ref_img['t']], axis=1)
        global_w2rc = np.concatenate([global_w2rc, bottom], axis=0).astype(np.float64)
        for idx in tqdm(range(len(self.imgs))):
            R = self.imgs[idx]["R"].astype(np.float64)
            t = self.imgs[idx]["center"].astype(np.float64)
            c2w = np.concatenate([R, t], axis=1)
            c2w = np.concatenate([c2w, bottom], axis=0)
            # c2w = global_w2rc @ c2w
            all_c2w.append(torch.from_numpy(c2w.astype(np.float32)))

            if 'path' in self.imgs[idx]:
                img_path = self.imgs[idx]["path"]
                img_path = os.path.join(self.dataset, img_path)
                if not os.path.isfile(img_path):
                    path_noext = os.path.splitext(img_path)[0]
                    # Hack: also try png
                    if os.path.exists(path_noext + '.png'):
                        img_path = path_noext + '.png'
                img = imageio.imread(img_path)
                target_size = None
                if scale != 1 and not self.sfm.use_integral_scaling:
                    h, w = img.shape[:2]
                    if self.sfm.dataset_type == "deepview":
                        newh = int(h * scale)  # always floor down height
                        neww = round(w * scale)
                    else:
                        newh = round(h * scale)
                        neww = round(w * scale)
                    target_size = (newh, neww)
                targets = build_image_targets(
                    torch.from_numpy(img).float() / 255.0,
                    rgb_color_space=self.rgb_color_space,
                    background_rgb=self.background_rgb,
                    source_rgb_alpha_mode=self.source_rgb_alpha_mode,
                    size=target_size,
                )
                all_foreground.append(targets.foreground_gt)
                all_composited.append(targets.composited_gt)
                alpha_presence.append(targets.has_image_alpha)
                if targets.has_image_alpha:
                    all_alpha.append(targets.image_alpha)
        if len(set(alpha_presence)) != 1:
            raise ValueError(
                "LLFF source frames mix RGB and RGBA payloads; declare one alpha convention for the entire dataset"
            )
        self.has_image_alpha = alpha_presence[0]
        self.foreground_gt = torch.stack(all_foreground)
        self.composited_gt = torch.stack(all_composited)
        self.gt = self.composited_gt
        self.image_alpha = torch.stack(all_alpha) if self.has_image_alpha else None
        if self.has_image_alpha:
            self.alpha = self.image_alpha
        self.c2w = torch.stack(all_c2w)
        bds_scale = 1.0
        self.z_bounds = [self.sfm.dmin * bds_scale, self.sfm.dmax * bds_scale]
        if bds_scale != 1.0:
            self.c2w[:, :3, 3] *= bds_scale

        if not self.is_train_split:
            render_c2w = []
            for idx in tqdm(range(len(self.sfm.render_poses))):
                R = self.sfm.render_poses[idx]["R"].astype(np.float64)
                t = self.sfm.render_poses[idx]["center"].astype(np.float64)
                c2w = np.concatenate([R, t], axis=1)
                c2w = np.concatenate([c2w, bottom], axis=0)
                render_c2w.append(torch.from_numpy(c2w.astype(np.float32)))
            self.render_c2w = torch.stack(render_c2w)
            if bds_scale != 1.0:
                self.render_c2w[:, :3, 3] *= bds_scale

        # Padded bounds
        radx = 1 + 2 * self.sfm.offset / self.gt.size(2)
        rady = 1 + 2 * self.sfm.offset / self.gt.size(1)
        radz = 1.0
        self.scene_center = [0.0, 0.0, 0.0]
        self.scene_radius = [radx, rady, radz]
        self.use_sphere_bound = False

    def gen_rays(self, factor=1):
        super().gen_rays(factor)
        # To NDC (currently, we are normalizing these rays unlike NeRF,
        # may not be ideal)
        origins, dirs = convert_to_ndc(self.rays.origins, self.rays.dirs, self.ndc_coeffs)
        dirs /= torch.norm(dirs, dim=-1, keepdim=True)

        self.rays_init = Rays(
            origins=origins,
            dirs=dirs,
            gt=self.rays.composited_gt,
            foreground_gt=self.rays.foreground_gt,
            composited_gt=self.rays.composited_gt,
            image_alpha=self.rays.image_alpha,
            has_image_alpha=self.rays.has_image_alpha,
        )
        self.rays = self.rays_init


class SfMData:
    def __init__(
        self,
        root,
        ref_img="",
        scale=1,
        dmin=0,
        dmax=0,
        invz=0,
        offset=200,
        hold_every=8,
    ):
        self.scale = scale
        self.ref_cam = None
        self.ref_img = None
        self.render_poses = None
        self.dmin = dmin
        self.dmax = dmax
        self.invz = invz
        self.dataset = root
        self.dataset_type = "unknown"
        self.hold_every = hold_every
        self.white_background = False  # change background to white if transparent.
        self.index_split = []  # use for split dataset in blender
        self.offset = offset
        # Detect dataset type
        if not self.readLLFF(root, ref_img):
            raise ValueError(f"{root}: no LLFF scene (poses_bounds.npy and images/)")
        # Dataset processing
        self.cleanImgs()
        self.selectRef(ref_img)
        self.scaleAll(scale)
        self.selectDepth(dmin, dmax, offset)

    def cleanImgs(self):
        """
        Remvoe non exist image from self.imgs
        """
        todel = []
        for image in self.imgs:
            img_path = self.dataset + "/" + self.imgs[image]["path"]
            if "center" not in self.imgs[image] or not os.path.exists(img_path):
                todel.append(image)
        for it in todel:
            del self.imgs[it]

    def selectRef(self, ref_img):
        """
        Select Reference image
        """
        if ref_img == "" and self.ref_cam is not None and self.ref_img is not None:
            return
        for img_id, img in self.imgs.items():
            if ref_img in img["path"]:
                self.ref_img = img
                self.ref_cam = self.cams[img["camera_id"]]
                return
        raise Exception("reference view not found")

    def selectDepth(self, dmin, dmax, offset):
        """
        Select dmin/dmax from planes.txt / bound.txt / argparse
        """
        if self.dmin < 0 or self.dmax < 0:
            if os.path.exists(self.dataset + "/bounds.txt"):
                with open(self.dataset + "/bounds.txt", "r") as fi:
                    data = [np.reshape(np.matrix([float(y) for y in x.split(" ")]), [3, 1]) for x in fi.readlines()[3:]]
                ls = []
                for d in data:
                    v = self.ref_img["r"] * d + self.ref_img["t"]
                    ls.append(v[2])
                self.dmin = np.min(ls)
                self.dmax = np.max(ls)
                self.invz = 0

            elif os.path.exists(self.dataset + "/planes.txt"):
                with open(self.dataset + "/planes.txt", "r") as fi:
                    data = [float(x) for x in fi.readline().split(" ")]
                    if len(data) == 3:
                        self.dmin, self.dmax, self.invz = data
                    elif len(data) == 2:
                        self.dmin, self.dmax = data
                    elif len(data) == 4:
                        self.dmin, self.dmax, self.invz, self.offset = data
                        self.offset = int(self.offset)
                    else:
                        raise Exception("Malform planes.txt")
            else:
                pass
        if dmin > 0:
            self.dmin = dmin
        if dmax > 0:
            self.dmax = dmax
        if offset != 200:
            self.offset = offset

    def readLLFF(self, dataset, ref_img=""):
        """
        Read LLFF
        Parameters:
          dataset (str): path to datasets
          ref_img (str): ref_image file name
        Returns:
          bool: return True if successful load LLFF data
        """
        if not os.path.exists(os.path.join(dataset, "poses_bounds.npy")):
            return False
        image_dir = os.path.join(dataset, "images")
        if not os.path.exists(image_dir) and not os.path.isdir(image_dir):
            return False

        self.use_integral_scaling = False
        scaled_img_dir = ''
        scale = self.scale
        if scale != 1 and abs((1.0 / scale) - round(1.0 / scale)) < 1e-9:
            # Integral scaling
            scaled_img_dir = "images_" + str(round(1.0 / scale))
            if os.path.isdir(os.path.join(self.dataset, scaled_img_dir)):
                self.use_integral_scaling = True
                image_dir = os.path.join(self.dataset, scaled_img_dir)
            else:
                scaled_img_dir = "images"

        # load R,T
        reference_depth, reference_view_id, render_poses, poses, intrinsic = load_llff_data(
            dataset, split_train_val=self.hold_every
        )

        # NSVF-compatible sort key
        def nsvf_sort_key(x):
            if len(x) > 2 and x[1] == '_':
                return x[2:]
            else:
                return x

        def keep_images(x):
            exts = ['.png', '.jpg', '.jpeg', '.exr']
            return [y for y in x if not y.startswith('.') and any((y.lower().endswith(ext) for ext in exts))]

        # get all image of this dataset
        images_path = [
            os.path.join(scaled_img_dir, f) for f in sorted(keep_images(os.listdir(image_dir)), key=nsvf_sort_key)
        ]

        # LLFF dataset has only single camera in dataset
        if len(intrinsic) == 3:
            H, W, f = intrinsic
            cx = W / 2.0
            cy = H / 2.0
            fx = f
            fy = f
        else:
            H, W, fx, fy, cx, cy = intrinsic

        self.cams = {0: buildCamera(W, H, fx, fy, cx, cy)}

        # create render_poses for video render
        self.render_poses = buildNerfPoses(render_poses)

        # create imgs pytorch dataset
        # we store train and validation together
        # but it will sperate later by pytorch dataloader
        self.imgs = buildNerfPoses(poses, images_path)

        # if not set ref_cam, use LLFF ref_cam
        if ref_img == "":
            # restore image id back from reference_view_id
            # by adding missing validation index
            image_id = reference_view_id + 1  # index 0 alway in validation set
            image_id = image_id + (image_id // self.hold_every)  # every 8 will be validation set
            self.ref_cam = self.cams[0]

            self.ref_img = self.imgs[image_id]  # here is reference view from train set

        # if not set dmin/dmax, use LLFF dmin/dmax
        if (self.dmin < 0 or self.dmax < 0) and (not os.path.exists(dataset + "/planes.txt")):
            self.dmin = reference_depth[0]
            self.dmax = reference_depth[1]
        self.dataset_type = "llff"
        return True

    def scaleAll(self, scale):
        self.ocams = copy.deepcopy(self.cams)  # original camera
        for cam_id in self.cams.keys():
            cam = self.cams[cam_id]
            ocam = self.ocams[cam_id]

            nw = round(ocam["width"] * scale)
            nh = round(ocam["height"] * scale)
            sw = nw / ocam["width"]
            sh = nh / ocam["height"]
            cam["fx"] = ocam["fx"] * sw
            cam["fy"] = ocam["fy"] * sh
            cam["px"] = ocam["px"] * sw
            cam["py"] = ocam["py"] * sh
            cam["width"] = nw
            cam["height"] = nh


def nerf_pose_to_ours(cam):
    R = cam[:3, :3]
    center = cam[:3, 3].reshape([3, 1])
    center[1:] *= -1
    R[1:, 0] *= -1
    R[0, 1:] *= -1

    r = np.transpose(R)
    t = -r @ center
    return R, center, r, t


def buildCamera(W, H, fx, fy, cx, cy):
    return {
        "width": int(W),
        "height": int(H),
        "fx": float(fx),
        "fy": float(fy),
        "px": float(cx),
        "py": float(cy),
    }


def buildNerfPoses(poses, images_path=None):
    output = {}
    for poses_id in range(poses.shape[0]):
        R, center, r, t = nerf_pose_to_ours(poses[poses_id].astype(np.float32))
        output[poses_id] = {"camera_id": 0, "r": r, "t": t, "R": R, "center": center}
        if images_path is not None:
            output[poses_id]["path"] = images_path[poses_id]

    return output


class LLFFInputs:
    def __init__(self, path, scale):
        self.path, self.scale, self.views = str(path), float(scale), None

    def _load(self, split, device, permutation=False):
        data = LLFFDataset(
            self.path, split, device=device, factor=1, scale=self.scale, white_bkgd=False, permutation=permutation
        )
        if not hasattr(data, 'composited_gt'):
            data.composited_gt = data.gt
        return data

    def load_views(self, args=None):
        if self.views is None:
            self.views = self._load('train', 'cpu')
        return self.views

    def test_views(self):
        return self._load('test', 'cpu')

    def dataset(self, args):
        self.load_views(args)
        return self._load('train', 'cuda', permutation=args.perm)

    def confidence(self, grid, rays):

        tick = time.perf_counter()
        value = opacity(grid, rays)
        log_event('predicted_alpha_refresh', dict(seconds=time.perf_counter() - tick, rays=len(value), detached=True))
        return value


# --- training inputs of the pipelines ---


def prepare_rgb(source, destination, scale):
    import torch

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    meta = json.loads((Path(source) / 'transforms_train.json').read_text())
    frames = []
    for i, frame in enumerate(meta['frames']):
        image = torch.from_numpy(read_image(image_path(source, frame)))
        target = build_image_targets(
            image,
            rgb_color_space='srgb',
            background_rgb=torch.ones(3),
            source_rgb_alpha_mode='straight',
            size=tuple(round(v * scale) for v in image.shape[:2]),
        )
        name = f'{i:04d}'
        np.save(destination / (name + '.npy'), target.composited_gt.numpy(), allow_pickle=False)
        frames.append(dict(file_path=name, transform_matrix=frame['transform_matrix']))
    (destination / 'cameras.json').write_text(json.dumps(dict(camera_angle_x=meta['camera_angle_x'], frames=frames)))


RGB_CACHE_VERSION = 2  # version of the cache layout (bump when the cached images change)
ALBEDO_CACHE_VERSION = 1


def _cache_name(source):
    source = Path(source)
    return f'{source.parent.name}_{source.name}'


def _train_poses(source):
    return [f['transform_matrix'] for f in json.loads((Path(source) / 'transforms_train.json').read_text())['frames']]


def _fresh(folder, record, source):
    """Whether a cache folder still belongs to the dataset: its recorded training poses equal those of
    transforms_train.json (a direct structural check; the cache name only holds the folder name, so a re-captured
    dataset in the same folder, would otherwise reuse the old images). A stale cache is removed."""
    import shutil

    if not (folder / record).is_file():
        return False
    recorded = json.loads((folder / record).read_text()).get('poses')
    if recorded is None and record == 'cameras.json':
        recorded = [f['transform_matrix'] for f in json.loads((folder / record).read_text())['frames']]
    current = _train_poses(source)
    if recorded is not None and len(recorded) == len(current) and np.allclose(recorded, current, atol=1e-9):
        return True
    print(f'{folder.name}: cache built for other training views than {source}; rebuilding', flush=True)
    shutil.rmtree(folder, ignore_errors=True)
    return False


def cached_rgb(source, scale):
    """Decoded white-background training RGB at `scale`, prepared once per dataset (prepare_rgb layout, read-only).
    Built in a private temporary folder and renamed into place, so concurrent jobs never see a partial cache; rebuilt
    when the dataset's training poses changed (_fresh)."""
    import os
    import shutil

    folder = DATA_CACHE / f'{_cache_name(source)}_rgb_s{float(scale):g}_v{RGB_CACHE_VERSION}'
    if _fresh(folder, 'cameras.json', source):
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    temporary = folder.with_name(f'{folder.name}.tmp{os.getpid()}')
    shutil.rmtree(temporary, ignore_errors=True)
    prepare_rgb(source, temporary, float(scale))  # cameras.json is written last
    try:
        os.rename(temporary, folder)
    except OSError:  # another job completed the same cache first
        shutil.rmtree(temporary, ignore_errors=True)
    return folder


ALPHA_CACHE_VERSION = 2  # 2: frames.json records the training poses (_fresh)


def alpha_available(source):
    """Whether every training view has an alpha: NeRF-synthetic RGBA images (PIL mode RGBA/LA), Synthetic4Relight
    *_mask.png coverage files. Returns (available, reason)."""
    from PIL import Image

    meta = json.loads((Path(source) / 'transforms_train.json').read_text())
    for frame in meta['frames']:
        path = image_path(source, frame)
        if path.name.endswith('_rgb.exr'):
            if not mask_path(path).is_file():
                return False, f'missing coverage mask for {path.name}'
            continue
        with Image.open(path) as image:
            if image.mode not in ('RGBA', 'LA'):
                return False, f'{path.name} has no alpha channel (mode {image.mode})'
    return True, 'synthetic4relight_mask' if image_path(source, meta['frames'][0]).name.endswith(
        '_rgb.exr'
    ) else 'rgba_alpha'


def prepare_alpha(source, destination):
    """ALPHA_MASK: training-view alpha at scale 1, one
    <frame>_alpha.npy (H x W float32) per frame of transforms_train.json, in the prepare_rgb frame order. NeRF-synthetic:
    the RGBA alpha channel; Synthetic4Relight: the *_mask.png coverage."""
    from PIL import Image

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    meta = json.loads((Path(source) / 'transforms_train.json').read_text())
    for i, frame in enumerate(meta['frames']):
        path = image_path(source, frame)
        if path.name.endswith('_rgb.exr'):
            with Image.open(mask_path(path)) as image:
                alpha = np.asarray(image.convert('L'), dtype=np.float32) / 255.0
        else:
            image = read_image(path)
            if image.ndim != 3 or image.shape[-1] != 4:
                raise ValueError(f'Expected an RGBA training image: {path}')
            alpha = image[..., 3]
        np.save(destination / f'{i:04d}_alpha.npy', alpha.astype(np.float32), allow_pickle=False)
    (destination / 'frames.json').write_text(
        json.dumps(dict(frames=len(meta['frames']), poses=[f['transform_matrix'] for f in meta['frames']]))
    )


def cached_alpha(source, scale):
    """Training alpha cache (ALPHA_MASK; scale 1). Same private-temporary + rename pattern as cached_rgb."""
    import os
    import shutil

    if float(scale) != 1:
        raise ValueError('The training alpha cache supports SCALE=1 only')
    folder = DATA_CACHE / f'{_cache_name(source)}_alpha_s1_v{ALPHA_CACHE_VERSION}'
    if _fresh(folder, 'frames.json', source):
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    temporary = folder.with_name(f'{folder.name}.tmp{os.getpid()}')
    shutil.rmtree(temporary, ignore_errors=True)
    prepare_alpha(source, temporary)  # frames.json is written last
    try:
        os.rename(temporary, folder)
    except OSError:
        shutil.rmtree(temporary, ignore_errors=True)
    return folder


_TEST = {}


def test_dataset(source, scale):
    """NeRF-synthetic test split (white background, sRGB), decoded once per process."""
    key = (str(Path(source).resolve()), float(scale))
    if key not in _TEST:
        _TEST[key] = NeRFDataset(
            str(source), split='test', scale=float(scale), white_bkgd=True, rgb_color_space='srgb', permutation=False
        )
    return _TEST[key]


def albedo_reference(path, shape):
    """Evaluation-only GT albedo (white-composited, linear) and foreground mask at `shape` (official loader order:
    RGBA Lanczos resize, linear white composite; Synthetic4Relight *_albedo.png through its own reader)."""
    from PIL import Image

    if Path(path).name.endswith('_albedo.png'):
        return read_albedo(path, shape)
    h, w = shape
    with Image.open(path) as image:
        if image.mode != 'RGBA':
            raise ValueError('Expected GT albedo RGBA')
        rgba = np.asarray(image.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    with Image.open(Path(path).with_name('rgba.png')) as image:
        if image.mode != 'RGBA':
            raise ValueError('Expected GT RGB RGBA mask')
        alpha = np.asarray(image.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)[..., 3] / 255.0
    gt = rgba[..., :3] * rgba[..., 3:4] + 1.0 - rgba[..., 3:4]
    return gt, alpha > 0


def gt_albedo(path, shape):
    """albedo_reference(path, shape) (evaluation-only GT albedo and mask), cached on disk per dataset view/size."""
    path = Path(path)
    if path.name.endswith('_albedo.png'):
        return albedo_reference(path, shape)
    folder = DATA_CACHE / f'{_cache_name(path.parent.parent)}_albedo_{shape[0]}x{shape[1]}_v{ALBEDO_CACHE_VERSION}'
    file = folder / f'{path.parent.name}.npz'
    if file.is_file():
        with np.load(file) as z:
            return z['gt'], z['mask']
    gt, mask = albedo_reference(path, shape)
    import os

    folder.mkdir(parents=True, exist_ok=True)
    temporary = file.with_name(f'{file.stem}.tmp{os.getpid()}.npz')
    np.savez(temporary, gt=gt, mask=mask)
    os.replace(temporary, file)
    return gt, mask


def camera(data, view=0, pose=None):
    import torch

    from igrid.model import Camera

    height, width = data.get_image_size(view)
    return Camera(
        torch.as_tensor(data.c2w[view] if pose is None else pose, device='cuda', dtype=torch.float32),
        float(data.intrins.get('fx', view)),
        float(data.intrins.get('fy', view)),
        float(data.intrins.get('cx', view)) if pose is None else width * 0.5,
        float(data.intrins.get('cy', view)) if pose is None else height * 0.5,
        width,
        height,
        ndc_coeffs=data.ndc_coeffs,
    )


# Event sink of the running training job (igrid.config.log or an entry's own logger), set by set_event_log.
_EVENT_LOG = None


def set_event_log(log):
    """Route the input events (alpha refreshes, light search) to the job's training log."""
    global _EVENT_LOG
    _EVENT_LOG = log


def log_event(event, detail):
    """Write one event to the job's training log (see set_event_log)."""
    _EVENT_LOG(event, detail)


class RGBDataset(DatasetBase):
    def __init__(self, folder, split, device='cpu', permutation=True, scene_scale=None, alpha_folder=None):
        super().__init__()
        folder = Path(folder)
        meta = json.loads((folder / 'cameras.json').read_text())
        images = []
        poses = []
        for f in meta['frames']:
            rgb = np.load(folder / (f['file_path'] + '.npy'), allow_pickle=False)
            if rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
                raise ValueError('Expected finite float32 RGB, with no alpha channel')
            images.append(torch.from_numpy(rgb))
            poses.append(f['transform_matrix'])
        self.gt = self.foreground_gt = self.composited_gt = torch.stack(images)
        self.n_images, self.h_full, self.w_full, _ = self.gt.shape
        self.scene_scale = 2 / 3 if scene_scale is None else scene_scale
        self.c2w = torch.tensor(poses, dtype=torch.float32) @ torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
        self.c2w[:, :3, 3] *= self.scene_scale
        focal = 0.5 * self.w_full / np.tan(0.5 * meta['camera_angle_x'])
        self.intrins_full = Intrin(focal, focal, 0.5 * self.w_full, 0.5 * self.h_full)
        self.image_alpha = None
        self.has_image_alpha = False
        self.background_rgb = torch.ones(3)
        self.rgb_color_space = 'srgb'
        self.split = split
        self.device = device
        self.permutation = permutation
        self.epoch_size = None
        self.should_use_background = False
        if split == 'train':
            self.gen_rays()
        else:
            self.h, self.w, self.intrins = self.h_full, self.w_full, self.intrins_full
        # alpha mask (ALPHA_MASK, AGENTS.md): the training-ray alpha is kept OUT of the rays (the data still
        # declares no alpha, so the alpha guards of the teacher/cluster/boundary code stay active) and is shuffled with
        # the same permutation as the rays; only the random-background target of igrid/train/trainer.py reads it.
        self.rays_alpha = None
        self.train_alpha_init = None
        if alpha_folder is not None and split == 'train':
            alpha = [
                np.load(Path(alpha_folder) / f'{i:04d}_alpha.npy', allow_pickle=False) for i in range(self.n_images)
            ]
            alpha = torch.from_numpy(np.stack(alpha))
            if tuple(alpha.shape) != (self.n_images, self.h_full, self.w_full):
                raise ValueError('GT alpha shape mismatch')
            self.train_alpha_init = self.rays_alpha = alpha.reshape(-1, 1).float()

    def shuffle_rays(self):
        if self.split == 'train' and self.train_alpha_init is not None:
            n = self.rays_init.origins.size(0)
            index = torch.randperm(n, device='cpu') if self.permutation else torch.randint(n, (n,), device='cpu')
            del self.rays
            self.rays = self.rays_init[index].to(device=self.device)
            self.rays_alpha = self.train_alpha_init[index].to(device=self.device)
            return
        super().shuffle_rays()


@torch.no_grad()
def opacity(grid, rays, batch_size=262144):
    """Refresh detached density-only confidence in the current ray order."""
    from igrid.model.cuda_ops import render_visibility

    result = torch.empty((len(rays.origins), 1), device=grid.device)
    scaling = (grid._scaling * grid._grid_size()).to(grid.device)
    for lo in range(0, len(result), batch_size):
        hi = lo + batch_size
        origins = grid.world2grid(rays.origins[lo:hi].to(grid.device))
        dirs = torch.nn.functional.normalize(rays.dirs[lo:hi].to(grid.device), dim=1) * scaling
        result[lo:hi] = render_visibility(
            float(grid.opt.step_size),
            float(grid.opt.stop_thresh),
            float(grid.opt.near_clip),
            origins.contiguous(),
            dirs.contiguous(),
            grid.links,
            grid.density_data,
        )[0]
    return result.clamp_(0, 1)


class Inputs:
    """One explicit training data source, independent of evaluation datasets."""

    def __init__(self, folder, alpha_folder=None):
        self.folder = Path(folder)
        self.views = None
        self.alpha_folder = alpha_folder
        self.train = None

    def load_views(self, args):
        if args.rgb_color_space != 'srgb' or not args.white_bkgd or args.n_train is not None:
            raise ValueError('RGB-only recipe requires all white-background sRGB training views')
        self.views = RGBDataset(self.folder, 'test_train', scene_scale=args.scene_scale)
        return self.views

    def dataset(self, args):
        self.load_views(args)
        self.train = RGBDataset(
            self.folder,
            'train',
            device='cuda',
            permutation=args.perm,
            scene_scale=args.scene_scale,
            alpha_folder=self.alpha_folder,
        )
        return self.train

    def confidence(self, grid, rays):
        tick = time.perf_counter()
        value = opacity(grid, rays)
        log_event('predicted_alpha_refresh', dict(seconds=time.perf_counter() - tick, rays=len(value), detached=True))
        return value
