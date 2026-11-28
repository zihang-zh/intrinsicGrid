"""Image helpers of the editor: resampling, placing an image on a selection (view projection or main plane), filling
voxels the image does not reach, and the luminance rules of recolouring."""

import math

import numpy as np

EPS = 1e-3  # smallest colour channel before the log


def resize(image, width, height):
    """Box-filtered (area) resize when shrinking, bicubic when enlarging; float image in [0, 1]."""
    from PIL import Image

    width, height = max(int(round(width)), 1), max(int(round(height)), 1)
    shrink = width < image.shape[1] or height < image.shape[0]
    channels = [
        Image.fromarray(np.float32(image[..., c])).resize((width, height), Image.BOX if shrink else Image.BICUBIC)
        for c in range(image.shape[2])
    ]
    return np.clip(np.stack([np.asarray(c, dtype=np.float64) for c in channels], -1), 0.0, 1.0)


def bilinear(image, x, y, mode='wrap'):
    """Bilinear sample at pixel coordinates (pixel centres at integers); borders wrap or mirror ("reflect")."""
    h, w = image.shape[:2]
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    if mode == 'reflect':
        mirror = lambda i, n: np.where(i % (2 * n) < n, i % (2 * n), 2 * n - 1 - i % (2 * n))
        at = lambda yy, xx: image[mirror(yy, h), mirror(xx, w)]
    else:
        at = lambda yy, xx: image[yy % h, xx % w]
    return (
        at(y0, x0) * (1 - fx) * (1 - fy)
        + at(y0, x0 + 1) * fx * (1 - fy)
        + at(y0 + 1, x0) * (1 - fx) * fy
        + at(y0 + 1, x0 + 1) * fx * fy
    )


def luminance(c):
    """Rec.709 luminance Y of working-sRGB colours (..., 3), decoded with the standard sRGB curve."""
    c = np.clip(np.asarray(c, float), 0, None)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722])


def scale_to_luminance(c, target):
    """k*c with luminance(k*c) = target (bisection; luminance(k*c) increases with k)."""
    lo, hi = 0.0, 64.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if luminance(mid * c) < target else (lo, mid)
    return c * (lo + hi) / 2


def brightness_match(colours, weight, mean_r, mode='region'):
    """R' = c * k: "region" k = L(mean R)/L(mean c) (L = channel mean, observation-weighted means), "image" k = 1."""
    if mode not in ('region', 'image'):
        raise ValueError(f'unknown brightness mode {mode!r}')
    c = np.clip(colours, EPS, None)
    w = weight[:, None]
    ok = ~np.isnan(c).any(1)
    mean_c = (w[ok] * c[ok]).sum(0) / w[ok].sum()
    factor = float(np.mean(mean_r) / np.mean(mean_c)) if mode == 'region' else 1.0
    return c * factor, dict(mean_colour=mean_c.tolist(), factor=factor, brightness=mode)


def place(image, width, height, scale=1.0, offset=(0.0, 0.0), rotate=0.0, flip=False, focus=None, fit='cover'):
    """Pixel coordinates (in the image) of points given relative to a box of width x height units, image covering the box.

    Returns (filtered image, mapping) with mapping(u, v) -> (x, y) for u, v measured from the box centre; the image is
    box-filtered to one pixel per unit when it has more pixels than the box."""
    if flip:
        image = image[:, ::-1]
    h, w = image.shape[:2]
    # box units per image pixel: cover (the image fills the box) or contain (the whole image inside the box)
    unit = (max if fit == 'cover' else min)(width / w, height / h) / scale
    if unit < 1:
        image = resize(image, w * unit, h * unit)
        unit *= w / image.shape[1]
    h, w = image.shape[:2]
    angle = math.radians(rotate)
    ca, sa = math.cos(angle), math.sin(angle)

    fx, fy = (0.5, 0.5) if focus is None else (float(focus[0]), float(focus[1]))
    if flip:
        fx = 1 - fx

    def mapping(u, v):  # the box centre (+ offset) shows the image point `focus` (fractions of width / height)
        u, v = u - offset[0] * width, v - offset[1] * height
        u, v = ca * u + sa * v, -sa * u + ca * v
        return u / unit + fx * (w - 1), v / unit + fy * (h - 1)

    return image, mapping


def plane_coordinates(coords):
    """Coordinates on the plane of the two main axes of the voxel set (principal axes, signs fixed)."""
    x = coords.astype(np.float64)
    x -= x.mean(0)
    _, _, vt = np.linalg.svd(x[np.random.default_rng(0).permutation(len(x))[:200000]], full_matrices=False)
    axes = vt[:2] * np.sign(vt[:2][np.arange(2), np.abs(vt[:2]).argmax(1)])[:, None]
    return x @ axes[0], x @ axes[1], axes


def texture_pca(coords, image, cfg):
    a, b, axes = plane_coordinates(coords)
    ra, rb = np.percentile(a, [0.5, 99.5]), np.percentile(b, [0.5, 99.5])  # robust box on the plane
    a, b = a - ra.mean(), b - rb.mean()
    filtered, mapping = place(
        image,
        ra[1] - ra[0],
        rb[1] - rb[0],
        cfg.get('scale', 1.0),
        cfg.get('offset', (0.0, 0.0)),
        cfg.get('rotate', 0.0),
        cfg.get('flip', False),
        cfg.get('focus'),
        cfg.get('fit', 'cover'),
    )
    x, y = mapping(a, -b)
    return bilinear(filtered, x, y), dict(
        axes=axes.tolist(),
        box_voxels=[float(ra[1] - ra[0]), float(rb[1] - rb[0])],
        filtered_image=list(filtered.shape[:2]),
    )


def fill(coords, colours, known, weight, device=None):
    """Unknown voxels take the mean of their known 6-neighbours, repeated; unreachable ones the weighted known mean."""
    import torch

    from igrid.train.materials import coordinate_edges

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    u, v = coordinate_edges(coords)
    a = torch.as_tensor(np.r_[u, v], device=device).long()
    b = torch.as_tensor(np.r_[v, u], device=device).long()
    c = torch.as_tensor(colours, device=device).double().clone()
    k = torch.as_tensor(known, device=device).clone()
    rounds = 0
    while True:
        todo = ~k[b]  # only edges into unknown voxels are ever used again
        a, b = a[todo], b[todo]
        edge = k[a]
        if not bool(edge.any()):
            break
        count = torch.zeros(len(k), device=device, dtype=c.dtype).index_add_(
            0, b[edge], torch.ones_like(b[edge], dtype=c.dtype)
        )
        total = torch.zeros_like(c).index_add_(0, b[edge], c[a[edge]])
        new = count > 0
        c[new] = total[new] / count[new, None]
        k |= new
        rounds += 1
    colours, known = c.cpu().numpy(), k.cpu().numpy()
    unreached = ~known
    if unreached.any():
        w = weight[known, None]
        colours[unreached] = (w * colours[known]).sum(0) / w.sum()
    return colours, dict(fill_rounds=rounds, unreached_voxels=int(unreached.sum()))
