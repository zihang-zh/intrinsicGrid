"""Materials of a decomposition: the KDE material labels and regions, the reflectance alignment before the residual
refinement, and the boundary brightness calibration."""

import gc
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from igrid.config import PROGRESS, RUN_IMAGES, log
from igrid.data import camera

BINS = 128  # histogram resolution per feature axis
INTENSITY_QUANTILE = 0.01
BOX_QUANTILES = (0.005, 0.995)
MAD_SCALE = 1.4826


def features(log_r, eps):
    r = log_r.exp()
    intensity = r.mean(1, keepdim=True)
    denominator = (intensity + eps).log()
    return torch.cat((denominator, (r[:, :2] + eps).log() - denominator), 1)


def weighted_quantile(v, w, q):
    order = torch.argsort(v)
    cumulative = torch.cumsum(w[order], 0)
    index = torch.searchsorted(cumulative, q * cumulative[-1]).clamp_max(len(v) - 1)
    return v[order][index]


def scott(x, w, c, spread='scott'):
    """Scott rule from the robust global spread: c * sigma * n_eff^(-1/(d+4)).

    spread 'scott': sigma = min(std, IQR/1.349) per axis; 'mad':
    sigma = 1.4826 * weighted median absolute deviation (50% breakdown; the IQR jumps when one material's share crosses
    25%, e.g. the drum shells once every surface voxel is a donor)."""
    w = w.to(x.dtype)
    total = w.sum()
    mean = (w[:, None] * x).sum(0) / total
    std = ((w[:, None] * (x - mean) ** 2).sum(0) / total).sqrt()
    iqr = (
        torch.stack(
            [weighted_quantile(x[:, d], w, 0.75) - weighted_quantile(x[:, d], w, 0.25) for d in range(x.shape[1])]
        )
        / 1.349
    )
    sigma = torch.where(iqr > 0, torch.minimum(std, iqr), std)
    if spread == 'mad':
        median = torch.stack([weighted_quantile(x[:, d], w, 0.5) for d in range(x.shape[1])])
        sigma = MAD_SCALE * torch.stack(
            [weighted_quantile((x[:, d] - median[d]).abs(), w, 0.5) for d in range(x.shape[1])]
        )
    elif spread != 'scott':
        raise ValueError('spread must be scott or mad')
    n_eff = total**2 / (w * w).sum()
    return c * sigma * n_eff ** (-1 / (x.shape[1] + 4))


_CONSTANTS = {}


def _corners(device, bins):
    """(8, 3) trilinear corner offsets and the flat-index strides, created once per device (no per-step copies)."""
    key = (str(device), bins)
    if key not in _CONSTANTS:
        offsets = torch.tensor([[(corner >> k) & 1 for k in range(3)] for corner in range(8)], device=device)
        _CONSTANTS[key] = (offsets, offsets.bool(), torch.tensor([bins * bins, bins, 1], device=device))
    return _CONSTANTS[key]


def splat(x, w, lo, hi, bins=BINS):
    """Trilinear histogram normalised to unit mass."""
    u = ((x - lo) / (hi - lo) * (bins - 1)).clamp(0, bins - 1 - 1e-6)
    base = u.floor().long()
    frac = u - base
    volume = torch.zeros(bins**3, device=x.device, dtype=x.dtype)
    offsets, chosen, strides = _corners(x.device, bins)
    for corner in range(8):
        weight = torch.where(chosen[corner], frac, 1 - frac).prod(1) * w
        index = ((base + offsets[corner]).clamp_max(bins - 1) * strides).sum(1)
        volume.index_add_(0, index, weight)
    return (volume / volume.sum().clamp_min(1e-30)).reshape(bins, bins, bins)


def blur_kernels(sigma, bins, device, dtype):
    """Per-axis normalised Gaussian kernels (one host read of sigma)."""
    kernels = []
    for s in sigma.tolist():
        radius = min(int(math.ceil(3 * s)), bins)
        t = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        kernel = torch.exp(-0.5 * (t / s) ** 2)
        kernels.append(((kernel / kernel.sum()).reshape(1, 1, -1), radius))
    return kernels


def blur(volume, sigma, kernels=None):
    """Separable Gaussian, sigma in bins per axis; zero padding (mass may leave the box).
    kernels: precomputed blur_kernels(sigma,...) to avoid re-reading sigma every call."""
    bins = volume.shape[0]
    out = volume
    if kernels is None:
        kernels = blur_kernels(sigma, bins, volume.device, volume.dtype)
    for axis, (kernel, radius) in enumerate(kernels):
        moved = out.movedim(axis, -1)
        shape = moved.shape
        moved = F.conv1d(moved.reshape(-1, 1, bins), kernel, padding=radius).reshape(shape)
        out = moved.movedim(-1, axis)
    return out


class Density:
    """Fixed-parameter KDE on a histogram grid (bin-splatted weights blurred by a per-axis Gaussian)."""

    def __init__(self, x, w, h, lo, hi, bins=BINS, kernels=None):
        self.lo, self.hi, self.bins = lo, hi, bins
        delta = (hi - lo) / (bins - 1)
        self.sigma = (h / delta).clamp_min(1.0)
        mass = blur(splat(x, w, lo, hi, bins), self.sigma, kernels)
        self.kde = mass / delta.prod()

    def modes(self):
        """Hill-climb every bin to its 26-neighbour maximum; returns root bin per bin."""
        b = self.bins
        _, parent = F.max_pool3d(self.kde[None, None], 3, 1, 1, return_indices=True)
        parent = parent.reshape(-1)
        for _ in range(4 * b):
            nxt = parent[parent]
            if torch.equal(nxt, parent):
                break
            parent = nxt
        return parent

    def bin_index(self, x):
        u = ((x - self.lo) / (self.hi - self.lo) * (self.bins - 1)).round().long().clamp(0, self.bins - 1)
        return (u * torch.tensor([self.bins**2, self.bins, 1], device=x.device)).sum(1)


LEVELS = (1, 2, 3, 4, 6, 8)
TAU = 1e-3
MIN_BINS, MAX_BINS = 128, 384
EDIT_TARGET = (0.55, 0.75, 0.95)  # light blue


def components(labels, u, v, n):
    """Connected regions of equal labels on the undirected edge list."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    same = labels[u] == labels[v]
    graph = coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (u[same], v[same])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def cleanup(labels, u, v, mass, tau=TAU, parent=None, max_iterations=200):
    """Merge regions lighter than tau*total into an adjacent larger region with the longest boundary.

    With ``parent`` (fine label -> next coarser label) a small region may only
    join a neighbour of the same coarser material: fragments inside one colour
    merge, distinct small parts (lamps, grey pins) stay independent. Targets
    must be strictly larger by (mass, region id), so merges never swap.
    """
    labels = labels.copy()
    n = len(labels)
    limit = tau * float(mass.sum())
    for iteration in range(max_iterations):
        region = components(labels, u, v, n)
        count = int(region.max()) + 1
        region_mass = np.bincount(region, mass, count)
        small = region_mass < limit
        if not small.any():
            break
        region_label = np.empty(count, dtype=labels.dtype)
        region_label[region] = labels
        ru, rv = region[u], region[v]
        cut = ru != rv
        a, b = np.concatenate((ru[cut], rv[cut])), np.concatenate((rv[cut], ru[cut]))
        larger = (region_mass[b] > region_mass[a]) | ((region_mass[b] == region_mass[a]) & (b > a))
        keep = small[a] & larger
        if parent is not None:
            keep &= parent[region_label[a]] == parent[region_label[b]]
        if not keep.any():
            break
        pair, shared = np.unique(a[keep].astype(np.int64) * count + b[keep], return_counts=True)
        pa, pb = pair // count, pair % count
        order = np.lexsort((-region_mass[pb], -shared, pa))
        pa, pb = pa[order], pb[order]
        first = np.r_[True, pa[1:] != pa[:-1]]
        new = region_label.copy()
        new[pa[first]] = region_label[pb[first]]
        labels = new[region]
    region = components(labels, u, v, n)
    region_mass = np.bincount(region, mass)
    graph = components(np.zeros(n, dtype=np.int8), u, v, n)
    isolated = np.bincount(graph, minlength=int(graph.max()) + 1)[graph] == np.bincount(region)[region]
    small = region_mass < limit
    small_isolated = np.zeros(len(region_mass), bool)
    small_isolated[region[isolated]] = True
    small_isolated &= small
    return (
        labels,
        region,
        dict(
            iterations=iteration + 1,
            parent_constrained=parent is not None,
            remaining_small_regions=int(small.sum()),
            remaining_small_mass=float(region_mass[small].sum() / mass.sum()),
            isolated_fragments=int(small_isolated.sum()),
            isolated_fragment_mass=float(region_mass[small_isolated].sum() / mass.sum()),
            independent_small_parts=int((small & ~small_isolated).sum()),
            independent_small_part_mass=float(region_mass[small & ~small_isolated].sum() / mass.sum()),
        ),
    )


def full_box(x, h, max_bins=None, min_bins=None):
    """Feature box covering every voxel (rare colours included), bin width <= h/2 up to max_bins."""
    max_bins, min_bins = max_bins or MAX_BINS, min_bins or MIN_BINS
    lo, hi = x.min(0).values - 3 * h, x.max(0).values + 3 * h
    bins = int(min(max(math.ceil(float(((hi - lo) / (h / 2)).max())) + 1, min_bins), max_bins))
    return lo, hi, bins


def assign(density, root, x, h):
    """Voxel -> root bin; voxels on zero-density bins go to the nearest positive mode (h-scaled distance)."""
    import torch

    kde = density.kde.reshape(-1)
    own = density.bin_index(x)
    label = root[own]
    # Hill-climbing across a zero plateau drifts arbitrarily; use the voxel's own bin density.
    bad = (kde[own] <= 0) | (kde[label] <= 0)
    if bad.any():
        modes = torch.unique(label[~bad])
        b = density.bins
        index = torch.stack((modes // (b * b), (modes // b) % b, modes % b), 1).to(x.dtype)
        centres = density.lo + index * (density.hi - density.lo) / (b - 1)
        nearest = torch.cdist((x[bad] / h), centres / h).argmin(1)
        label[bad] = modes[nearest]
    return label, int(bad.sum())


VALLEY_SAMPLES = 64  # points on the segment between two mode peaks


def valley_merge(density, root, x, mass, level1, parent, tau):
    """Coarse level from valley depths (MATERIAL_VALLEY_TAU = tau > 0): inside each group of the KDE coarse
    level (parent: level-1 material -> coarse material), the level-1 materials merge in persistence order.

    Peak of a level-1 material: the level-1 KDE mode (hill-climbing root) that most of its mass climbs to. For every
    pair in a group, v = minimum density on the straight segment between the two peaks. Pairs are processed by
    decreasing v; a cluster's peak is its highest member peak and two clusters merge when v >= tau * the smaller
    cluster peak (ToMATo-like: small modes join one neighbour first and cannot bridge two large modes). A deep valley
    keeps two materials apart that the coarse bandwidth would merge; tau = 0 would reproduce parent.
    Returns the new level-1 -> coarse map (ids 0..k-1) and a record."""
    import torch

    tick = time.perf_counter()
    count = len(parent)
    kde = density.kde.reshape(-1)
    nbins = int(kde.numel())
    b = density.bins
    own_root = root[density.bin_index(x)].cpu().numpy()
    mass_np = mass.double().cpu().numpy()
    key, inverse = np.unique(level1.astype(np.int64) * nbins + own_root, return_inverse=True)
    weight = np.bincount(inverse, mass_np)
    member = key // nbins
    best = np.lexsort((-weight, member))
    first = np.r_[True, member[best][1:] != member[best][:-1]]
    peak_bin = np.zeros(count, np.int64)
    peak_bin[member[best][first]] = key[best][first] % nbins
    present = np.bincount(level1, minlength=count) > 0
    index = torch.as_tensor(peak_bin, device=x.device)
    peak = kde[index].double().cpu().numpy()
    ijk = torch.stack((index // (b * b), (index // b) % b, index % b), -1).to(x.dtype)
    peaks = density.lo + ijk * (density.hi - density.lo) / (b - 1)
    t = torch.linspace(0, 1, VALLEY_SAMPLES, device=x.device, dtype=x.dtype)[:, None, None]
    pairs, valleys = [], []
    for g in np.unique(parent[present]):
        members = np.flatnonzero((parent == g) & present)
        if len(members) < 2:
            continue
        i, k = np.triu_indices(len(members), 1)
        a, c = members[i], members[k]
        for s in range(0, len(a), 4096):
            points = peaks[a[s : s + 4096]][None] * (1 - t) + peaks[c[s : s + 4096]][None] * t
            sampled = kde[density.bin_index(points.reshape(-1, 3))].reshape(VALLEY_SAMPLES, -1)
            valleys.append(sampled.min(0).values.double().cpu().numpy())
        pairs.append(np.stack([a, c], 1))
    pairs = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    valleys = np.concatenate(valleys) if valleys else np.zeros(0)
    union = np.arange(count)

    def find(a):
        while union[a] != a:
            union[a] = union[union[a]]
            a = union[a]
        return a

    cluster_peak = peak.copy()
    kept_apart = 0
    for j in np.argsort(-valleys, kind='stable'):
        ra, rc = find(int(pairs[j, 0])), find(int(pairs[j, 1]))
        if ra == rc:
            continue
        if valleys[j] >= tau * min(cluster_peak[ra], cluster_peak[rc]):
            top = max(cluster_peak[ra], cluster_peak[rc])
            union[max(ra, rc)] = min(ra, rc)
            cluster_peak[min(ra, rc)] = top
        else:
            kept_apart += 1
    new_parent = np.unique([find(a) for a in range(count)], return_inverse=True)[1]
    record = dict(
        tau=tau,
        samples=VALLEY_SAMPLES,
        pairs=int(len(pairs)),
        refused_merges=kept_apart,
        coarse_materials_kde=int(len(np.unique(parent[present]))),
        coarse_materials=int(len(np.unique(new_parent[present]))),
        seconds=time.perf_counter() - tick,
    )
    return new_parent, record


def multiscale(log_r, mass, donors, u, v, levels=LEVELS, tau=TAU, cleanup_level=None, spread='scott', valley_tau=0.0):
    """Nested material labels per level (torch tensors in, numpy out). valley_tau > 0: the coarsest level (the
    alignment level) is decided by valley depths inside its KDE groups (valley_merge); an intermediate level becomes
    the intersection of its KDE labels with the new coarsest level, so the levels stay nested."""
    import torch

    source = log_r[donors]
    intensity = source.exp().mean(1)
    stride = (len(intensity) + (1 << 24) - 1) // (1 << 24)
    eps = float(torch.quantile(intensity[::stride], INTENSITY_QUANTILE).clamp_min(1e-6))
    x = features(log_r, eps)
    xs, ms = x[donors], mass[donors]
    base = scott(xs, ms, 1.0, spread=spread).clamp_min(1e-6)

    def centre(density, bins):
        b = density.bins
        index = torch.stack((bins // (b * b), (bins // b) % b, bins % b), 1).to(x.dtype)
        return density.lo + index * (density.hi - density.lo) / (b - 1)

    parents, grids, previous_points, zero = [], [], None, {}
    for level in levels:
        h = level * base
        lo, hi, bins = full_box(x, h)
        h = torch.maximum(h, (hi - lo) / (bins - 1))
        density = Density(xs, ms, h, lo, hi, bins=bins)
        root = density.modes()
        grids.append(dict(level=level, bins=bins, bandwidth=h.tolist()))
        if previous_points is None:
            first_density, first_root = (density, root) if valley_tau > 0 else (None, None)
            fine, zero[level] = assign(density, root, x, h)
            modes, raw = torch.unique(fine, return_inverse=True)
            previous_points = centre(density, modes)
        else:
            coarse, zero[level] = assign(density, root, previous_points, h)
            coarse_modes, parent = torch.unique(coarse, return_inverse=True)
            parents.append(parent.cpu().numpy())
            previous_points = centre(density, coarse_modes)
        del density, root
    mass_np = mass.double().cpu().numpy()
    # Constraint: a small level-1 region may only join a neighbour sharing the material at
    # cleanup_level (default: the next coarser level).
    constraint = None
    if parents:
        target = levels[1] if cleanup_level is None else cleanup_level
        constraint = np.arange(len(modes))
        for level, parent in zip(levels[1:], parents):
            if level > target:
                break
            constraint = parent[constraint]
    level1, region1, clean = cleanup(raw.cpu().numpy(), u, v, mass_np, tau, parent=constraint)
    valley = None
    if valley_tau > 0 and parents:
        # level-1 material -> KDE material at each coarser level
        chain = [parents[0]]
        for parent in parents[1:]:
            chain.append(parent[chain[-1]])
        vx, vm, vl = x[donors], mass[donors], level1[donors.cpu().numpy()]
        coarse, valley = valley_merge(first_density, first_root, vx, vm, vl, chain[-1], valley_tau)
        # intermediate levels: (KDE label, new coarsest label) pairs, so every level is nested in the next one
        refined = [np.unique(old * (coarse.max() + 1) + coarse, return_inverse=True)[1] for old in chain[:-1]]
        refined.append(coarse)
        parents[0] = refined[0]
        for k in range(1, len(refined)):
            parent = np.zeros(refined[k - 1].max() + 1, np.int64)
            parent[refined[k - 1]] = refined[k]
            parents[k] = parent
        valley['intermediate_materials'] = [int(len(np.unique(r[level1]))) for r in refined[:-1]]
    if valley_tau > 0:
        del first_density, first_root
    material = {levels[0]: level1}
    for level, parent in zip(levels[1:], parents):
        material[level] = parent[material[levels[levels.index(level) - 1]]]
    n = len(level1)
    region = {level: components(material[level], u, v, n) for level in levels}
    return dict(
        material=material,
        region=region,
        parents=parents,
        cleanup=clean,
        eps=eps,
        grids=grids,
        zero_density_assigned={str(k): v for k, v in zero.items()},
        bandwidth=[(level * base).tolist() for level in levels],
        raw_level1_modes=int(len(modes)),
        valley=valley,
    )


def statistics(material, region, mass, tau=TAU):
    """Voxel-count and visible-mass structure statistics of one labelling."""
    n = len(material)
    size = np.bincount(region)
    region_mass = np.bincount(region, mass) / mass.sum()
    material_count = np.sort(np.bincount(material))[::-1]
    material_count = material_count[material_count > 0]
    return dict(
        voxels=n,
        materials=int(len(material_count)),
        regions=int(len(size)),
        voxel_fraction_in_regions_le64=float(np.mean(size[region] <= 64)),
        regions_below_tau_mass=int((region_mass < tau).sum()),
        top10_region_voxel_coverage=float(np.sort(size)[::-1][:10].sum() / n),
        top10_region_mass_coverage=float(np.sort(region_mass)[::-1][:10].sum()),
        materials_for_95pct_voxels=int(np.searchsorted(np.cumsum(material_count) / n, 0.95)) + 1,
        materials_for_99pct_voxels=int(np.searchsorted(np.cumsum(material_count) / n, 0.99)) + 1,
    )


def mass_coverage(material, mass, shares=(0.95, 0.99)):
    """Surface-mass coverage: the number of largest materials (by summed mass) whose mass reaches
    each share of the total (material: ids of the surface voxels; mass: their visible mass q_hat)."""
    total = np.bincount(material, mass)
    total = np.sort(total[total > 0])[::-1]
    cumulative = np.cumsum(total) / total.sum()
    return {f'{round(100 * share)}': int(np.searchsorted(cumulative, share - 1e-12)) + 1 for share in shares}


def red_parts(log_r, material, mass):
    """Diagnostic: do strongly red voxels (lamps) own a red material, or join the dominant one?"""
    r = np.exp(log_r)
    red = (r[:, 0] > 2.5 * r[:, 1]) & (r[:, 0] > 0.25)
    if not red.any():
        return dict(voxels=0)
    count = int(material.max()) + 1
    weight = np.bincount(material, mass, count)
    mean = (
        np.stack([np.bincount(material, mass * r[:, c], count) for c in range(3)], 1)
        / np.maximum(weight, 1e-30)[:, None]
    )
    red_material = mean[:, 0] > 2 * mean[:, 1]
    return dict(
        voxels=int(red.sum()),
        in_red_material=float(np.mean(red_material[material[red]])),
        in_dominant_material=float(np.mean(material[red] == np.argmax(weight))),
    )


def coordinate_edges(coords):
    """Positive-axis six-neighbour edges between listed voxel coordinates.

    Keys use the per-axis extent + 1 ( the former fixed 512 stride collided on the LLFF y axis of 1156;
    unchanged edges on grids up to 512 per axis)."""
    coords = coords.astype(np.int64)
    ny, nz = (int(coords[:, 1].max()) + 2, int(coords[:, 2].max()) + 2) if len(coords) else (1, 1)
    key = (coords[:, 0] * ny + coords[:, 1]) * nz + coords[:, 2]
    order = np.argsort(key)
    sorted_key = key[order]
    us, vs = [], []
    for step in (ny * nz, nz, 1):
        target = key + step
        at = np.searchsorted(sorted_key, target).clip(max=len(key) - 1)
        hit = sorted_key[at] == target
        us.append(np.nonzero(hit)[0])
        vs.append(order[at[hit]])
    return np.concatenate(us), np.concatenate(vs)


def palette(ids):
    hue = (np.asarray(ids) * 0.6180339887) % 1.0
    k = (np.array([5.0, 3.0, 1.0])[None] + hue[:, None] * 6) % 6
    return 0.95 - 0.95 * 0.65 * np.clip(np.minimum(k, 4 - k), 0, 1)


def propagate(grid, rows, labels, weight, sigma_thresh, radius=2, include_observed=False):
    """Give unlabelled dense voxels the label of their highest-weight labelled 6-neighbour.

    Only rows with activated density > sigma_thresh (or, with include_observed, any training-view
    observation weight > 0) and no label are candidates; radius < 0 runs
    until no new voxel can be labelled (unlimited);
    each round reads the previous round's labels, so the result is order free.
    Existing labels never change. Returns appended rows/labels and per-round counts.
    """
    import torch

    device = grid.device
    label = torch.full((grid.capacity,), -1, dtype=torch.long, device=device)
    label[rows] = torch.as_tensor(labels, device=device, dtype=torch.long)
    density = grid.act_fn(grid.density_data.detach()).reshape(-1)
    candidate = density > sigma_thresh
    if include_observed:
        candidate = candidate | (grid.obs_weight_data.detach().reshape(-1) > 0)
    candidate = candidate & (label < 0)
    stored = torch.nonzero(grid.links >= 0)
    coord = torch.empty((grid.capacity, 3), dtype=torch.long, device=device)
    coord[grid.links[tuple(stored.T)].long()] = stored
    bounds = torch.tensor(grid.links.shape, device=device)
    rounds, added = [], []
    for _ in range(radius if radius > 0 else 1 << 20):  # radius < 0: unlimited
        previous = label.clone()
        open_rows = torch.nonzero(candidate & (previous < 0)).reshape(-1)
        best_w = torch.full((len(open_rows),), -1.0, device=device, dtype=weight.dtype)
        best_l = torch.full((len(open_rows),), -1, dtype=torch.long, device=device)
        for axis in range(3):
            for sign in (-1, 1):
                n = coord[open_rows].clone()
                n[:, axis] += sign
                inside = ((n >= 0) & (n < bounds)).all(1)
                neighbour = torch.full((len(open_rows),), -1, dtype=torch.long, device=device)
                neighbour[inside] = grid.links[tuple(n[inside].T)].long()
                ok = neighbour >= 0
                ok[ok.clone()] = previous[neighbour[ok]] >= 0
                w = torch.full_like(best_w, -1.0)
                w[ok] = weight[neighbour[ok]] + 1e-9
                better = w > best_w
                best_w[better] = w[better]
                best_l[better] = previous[neighbour[better]]
        got = best_l >= 0
        if not got.any():
            break
        label[open_rows[got]] = best_l[got]
        added.append(open_rows[got])
        rounds.append(int(got.sum()))
    new = torch.cat(added) if added else torch.zeros(0, dtype=torch.long, device=device)
    remaining = int((candidate & (label < 0)).sum())
    return (
        new,
        label[new].cpu().numpy(),
        coord[new].cpu().numpy(),
        dict(
            radius=radius,
            propagated_per_round=rounds,
            propagated=int(len(new)),
            remaining_dense_unlabelled=remaining,
            sigma_thresh=sigma_thresh,
            include_observed=include_observed,
            rule='label of the highest-q labelled 6-neighbour from the previous round',
        ),
    )


def surface_labels(grid, cfg, inputs, log, radius=0, levels=LEVELS, cleanup_level=None, propagate_observed=False):
    """Surface-graph labels on the current grid (KDE over every surface voxel), optionally propagated to dense
    unlabelled voxels."""
    import torch

    from igrid.train.priors import build_surface_graph

    graph = build_surface_graph(
        grid,
        sigma_thresh=float(cfg['SURFACE_SIGMA_THRESH']),
        q_min=float(cfg['SURFACE_Q_MIN']),
        q_scale_eps=float(cfg['SURFACE_Q_SCALE_EPS']),
    )
    rows = graph['eligible_rows'].long()
    position = torch.full((grid.capacity,), -1, dtype=torch.long, device=grid.device)
    position[rows] = torch.arange(len(rows), device=grid.device)
    u = position[graph['edge_u'].long()].cpu().numpy()
    v = position[graph['edge_v'].long()].cpu().numpy()
    log_r = grid.albedo_data.detach()[rows].clamp(-12, 4).double()
    mass = graph['q_hat'][rows].double()
    donors = torch.ones(len(rows), dtype=torch.bool, device=grid.device)
    tick = time.perf_counter()
    labels = multiscale(
        log_r,
        mass,
        donors,
        u,
        v,
        levels=levels,
        cleanup_level=cleanup_level,
        spread=cfg.get('MATERIAL_BANDWIDTH') or 'scott',
        valley_tau=float(cfg.get('MATERIAL_VALLEY_TAU') or 0),
    )
    torch.cuda.synchronize()
    coords = graph['eligible_coords'].cpu().numpy()
    info = dict(
        labelling_seconds=time.perf_counter() - tick,
        surface_voxels=int(len(rows)),
        donors_count=int(donors.sum()),
        donors_mode='all',
        propagation=None,
        valley=labels['valley'],
    )
    material, region = labels['material'], labels['region']
    if radius:
        new, label1, new_coords, info['propagation'] = propagate(
            grid,
            rows,
            material[levels[0]],
            graph['q_hat'].double(),
            float(cfg['SURFACE_SIGMA_THRESH']),
            radius,
            include_observed=propagate_observed,
        )
        material = {levels[0]: np.concatenate((material[levels[0]], label1))}
        for level, parent in zip(levels[1:], labels['parents']):
            material[level] = parent[material[levels[levels.index(level) - 1]]]
        rows = torch.cat((rows, new))
        coords = np.concatenate((coords, new_coords))
        log_r = torch.cat((log_r, grid.albedo_data.detach()[new].clamp(-12, 4).double()))
        mass = torch.cat((mass, graph['q_hat'][new].double()))
        donors = torch.cat((donors, torch.ones(len(new), dtype=torch.bool, device=grid.device)))
        cu, cv = coordinate_edges(coords)
        region = {k: components(material[k], cu, cv, len(rows)) for k in levels}
    return dict(
        rows=rows,
        coords=coords,
        material=material,
        region=region,
        parents=labels['parents'],
        log_r=log_r,
        mass=mass,
        donors=donors,
        levels=levels,
        multiscale=labels,
        info=info,
        edges=(u, v),
    )


def summarize(lab, result, control=None):
    mass_np, log_r_np = lab['mass'].cpu().numpy(), lab['log_r'].cpu().numpy()
    m = lab['multiscale']
    result['labels'] = {str(k): statistics(lab['material'][k], lab['region'][k], mass_np) for k in lab['levels']}
    surface = int(lab['info']['surface_voxels'])  # the first rows are the surface voxels (then the propagated ones)
    for k in lab['levels']:
        result['labels'][str(k)]['surface_mass_materials_for'] = mass_coverage(
            np.asarray(lab['material'][k][:surface]), mass_np[:surface]
        )
    result['red_parts'] = {str(k): red_parts(log_r_np, lab['material'][k], mass_np) for k in lab['levels']}
    result.update(
        grids=m['grids'],
        zero_density_assigned=m['zero_density_assigned'],
        cleanup=m['cleanup'],
        eps_intensity=m['eps'],
        bandwidth=m['bandwidth'],
        raw_level1_modes=m['raw_level1_modes'],
    )
    result.update({k: v for k, v in lab['info'].items()})
    if control is not None:
        z = np.load(control / 'labels.npz')
        cu, cv = coordinate_edges(z['coords'])
        result['control_labels'] = statistics(
            z['material'], components(z['material'], cu, cv, len(z['material'])), np.ones(len(z['material']))
        )


def level_name(k):
    """File-key spelling of a bandwidth multiple: 3 -> '3', 2.5 -> '2.5'."""
    return f'{float(k):g}'


def alignment_levels(level):
    """Nested label levels for an alignment bandwidth multiple X: 1 and X, plus 2 when X > 2. X is always the last
    (coarsest) level, where the alignment and the material gauge run (X < 2: (1, X); X = 1: a single level)."""
    level = float(level)
    if level < 1:
        raise ValueError(f'ALIGN_BANDWIDTH must be >= 1, got {level:g}')
    key = int(level) if level.is_integer() else level
    return tuple(sorted({1, key} | ({2} if level > 2 else set())))


def save_labels(lab, path, grid):
    levels = lab['levels']
    np.savez(
        path,
        rows=lab['rows'].cpu().numpy(),
        coords=lab['coords'],
        levels=np.array(levels, dtype=float),
        tau=np.array(TAU),
        resolution=np.array(grid.links.shape),
        capacity=np.array(grid.capacity),
        surface_voxels=np.array(lab['info']['surface_voxels']),
        **{f'material_{level_name(k)}': lab['material'][k] for k in levels},
        **{f'region_{level_name(k)}': lab['region'][k] for k in levels},
        **{f'parent_{level_name(a)}_to_{level_name(b)}': p for a, b, p in zip(levels[:-1], levels[1:], lab['parents'])},
        editing_policy=np.array(
            'explicit nested labels; R edits make the residual of the edited voxels gray; '
            'rows after surface_voxels are propagated'
        ),
    )


def run_image_views(test):
    """The five test views of the label, edit-demo and edit-mask images of a run."""
    return np.linspace(0, len(test.c2w), 5, endpoint=False, dtype=int).tolist()


def labels_image(grid, test, rows, material, levels, path):
    """RUN_IMAGES['labels']: every labelled voxel painted in its material palette colour per level (R panel on the
    background brightness of the RGB); grid R restored afterwards."""
    import torch

    from igrid.render import components as render
    from igrid.render import mosaic, on_background

    original = grid.albedo_data.detach().clone()
    items = []
    with torch.no_grad():
        try:
            for view in run_image_views(test):
                for k in levels:
                    colors = torch.as_tensor(palette(material[k]), device=grid.device, dtype=original.dtype)
                    grid.albedo_data.data[rows] = colors.log()
                    values = render(grid, camera(test, view))
                    items.append(
                        (
                            on_background(
                                values[1].cpu().numpy(), values[4].cpu().numpy(), grid.opt.background_brightness
                            ),
                            f'view {view} materials x{level_name(k)}',
                        )
                    )
                grid.albedo_data.data.copy_(original)
        finally:
            grid.albedo_data.data.copy_(original)
    mosaic(items, len(levels)).save(path)


def selection_mask(grid, cam, rows, member, original):
    """R panel with the labelled voxels grey (0.8) and the member rows red (0.9, 0.1, 0.1), on the background
    brightness of the RGB; grid R restored to `original` afterwards."""
    import torch

    from igrid.render import components as render
    from igrid.render import on_background

    log = lambda c: torch.log(torch.tensor(c, device=grid.device, dtype=original.dtype))
    try:
        grid.albedo_data.data[rows] = log([0.8, 0.8, 0.8])
        grid.albedo_data.data[rows[member]] = log([0.9, 0.1, 0.1])
        values = render(grid, cam)
    finally:
        grid.albedo_data.data.copy_(original)
    return on_background(values[1].cpu().numpy(), values[4].cpu().numpy(), grid.opt.background_brightness)


def labels_output(grid, test, lab, out):
    """RUN_IMAGES['labels']: the material labels of every level on the test views of the final model."""
    with torch.no_grad():
        labels_image(grid, test, lab['rows'], lab['material'], lab['levels'], out / RUN_IMAGES['labels'])


def eval_mode(grid):
    grid.opt.step_size = 0.5
    grid.opt.stop_thresh = grid.stop_thresh = 1e-7
    grid.opt.near_clip = 0.0
    grid.opt.background_brightness = 1.0


# --- material brightness calibration ---

MIN_EDGES = 20  # edges required for a material pair
RIDGE = 1e-3  # weight of sum l_m^2 (pair weights sum to 1)
DILATE = 8  # 6-neighbour rounds that carry l to unlabelled voxels
ANCHOR = 0.75  # quantile of S' fixed to 1


def weighted_quantile_np(value, weight, p):
    order = np.argsort(value)
    cumulative = np.cumsum(weight[order])
    return float(value[order][min(np.searchsorted(cumulative, p * cumulative[-1]), len(value) - 1)])


def support(grid):
    q, w = grid.obs_weight_data.reshape(-1), grid.obs_iw_sum.reshape(-1)
    return (
        (q > 0)
        & (w > 0)
        & (grid.density_data.reshape(-1) > 0.1)
        & torch.isfinite(w)
        & torch.isfinite(grid.shading_data.reshape(-1))
        & torch.isfinite(grid.albedo_data).all(-1)
    )


def shifted(volume, shift, axis):
    """volume moved by +-1 along axis with zero fill (no wrap-around at the grid border)."""
    out = torch.zeros_like(volume)
    n = volume.shape[axis]
    if shift > 0:
        out.narrow(axis, 1, n - 1).copy_(volume.narrow(axis, 0, n - 1))
    else:
        out.narrow(axis, 0, n - 1).copy_(volume.narrow(axis, 1, n - 1))
    return out


def pair_equations(A, B, D, W, M, min_edges=MIN_EDGES, statistic='median'):
    """Per material pair (a < b): robust log-S jump. Returns rows [(a, b)], targets, normalised pair weights, records."""
    key = A.astype(np.int64) * M + B
    order = np.argsort(key, kind='stable')
    key, D, W = key[order], D[order], W[order].astype(np.float64)
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(key)]
    pairs, targets, weights = [], [], []
    for s, e in zip(starts, ends):
        if e - s < min_edges:
            continue
        d, w = D[s:e], W[s:e]
        if statistic == 'median':
            value = weighted_quantile_np(d, w, 0.5)
        elif statistic == 'mean':
            value = float(np.average(d, weights=w))
        else:
            raise ValueError(f'Unknown statistic {statistic}')
        pairs.append(divmod(int(key[s]), M))
        targets.append(value)
        weights.append(w.sum())
    weights = np.asarray(weights) / max(float(np.sum(weights)), 1e-30)
    return pairs, np.asarray(targets), weights


def solve_relative(pairs, targets, weights, M, ridge=RIDGE):
    H = ridge * np.eye(M)
    g = np.zeros(M)
    for (a, b), r, k in zip(pairs, targets, weights):
        H[a, a] += k
        H[b, b] += k
        H[a, b] -= k
        H[b, a] -= k
        g[a] += k * r
        g[b] -= k * r
    # Single-threaded LAPACK: the system is small (materials), and a multithreaded MKL solve can deadlock when another
    # OpenMP runtime (e.g. cv2) is loaded under MKL_THREADING_LAYER=GNU.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        return np.linalg.solve(H, g)


@torch.no_grad()
def material_field(grid, mrow, ell, dilate=DILATE):
    """Voxel field l (capacity,) from per-material factors ell (mrow: material index per row, -1 = unlabelled) and the
    DILATE rounds of 6-neighbour averaging into unlabelled voxels; returns (field, assigned). Depends only on the
    labels and the grid topology, so a calibrated grid can be restored from the stored factors."""
    dev = grid.device
    links = grid.links.long()
    cap = grid.capacity
    field = torch.zeros(cap, device=dev)
    assigned = mrow >= 0
    field[assigned] = torch.as_tensor(ell, device=dev, dtype=torch.float32)[mrow[assigned]]
    if dilate:
        valid = links >= 0
        index = links.clamp_min(0)
        volume = torch.where(valid, field[index], torch.zeros((), device=dev))
        known = valid & assigned[index]
        for _ in range(dilate):
            total = torch.zeros_like(volume)
            count = torch.zeros_like(volume)
            for axis in range(3):
                for shift in (1, -1):
                    total += shifted(volume * known, shift, axis)
                    count += shifted(known.float(), shift, axis)
            new = valid & ~known & (count > 0)
            volume = torch.where(new, total / count.clamp_min(1), volume)
            known = known | new
        field[links[valid]] = volume[valid]
        assigned = torch.zeros(cap, dtype=torch.bool, device=dev)
        assigned[links[valid]] = known[valid]
    return field, assigned


@torch.no_grad()
def solve(
    grid,
    rows,
    material,
    min_edges=MIN_EDGES,
    ridge=RIDGE,
    dilate=DILATE,
    anchor=ANCHOR,
    edge_weight='min',
    statistic='median',
):
    """Voxel field l (capacity,), constant c and a record. rows: labelled grid rows; material: their material ids."""
    dev = grid.device
    links = grid.links.long()
    cap = grid.capacity
    ids, inverse = np.unique(np.asarray(material), return_inverse=True)
    M = len(ids)
    mrow = torch.full((cap,), -1, dtype=torch.long, device=dev)
    mrow[torch.as_tensor(np.asarray(rows), device=dev).long()] = torch.as_tensor(inverse, device=dev)
    ok = support(grid)
    w = grid.obs_iw_sum.reshape(-1)
    log_s = grid.shading_data.reshape(-1).clamp(-12, 4)
    A, B, D, W = [], [], [], []
    for axis in range(3):
        u = links.narrow(axis, 0, links.shape[axis] - 1).reshape(-1)
        v = links.narrow(axis, 1, links.shape[axis] - 1).reshape(-1)
        keep = (u >= 0) & (v >= 0)
        u, v = u[keep], v[keep]
        keep = ok[u] & ok[v] & (mrow[u] >= 0) & (mrow[v] >= 0) & (mrow[u] != mrow[v])
        u, v = u[keep], v[keep]
        a, b, d = mrow[u], mrow[v], log_s[u] - log_s[v]
        flip = a > b
        A.append(torch.where(flip, b, a))
        B.append(torch.where(flip, a, b))
        D.append(torch.where(flip, -d, d))
        if edge_weight == 'min':
            W.append(torch.minimum(w[u], w[v]))
        elif edge_weight == 'geometric':
            W.append((w[u] * w[v]).sqrt())
        elif edge_weight == 'uniform':
            W.append(torch.ones_like(d))
        else:
            raise ValueError(f'Unknown edge weight {edge_weight}')
    A, B, D, W = (torch.cat(x).cpu().numpy() for x in (A, B, D, W))
    pairs, targets, weights = pair_equations(A, B, D, W, M, min_edges, statistic)
    ell = solve_relative(pairs, targets, weights, M, ridge)
    field, assigned = material_field(grid, mrow, ell, dilate)
    weight = w[ok].double().cpu().numpy()
    c = math.log(weighted_quantile_np((log_s[ok] - field[ok]).exp().cpu().numpy(), weight, anchor))
    sizes = np.bincount(inverse, minlength=M)
    dense = grid.density_data.reshape(-1) > 0.1
    record = dict(
        boundary_graph=boundary_graph(pairs, sizes),
        constants=dict(
            min_edges=min_edges,
            ridge=ridge,
            dilate=dilate,
            anchor_quantile=anchor,
            s_ref=1.0,
            edge_weight=edge_weight,
            statistic=statistic,
        ),
        materials=int(M),
        pairs_used=len(pairs),
        c=c,
        global_K=math.exp(c),
        dense_voxels_without_material_factor=int((dense & ~assigned).sum()),
        K_material={
            str(int(ids[m])): dict(K=math.exp(float(ell[m]) + c), voxels=int(sizes[m])) for m in np.argsort(-sizes)
        },
        pairs=[
            dict(a=int(ids[a]), b=int(ids[b]), target_dlogS=float(t), weight=float(k))
            for (a, b), t, k in sorted(zip(pairs, targets, weights), key=lambda x: -x[2])[:40]
        ],
    )
    return field, c, record


def boundary_graph(pairs, sizes):
    """The material graph of the calibration (an edge per material pair with >= MIN_EDGES boundary edges):
    the share of the labelled voxels in its largest connected component, and the share of the materials (and of their
    voxels) that receive a shift, i.e. belong to at least one used pair (materials without a pair keep l = 0 by the
    ridge term)."""
    M = len(sizes)
    parent = np.arange(M)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    paired = np.zeros(M, bool)
    for a, b in pairs:
        paired[a] = paired[b] = True
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(a) for a in range(M)])
    component_voxels = np.bincount(roots, weights=sizes, minlength=M)
    total = max(float(sizes.sum()), 1.0)
    return dict(
        pairs=len(pairs),
        components=int(len(np.unique(roots))),
        largest_component_voxel_share=float(component_voxels.max() / total) if M else 0.0,
        largest_component_materials=int(np.bincount(roots, minlength=M).max()) if M else 0,
        shifted_material_share=float(paired.mean()) if M else 0.0,
        shifted_voxel_share=float(sizes[paired].sum() / total),
        definition='edge = material pair with >= MIN_EDGES boundary voxel edges; shifted = in >= 1 used pair',
    )


@torch.no_grad()
def apply(grid, field, c):
    """log R += l + c, log S -= l + c in place; returns clamp-range diagnostics."""
    shift = (field + c).to(grid.albedo_data.dtype)
    grid.albedo_data.data += shift[:, None]
    grid.shading_data.data -= shift.reshape(grid.shading_data.shape).to(grid.shading_data.dtype)
    ok = support(grid)
    return dict(
        outside_clamp_fraction=dict(
            log_R=float(((grid.albedo_data[ok] > 4) | (grid.albedo_data[ok] < -12)).any(-1).float().mean()),
            log_S=float(
                ((grid.shading_data.reshape(-1)[ok] > 4) | (grid.shading_data.reshape(-1)[ok] < -12)).float().mean()
            ),
        )
    )


def calibrate(grid, rows, material, log=None):
    tick = time.perf_counter()
    field, c, record = solve(grid, rows, material)
    record.update(
        apply(grid, field, c),
        seconds=time.perf_counter() - tick,
        application='final.npz stores calibrated log R / log S; K_v = exp(l_v + c); RGB model unchanged per voxel',
    )
    if log:
        log('material_gauge', {k: v for k, v in record.items() if k not in ('K_material', 'pairs')})
    return record


SHARE_DIRECTIONS = 512


@torch.no_grad()
def residual_shares(grid, rows, weight, chunk=1 << 16):
    """View-independent share of the residual on the surface voxels (rows; weight = visible mass q_hat), three
    definitions (None for a model without residual):
      paper: mean over voxels and channels of |Y0 c0| / mean reflectance over the same voxels (supplement);
      coefficient_energy: sum_v w_v |Y0 c0|^2 / sum_v w_v (|Y0 c0|^2 + sum_{b>=1} |c_b|^2), the DC share of the
        sphere-mean energy of the pre-activation DCSH sum (the DCSH basis functions of degree >= 1 have unit mean square);
      direction_mean_energy: sum_v w_v |mean_d Re_v(d)|^2 / sum_v w_v mean_d |Re_v(d)|^2 of the activated residual
        Re = scale tanh(.) on SHARE_DIRECTIONS uniform (Fibonacci) directions."""
    if grid.residual_data.numel() == 0:
        return None
    dim, start = int(grid.residual_basis_dim), int(grid.residual_basis_start)
    rows = torch.as_tensor(rows, device=grid.device).long()
    w = torch.as_tensor(weight, device=grid.device).double()
    k = torch.arange(SHARE_DIRECTIONS, dtype=torch.float64) + 0.5
    z = 1 - 2 * k / SHARE_DIRECTIONS
    r, phi = (1 - z * z).sqrt(), math.pi * (1 + 5**0.5) * k
    dirs = torch.stack((r * phi.cos(), r * phi.sin(), z), 1).float().to(grid.device)
    basis = grid.component_bases(dirs)[:, start : start + dim].float()
    y0 = 0.28209479177387814
    sums = torch.zeros(6, dtype=torch.float64, device=grid.device)
    for lo in range(0, len(rows), chunk):
        part = rows[lo : lo + chunk]
        c = grid.residual_data.detach()[part].float().view(-1, 3, dim)
        wp = w[lo : lo + chunk]
        dc = c[:, :, 0] * y0 if start == 0 else torch.zeros_like(c[:, :, 0])
        high = (c[:, :, 1:] if start == 0 else c).square().sum((1, 2)).double()
        e0 = dc.square().sum(1).double()
        re = grid.residual_scale * torch.tanh(torch.einsum('vcb,kb->vck', c, basis))
        mean = re.mean(2)
        sums += torch.stack(
            (
                dc.abs().double().sum(),
                grid.albedo_data.detach()[part].clamp(-12, 4).exp().double().sum(),
                (wp * e0).sum(),
                (wp * (e0 + high)).sum(),
                (wp * mean.square().sum(1).double()).sum(),
                (wp * re.square().sum(1).mean(1).double()).sum(),
            )
        )
    sums = sums.cpu().tolist()
    return dict(
        paper=sums[0] / max(sums[1], 1e-30),
        coefficient_energy=sums[2] / max(sums[3], 1e-30),
        direction_mean_energy=sums[4] / max(sums[5], 1e-30),
        surface_voxels=int(len(rows)),
        residual_has_dc=start == 0,
        directions=SHARE_DIRECTIONS,
    )


# --- fit and alignment ---

ALIGN_EPOCHS = 2
TEACHER_OPACITY = 0.5
# Alignment settings: rule-A targets, unlimited propagation including observed sparse voxels.
SPEC = dict(radius=-1, target='evidence', donors='all', propagate_observed=True)


def targets(lab, kind, level):
    """Per-labelled-row target log R (q-weighted log means).

    material: the material's stably lit members (all members when it has none);
    region: every member of the x3 region;
    evidence: the material target for regions that contain lit
    voxels, the region's own mean for regions without any lit evidence.
    """
    import torch

    if kind == 'evidence':
        material, info_m = targets(lab, 'material', level)
        region, info_r = targets(lab, 'region', level)
        group = torch.as_tensor(lab['region'][level], device=lab['log_r'].device).long()
        lit = torch.zeros(int(group.max()) + 1, device=group.device, dtype=lab['mass'].dtype).index_add_(
            0, group, lab['mass'] * lab['donors'].to(lab['mass'].dtype)
        )
        evidence = lit[group] > 0
        return torch.where(evidence[:, None], material, region), dict(
            kind=kind,
            level=level,
            materials=info_m['groups'],
            regions=info_r['groups'],
            regions_with_lit=int((lit > 0).sum()),
            voxels_with_material_target=float(evidence.double().mean()),
            groups_without_lit_donors=info_m['groups_without_lit_donors'],
        )
    log_r, mass, donors = lab['log_r'], lab['mass'], lab['donors']
    group = torch.as_tensor(lab['material' if kind == 'material' else 'region'][level], device=log_r.device).long()
    count = int(group.max()) + 1

    def mean(weight):
        total = torch.zeros(count, 3, device=log_r.device, dtype=log_r.dtype).index_add_(
            0, group, weight[:, None] * log_r
        )
        norm = torch.zeros(count, device=log_r.device, dtype=log_r.dtype).index_add_(0, group, weight)
        return total, norm

    total, norm = mean(mass)
    fallback = 0
    if kind == 'material':
        lit_total, lit_norm = mean(mass * donors.to(mass.dtype))
        has = lit_norm > 0
        fallback = int((~has).sum())
        total, norm = torch.where(has[:, None], lit_total, total), torch.where(has, lit_norm, norm)
    target = total / norm.clamp_min(1e-30)[:, None]
    return target[group], dict(kind=kind, level=level, groups=count, groups_without_lit_donors=fallback)


class AlignPrior:
    """Fit phase (RGB only) and ray-level R alignment right before the suffix; used by igrid.train.trainer.decompose."""

    def __init__(self, cfg, schedule, inputs, log, smoke_steps=None, spec=SPEC, epochs=ALIGN_EPOCHS):
        self.cfg, self.schedule, self.inputs, self.log = cfg, schedule, inputs, log
        self.diagnostics = self.calibration = None
        self.reflectance_scale = 1.0
        self.events, self.refreshes = [], []
        self.seconds = 0.0
        self.graph_state = self.links = None
        self.spread = cfg.get('MATERIAL_BANDWIDTH') or 'scott'
        from igrid.data import set_event_log

        set_event_log(log)

        self.levels = alignment_levels(cfg['ALIGN_BANDWIDTH'])
        self.level = self.levels[-1]
        self.radius, self.kind = spec['radius'], spec['target']
        self.propagate_observed, self.epochs, self.smoke_steps = spec['propagate_observed'], epochs, smoke_steps
        self.lab, self.alignment = None, {}
        # Observed cache in the fit: the fit reads no cache and the loop rebuilds none in it (Schedule.cache_points);
        # the cache is rebuilt once right before labelling (before_suffix, self.rebuild).
        self.rebuild = None  # the loop's observed-cache rebuild (set at the fit start)
        # callable(grid, name) set by the entry; writes RUN_IMAGES[name] of the in-memory model: fit (fit end,
        # before labels and alignment) and aligned (after the alignment, before the residual refinement).
        self.overview_hook = None

    def update(self, grid, optimizer, step, rebuild, graph_state):
        """Fit events: at the fit start the observed cache is rebuilt and the reflectance Adam moments restart."""

        tick = time.perf_counter()
        if step == self.schedule.first:
            self.start(grid, optimizer, rebuild, graph_state)
        event = dict(step=step, seconds=time.perf_counter() - tick)
        self.events.append(event)
        self.log('fit_event', event)
        self.seconds += event['seconds']

    def start(self, grid, optimizer, rebuild, graph_state):
        """Fit start: keep the loop's cache rebuild and restart the reflectance Adam moments."""
        import torch

        with torch.no_grad():
            # The fit reads no observed-colour cache. Fill the grid's cached device constants (world2grid
            # offset/scaling, direction scaling) here so the first fit step is not the first host-to-device copy
            # inside a CUDA-graph capture.
            self.rebuild = rebuild
            probe = torch.zeros(1, 3, device=grid.links.device)
            grid.world2grid(probe)
            grid._const(grid._scaling * grid._grid_size(), probe.device)
            self.graph_state, self.links = graph_state, grid.links
            getattr(optimizer, '_field_optimizer', optimizer).state.pop(grid.albedo_data, None)

    def release(self):
        self.graph_state = self.links = None

    def overview(self, grid, name):
        """RUN_IMAGES[name] (fit, aligned) through the entry's hook."""
        if self.overview_hook is None:
            return
        tick = time.perf_counter()
        self.overview_hook(grid, name)
        self.log(f'{name}_overview', dict(seconds=time.perf_counter() - tick))

    def before_suffix(self, grid, data, args):
        """Labels of the fitted model, then the ray-level alignment of R towards the material targets (S follows the
        RGB loss); density and residual stay frozen."""
        import torch

        self.overview(grid, 'fit')
        # stage timing (CUDA-synchronised wall time): label cache rebuild, labels, alignment
        torch.cuda.synchronize()
        timing_tick = time.perf_counter()
        self.rebuild('label')
        torch.cuda.synchronize()
        label_cache_seconds = time.perf_counter() - timing_tick
        tick = time.perf_counter()
        lab, row_target, teacher, info, gap_before = self._label(grid)
        steps = alignment_steps(self.cfg, self.schedule, self.smoke_steps, self.epochs)
        lr = self.schedule.field_lr(self.schedule.end - 1)
        self._align(grid, data, args, teacher, steps, lr)
        gap_after = self._target_gap(grid, lab, row_target)
        self.alignment = dict(
            info,
            steps=steps,
            learning_rate=lr,
            teacher_opacity=TEACHER_OPACITY,
            levels=list(self.levels),
            ramp='0.5 -> 1 linear',
            updated=['albedo (teacher only)', 'shading (RGB only)'],
            frozen=['density', 'residual'],
            propagation_radius=self.radius,
            mean_abs_log_gap_to_target=dict(before=gap_before, after=gap_after),
            seconds=time.perf_counter() - tick,
            ray_order='current epoch permutation, no reshuffle',
        )
        torch.cuda.synchronize()
        self.timing = dict(
            label_cache_seconds=label_cache_seconds,
            labels_seconds=lab['info']['labelling_seconds'],
            labels_and_alignment_seconds=time.perf_counter() - timing_tick,
        )
        self.log('alignment_done', self.alignment)
        self.overview(grid, 'aligned')
        # Release the fit-only structures (surface graph); events, labels and the alignment record are kept.
        self.release()

    def _label(self, grid):
        """Surface labels and the alignment teacher: the stored log R with the target of every labelled row."""
        import torch

        from igrid.train import materials as el

        with torch.no_grad():
            lab = el.surface_labels(
                grid,
                self.cfg,
                self.inputs,
                self.log,
                radius=self.radius,
                levels=self.levels,
                propagate_observed=self.propagate_observed,
            )
            row_target, info = targets(lab, self.kind, level=self.level)
            teacher = grid.albedo_data.detach().clone()
            teacher[lab['rows']] = row_target.to(teacher.dtype)
            gap_before = float((lab['mass'][:, None] * (lab['log_r'] - row_target).abs()).sum() / lab['mass'].sum() / 3)
        self.lab = lab
        return lab, row_target, teacher, info, gap_before

    def _optimizer(self, grid, lr):
        """Row-local Adam (no weight decay) on log R and log S: the rows with a nonzero R or S gradient (teacher and
        RGB), each with its own bias-correction step, in one CUDA pass."""
        import torch

        fields = (grid.albedo_data, grid.shading_data)
        states = [
            dict(
                exp_avg=torch.zeros_like(f),
                exp_avg_sq=torch.zeros_like(f),
                step=torch.zeros(f.size(0), device=f.device),
            )
            for f in fields
        ]
        if self.cfg.get('ADAM_STATE_DTYPE', 'fp32') == 'bf16':  # bf16 moments
            for state in states:
                for key in ('exp_avg', 'exp_avg_sq'):
                    state[key] = state[key].to(torch.bfloat16)
        return _FusedRowAdam(fields, states, lr)

    def _align(self, grid, data, args, teacher, steps, lr):
        """The alignment steps: one backward of the RGB loss (to S only) and the teacher loss on the rendered
        reflectance (to R only), replayed from a CUDA graph; the optimizer stays eager."""
        import torch
        import torch.nn.functional as F

        from igrid.model import Rays
        from igrid.train.trainer import StepGraph

        optimizer = self._optimizer(grid, lr)
        epoch, n = self.schedule.epoch, len(data.rays.origins)
        zeros = lambda: torch.zeros((), device=grid.albedo_data.device, dtype=torch.float64)
        window = dict(psnr=zeros(), teacher=zeros(), coverage=zeros(), count=0)  # zeroed in place (CUDA graph)
        grid.clear_density_touch()
        # Density and residual are frozen: no gradients are computed for them.
        frozen_flags = [(p, p.requires_grad) for p in (grid.density_data, grid.residual_data)]
        for parameter, _ in frozen_flags:
            parameter.requires_grad_(False)
        step_graph = StepGraph(lambda: grid, args.batch_size, weights=1)
        for i in range(steps):
            PROGRESS.update('align')
            lo = (i % epoch) * args.batch_size
            hi = min(lo + args.batch_size, n)
            weight = 0.5 + 0.5 * min(i / max(steps - 1, 1), 1.0)
            weights = step_graph.weights([weight])
            origins, dirs, gt = step_graph.inputs(
                data.rays.origins[lo:hi], data.rays.dirs[lo:hi], data.rays.composited_gt[lo:hi]
            )
            rays = Rays(origins, dirs)

            def forward_backward():
                for parameter in grid.parameters():
                    parameter.grad = None
                # the kernel keeps the RGB loss away from the albedo gradient
                outputs = grid.volume_render_training(rays, return_flag=1, albedo_from_rgb=False)
                rgb, reflectance = outputs[0], outputs[1]
                mse = F.mse_loss(gt, rgb)
                with torch.no_grad():
                    live = grid.albedo_data.data
                    grid.albedo_data.data = teacher
                    reference = grid.volume_render_training(rays, return_flag=1)
                    grid.albedo_data.data = live
                    mask = reference[4].reshape(-1) >= TEACHER_OPACITY
                error = (reflectance - reference[1].detach()).square().mean(-1)
                # Masked mean without a host branch: error[mask].mean() when any ray qualifies, else 0 (no gradient).
                covered = mask.to(error.dtype)
                teacher_loss = (error * covered).sum() / covered.sum().clamp_min(1.0)
                (mse + weights[0] * teacher_loss).backward()
                window['psnr'] += -10 * torch.log10(mse.detach().clamp_min(1e-12))
                window['teacher'] += teacher_loss.detach()
                window['coverage'] += covered.mean()

            step_graph.run(('align', True), forward_backward, eager=hi - lo != args.batch_size)
            optimizer.step()
            window['count'] += 1
            if window['count'] == 500 or i + 1 == steps:
                c = window['count']
                self.log(
                    'alignment',
                    dict(
                        step=i + 1,
                        **{k: float(v) / c for k, v in window.items() if k != 'count'},
                        teacher_weight=weight,
                    ),
                )
                for key in ('psnr', 'teacher', 'coverage'):
                    window[key].zero_()
                window['count'] = 0
        self.log('alignment_step_graph', step_graph.record())
        for parameter, flag in frozen_flags:
            parameter.requires_grad_(flag)
        for parameter in grid.parameters():
            parameter.grad = None

    @staticmethod
    def _target_gap(grid, lab, row_target):
        """Mean absolute log gap between the aligned R and the targets, accumulated over row chunks."""
        import torch

        with torch.no_grad():
            gap_sum = 0.0
            for start in range(0, len(lab['rows']), 1 << 20):
                part = slice(start, start + (1 << 20))
                aligned = grid.albedo_data.detach()[lab['rows'][part]].clamp(-12, 4).double()
                gap_sum += float((lab['mass'][part, None] * (aligned - row_target[part]).abs()).sum())
            return gap_sum / float(lab['mass'].sum()) / 3


class _FusedRowAdam:
    """Row-local Adam on log R and log S in one sync-free CUDA pass (fused_row_adamw_step); the active rows are those
    with a nonzero R or S gradient."""

    def __init__(self, fields, states, lr):
        import torch

        from igrid.train.trainer import _DeviceScalars

        self.fields, self.states, self.lr = fields, states, lr
        self.scalars = _DeviceScalars(7, fields[0].device)
        rows = fields[0].size(0)
        self.touch = torch.zeros(rows, dtype=torch.bool, device=fields[0].device)
        self.rows = torch.empty(rows, dtype=torch.int32, device=fields[0].device)
        self.count = torch.zeros(1, dtype=torch.int32, device=fields[0].device)

    def step(self):
        import torch

        from igrid.model import cuda_ops

        operands = [
            [f, f.grad, s['exp_avg'], s['exp_avg_sq'], s['step']] if f.grad is not None else []
            for f, s in zip(self.fields, self.states)
        ]
        with torch.no_grad():
            cuda_ops.fused_row_adamw_step(
                self.touch,
                [],
                operands[0],
                operands[1],
                [],
                self.scalars.put([0.0, self.lr, 0.0, self.lr, 0.0, 0.0, 0.0]),
                self.rows,
                self.count,
                (0.9, 0.999, 1e-8),
                (0.9, 0.999, 1e-8),
                (0.9, 0.999, 1e-8),
                -3.0e38,
            )


def alignment_steps(cfg, schedule, smoke_steps=None, epochs=ALIGN_EPOCHS):
    """Steps of the R alignment: ALIGN_EPOCHS epochs of the schedule (START_ALIGN to START_RESIDUAL, step_budget)."""
    from fractions import Fraction

    return smoke_steps or round(Fraction(cfg.get('ALIGN_EPOCHS') or epochs) * schedule.epoch)


def progress_plan(cfg, schedule, smoke=False):
    """Steps of a run for the progress display (runtime.PROGRESS.begin): every training step (prefix, fit, alignment,
    residual stage) and the alignment length."""
    align = alignment_steps(cfg, schedule, 200 if smoke else None)
    total = schedule.end + align + int(cfg['RESIDUAL_STEPS'])
    return dict(total=total, stage_steps=dict(align=align))


def stage_records(result, stages, lab, grid):
    """Records after the calibration: stage times (prefix / fit / labels and alignment / refinement and calibration;
    the labels and alignment inside the residual stage's clock moved to their own entry) and the residual's
    view-independent shares."""
    stage_seconds = {x['name']: x.get('training_seconds', x['seconds']) for x in stages['stages']}
    stage_seconds[stages['stages'][0]['name']] -= stages['loading_seconds']  # data / checkpoint loading
    timing = result.setdefault('stage_timing', {})
    labels_alignment = timing.get('labels_and_alignment_seconds', 0.0)
    fit_seconds = stage_seconds.get('clustering_restart', 0.0)
    refinement = stage_seconds['residual_suffix'] - labels_alignment
    gauge = result.get('material_gauge', {}).get('seconds', 0.0)
    timing.update(
        prefix_seconds=result.get('prefix_training_seconds', 0.0),
        fit_seconds=fit_seconds,
        refinement_and_calibration_seconds=refinement + gauge,
        calibration_seconds=gauge,
    )
    surface = int(lab['info']['surface_voxels'])
    result['residual_share'] = residual_shares(grid, lab['rows'][:surface], lab['mass'][:surface])


def run(cfg, data, schedule, checkpoint, out, result, smoke=False, diagnose=False):
    """Fit -> alignment -> residual refinement -> calibration -> labels.npz, final.npz, cameras.npz and overview.png
    into out. checkpoint: the prefix grid. smoke: 200 alignment steps. diagnose: also the stage overviews and the
    label image."""
    import torch

    from igrid.config import training_args
    from igrid.data import Inputs, cached_rgb, test_dataset
    from igrid.model import SparseGrid
    from igrid.train import materials as el
    from igrid.train.trainer import decompose

    args = training_args(cfg)
    # ALPHA_MASK: the same training alpha as the prefix, only for the random-background target (igrid.train.pipeline.alpha_mask).
    from igrid.data import cached_alpha

    inputs = Inputs(
        cached_rgb(data, args.scale),
        alpha_folder=cached_alpha(data, args.scale) if cfg.get('BACKGROUND_TRAIN') == 'gt_random' else None,
    )
    prior = AlignPrior(cfg, schedule, inputs, log, smoke_steps=200 if smoke else None)
    from igrid.render import overview_grid

    if diagnose:
        prior.overview_hook = lambda grid, name: overview_grid(grid, data, cfg, Path(data), out / RUN_IMAGES[name])
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    grid, stages = decompose(
        args,
        schedule,
        inputs,
        prior,
        log,
        buffer_prior=None,
        cluster_checkpoint=checkpoint,
        joint_suffix=True,
    )
    del checkpoint
    # Training time excludes data loading (and, for the prefix, its overview); the calibration is added below.
    result['post_prefix_wall_seconds'] = time.perf_counter() - tick
    result['post_prefix_training_seconds'] = result['post_prefix_wall_seconds'] - stages['loading_seconds']
    result['training_seconds'] = result.get('prefix_training_seconds', 0.0) + result['post_prefix_training_seconds']
    result['decomposition'] = stages | dict(events=prior.events, refreshes=prior.refreshes)
    result['alignment_record'] = prior.alignment
    result['stage_timing'] = dict(getattr(prior, 'timing', {}))
    lab, level = prior.lab, prior.level
    el.summarize(lab, result.setdefault('labels', {}))
    result['training_peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
    result['calibration'] = dict(K=1.0)
    result['material_gauge'] = calibrate(grid, lab['rows'].cpu().numpy(), np.asarray(lab['material'][level]), log)
    for key in ('post_prefix_training_seconds', 'training_seconds'):  # calibration counts as training
        result[key] += result['material_gauge']['seconds']
    stage_records(result, stages, lab, grid)
    el.save_labels(lab, out / 'labels.npz', grid)
    grid.save(str(out / 'final.npz'))
    result['model'] = dict(
        final_npz_bytes=os.path.getsize(out / 'final.npz'),
        voxels=int(grid.capacity),
        links_shape=list(grid.links.shape),
    )
    prior.release()
    del grid, prior
    gc.collect()
    torch.cuda.empty_cache()
    from igrid.render import overview, write_cameras

    result['overview'] = overview(out / 'final.npz', data, cfg, Path(data), out / RUN_IMAGES['final'])
    test = test_dataset(data, cfg['SCALE'])
    write_cameras(out, test, llff=False)  # cameras.npz: the editor needs no dataset
    if diagnose:
        grid = SparseGrid.load(str(out / 'final.npz'), device='cuda')
        grid.requires_grad_(False)
        eval_mode(grid)
        labels_output(grid, test, lab, out)
        del grid
    result['peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
    del inputs
