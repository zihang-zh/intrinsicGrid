"""Test-view evaluation: export the test-view predictions of a run (export, export_prefix) and score them against the
ground truth (evaluate: RGB PSNR / SSIM / LPIPS on every test view; reflectance raw, with one shared scale (Scalar)
and with one scale per channel (Corr.), the scales fitted on 20 held-out views and every reflectance score on the other
180; Ship water excluded). brightness_rule scores the raw reflectance after the shared brightness rule (Rule).
Ground-truth alpha and albedo are read only here, never by training."""

from pathlib import Path
import numpy as np
from PIL import Image
import json
import math
import time
import contextlib


def water_paths(albedo_paths):
    """An optional mask set must cover every evaluation view."""
    if albedo_paths is None:
        return None
    paths = [Path(p).with_name('water_mask.png') for p in albedo_paths]
    present = [p.is_file() for p in paths]
    if not any(present):
        return None
    if not all(present):
        raise FileNotFoundError(f'Incomplete water masks: {next(p for p, ok in zip(paths, present) if not ok)}')
    return paths


def exclude_water(path, gt, foreground, source_size):
    """Exclude any water coverage, including antialiased boundary pixels.

    Float BOX downsampling preserves any covered source pixel; BILINEAR
    upsampling conservatively covers interpolated boundaries. No erosion.
    Both albedo targets and predictions use white on the excluded support.
    """
    with Image.open(path) as image:
        if image.mode != 'L' or image.size != source_size:
            raise ValueError(f'Expected grayscale water mask matching GT dimensions: {path}')
        covered = np.asarray(image) > 0
    h, w = foreground.shape
    support = Image.fromarray(covered.astype(np.float32))
    method = Image.Resampling.BOX if w <= source_size[0] and h <= source_size[1] else Image.Resampling.BILINEAR
    water = np.asarray(support.resize((w, h), method)) > 0
    valid = foreground & ~water
    if not valid.any():
        raise ValueError(f'No non-water foreground remains: {path}')
    target = gt.copy()
    target[water] = 1.0
    counts = dict(
        total_pixels=int(w * h),
        water_pixels=int(water.sum()),
        original_foreground_pixels=int(foreground.sum()),
        excluded_foreground_pixels=int((foreground & water).sum()),
        valid_foreground_pixels=int(valid.sum()),
    )
    return target, valid, counts


PROTOCOL = 'protocol_v2'
CALIBRATION_VIEWS = tuple(range(0, 200, 10))  # held out: fit the corrected-albedo scale, not scored for it
CORRECTION_ALPHA = 0.9  # NeRFactor (nerfactor/test.py: compute_rgb_scales): fit on GT alpha > 0.9
DATASETS = ('nerf_synthetic', 's4r', 'llff', 'real_object')  # real_object: own captures (RGB only)


def srgb_encode(x):
    """Standard sRGB transfer (IEC 61966-2-1) on clipped linear values; works for numpy and torch."""
    import torch

    if isinstance(x, torch.Tensor):
        x = x.clamp(0.0, 1.0)
        return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-12) ** (1 / 2.4) - 0.055)
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-12) ** (1 / 2.4) - 0.055).astype(np.float32)


def srgb_decode(x):
    x = np.clip(np.asarray(x, np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Ground truth


def test_views(dataset, data_path):
    """RGB test images (display sRGB, white composite for synthetic data) as the training pipelines see them."""
    data_path = Path(data_path)
    if dataset == 'llff':
        from igrid.data import LLFFInputs

        test = LLFFInputs(data_path, '0.25').test_views()
    else:
        from igrid.data import test_dataset  # decoded once per process (also used by the training overviews)

        test = test_dataset(data_path, 1.0)
    return test


def albedo_gt(path, shape):
    """GT albedo (linear, white composite with its own alpha), GT RGB alpha (float) and its >0 foreground mask."""
    from PIL import Image

    path = Path(path)
    h, w = shape
    s4r = path.name.endswith('_albedo.png')
    rgb_path = (
        path.with_name(path.name.removesuffix('_albedo.png') + '_rgba.png') if s4r else path.with_name('rgba.png')
    )
    with Image.open(path) as image:
        if image.mode != 'RGBA':
            raise ValueError(f'Expected RGBA GT albedo: {path}')
        rgba = (
            np.asarray(
                image.resize((w, h), Image.Resampling.LANCZOS) if image.size != (w, h) else image, dtype=np.float32
            )
            / 255.0
        )
    with Image.open(rgb_path) as image:
        if image.mode != 'RGBA':
            raise ValueError(f'Expected RGBA test image: {rgb_path}')
        alpha = (
            np.asarray(
                image.resize((w, h), Image.Resampling.LANCZOS) if image.size != (w, h) else image, dtype=np.float32
            )[..., 3]
            / 255.0
        )
    color = rgba[..., :3] ** np.float32(2.2) if s4r else rgba[..., :3]
    gt = color * rgba[..., 3:4] + 1.0 - rgba[..., 3:4]
    return np.clip(gt, 0.0, 1.0), np.clip(alpha, 0.0, 1.0), alpha > 0


def albedo_paths(data_path):
    meta = json.loads((Path(data_path) / 'transforms_test.json').read_text())
    paths = []
    for frame in meta['frames']:
        stem = Path(data_path) / frame['file_path']
        s4r = stem.with_name(stem.name + '_albedo.png')
        paths.append(s4r if s4r.is_file() else stem.parent / 'albedo.png')
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing GT albedo, e.g. {missing[0]}')
    return paths


# ---------------------------------------------------------------------------------------------------------------------
# Scoring


class Quality:
    """SSIM (repository Gaussian implementation) and LPIPS-VGG/Alex, full image or GT-foreground averaged."""

    def __init__(self, device='cuda'):
        import lpips

        self.device = device
        import warnings

        with warnings.catch_warnings():  # torchvision's deprecation notes about the pretrained weights of LPIPS
            warnings.simplefilter('ignore', UserWarning)
            self.vgg = lpips.LPIPS(net='vgg', version='0.1', verbose=False).eval().to(device).requires_grad_(False)
            self.alex = lpips.LPIPS(net='alex', version='0.1', verbose=False).eval().to(device).requires_grad_(False)

    def _t(self, x):
        import torch

        if not isinstance(x, torch.Tensor):
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).float().clamp(0, 1)

    def full(self, prediction, target):
        import torch
        from igrid.data import compute_ssim

        with torch.no_grad():
            p, g = self._t(prediction), self._t(target)
            pi, gi = p.permute(2, 0, 1)[None], g.permute(2, 0, 1)[None]
            return dict(
                ssim=float(compute_ssim(g, p)),
                lpips=float(self.vgg(gi, pi, normalize=True)),
                lpips_alex=float(self.alex(gi, pi, normalize=True)),
            )

    def foreground(self, prediction, target, mask):
        import torch
        import torch.nn.functional as F
        from igrid.data import compute_ssim

        with torch.no_grad():
            m = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
            p = torch.where(m[..., None], self._t(prediction), 1.0)
            g = torch.where(m[..., None], self._t(target), 1.0)
            weights = m[None, None].float()
            ssim = (compute_ssim(g, p, return_map=True).mean(1, keepdim=True) * weights).sum() / weights.sum()
            result = dict(ssim=float(ssim))
            pi, gi = p.permute(2, 0, 1)[None], g.permute(2, 0, 1)[None]
            for name, net in (('lpips', self.vgg), ('lpips_alex', self.alex)):
                spatial = net.spatial
                try:
                    net.spatial = True
                    distance = net(gi, pi, normalize=True)
                finally:
                    net.spatial = spatial
                w = F.interpolate(weights, size=distance.shape[-2:], mode='area')
                result[name] = float((distance * w).sum() / w.sum())
            return result


def psnr(mse):
    return -10 * math.log10(max(float(mse), 1e-30))


# Test-view predictions of an export kept in memory (export_grid with files=False), keyed by (resolved run folder,
# prefix) -> (meta, {view: arrays}); evaluate() of the same run and prefix scores them instead of reading
# <prefix>protocol_v2/pred/ and drops them. The arrays are the ones the files would hold (float32), so the scores are
# identical.
MEMORY = {}
# Decoded ground truth per (dataset, data folder), shared by the scorings of one process (final and prefix model of a
# training run): the test RGB (test_views) and, on demand, the GT albedo of every view (albedo_truth).
TRUTH = {}
# LPIPS networks, loaded once per process.
QUALITY = []


def memory_key(run, prefix=''):
    return str(Path(run).resolve()), prefix


def decode_threads():
    import os

    return max(1, min(16, len(os.sched_getaffinity(0))))


def parallel_map(fn, items):
    """fn over items in a thread pool (image decoding releases the GIL), results in input order."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=decode_threads()) as pool:
        return list(pool.map(fn, items))


def quality():
    if not QUALITY:
        QUALITY.append(Quality())
    return QUALITY[0]


def truth(dataset, data_path):
    key = (dataset, str(Path(data_path).resolve()))
    if key not in TRUTH:
        TRUTH[key] = dict(test=test_views(dataset, data_path))
    return TRUTH[key]


def check_prediction(item, view, shape):
    for key in ('rgb', 'albedo'):
        if key in item and item[key].shape != tuple(shape) + (3,):
            raise ValueError(f'{key} of view {view} has shape {item[key].shape}, expected {tuple(shape) + (3,)}')
        if key in item and not np.isfinite(item[key]).all():
            raise ValueError(f'Non-finite {key} at view {view}')
    return item


def read_prediction(folder, view, shape):
    """One predicted view: from a dict view -> arrays (in-memory export) or from <folder>/<view>.npz (NumPy float32)."""
    if isinstance(folder, dict):
        return check_prediction(folder[view], view, shape)
    with np.load(folder / f'{view:03d}.npz') as z:
        item = {k: np.asarray(z[k], np.float32) for k in z.files}
    return check_prediction(item, view, shape)


def cuda_prediction(folder, view, shape):
    """read_prediction as float32 CUDA tensors (shape and finiteness checked on the GPU)."""
    import torch

    if isinstance(folder, dict):
        item = folder[view]
    else:
        with np.load(folder / f'{view:03d}.npz') as z:
            item = {k: np.asarray(z[k], np.float32) for k in z.files}
    out = {}
    for key, value in item.items():
        value = torch.as_tensor(value, device='cuda').float()
        if key in ('rgb', 'albedo'):
            if tuple(value.shape) != tuple(shape) + (3,):
                raise ValueError(f'{key} of view {view} has shape {tuple(value.shape)}, expected {tuple(shape) + (3,)}')
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f'Non-finite {key} at view {view}')
        out[key] = value
    return out


def prediction_folder(run, prefix=''):
    """<run>/<prefix>protocol_v2/ (written with --keep-predictions)."""
    return Path(run) / f'{prefix}{PROTOCOL}'


def read_protocol(run, prefix=''):
    """{'metrics', 'details'} of the final (prefix='') or prefix ('prefix_') test scores of a run (the 'protocol'
    section of its metrics.json); None when the run has none."""
    record = Path(run) / 'metrics.json'
    if not record.is_file():
        return None
    return json.loads(record.read_text()).get('protocol', {}).get('prefix' if prefix else 'final')


def evaluate(run, prefix='', keep_predictions=True):
    """Score the final (prefix='') or prefix ('prefix_') test-view predictions of a run: the export kept in memory by
    this process (MEMORY), else <run>/<prefix>protocol_v2/ (meta.json + pred/). The scores go to the 'protocol'
    section ('final' / 'prefix') of <run>/metrics.json."""
    import torch

    run = Path(run)
    memory = MEMORY.pop(memory_key(run, prefix), None)
    folder = prediction_folder(run, prefix)
    if memory is not None:
        meta, predictions = memory
    else:
        meta = json.loads((folder / 'meta.json').read_text())
    dataset, data_path = meta['dataset'], Path(meta['data_path'])
    if dataset not in DATASETS:
        raise ValueError(f'Unknown dataset {dataset}')
    started = time.perf_counter()
    test = truth(dataset, data_path)['test']
    count = len(test.c2w)
    shape = tuple(int(v) for v in test.get_image_size(0))
    if (meta['height'], meta['width']) != shape:
        raise ValueError(f'Prediction size {(meta["height"], meta["width"])} differs from the test images {shape}')
    if memory is not None:
        if len(predictions) != count:
            raise ValueError(f'Expected {count} predicted views in memory, found {len(predictions)}')
    else:
        files = sorted((folder / 'pred').glob('*.npz'))
        if len(files) != count:
            raise ValueError(f'Expected {count} predicted views, found {len(files)}')
        predictions = folder / 'pred'
    q = quality()
    rgb_views, has_albedo = [], None
    with torch.no_grad():
        for view in range(count):
            item = cuda_prediction(predictions, view, shape)
            gt = test.gt[view].to('cuda', torch.float32)
            pred = item['rgb'].clamp(0.0, 1.0)
            rgb_views.append(dict(view=view, psnr=psnr((pred - gt).square().mean()), **q.full(pred, gt)))
            has_albedo = 'albedo' in item if has_albedo is None else has_albedo
    rgb = {k: float(np.mean([v[k] for v in rgb_views])) for k in ('psnr', 'ssim', 'lpips', 'lpips_alex')}
    metrics = dict(
        protocol=PROTOCOL,
        method=meta['method'],
        dataset=dataset,
        scene=meta['scene'],
        views=count,
        width=shape[1],
        height=shape[0],
        **{f'test_rgb_{k}': v for k, v in rgb.items()},
    )
    details = dict(
        meta=meta,
        rgb=dict(per_view=rgb_views),
    )
    if dataset == 'real_object':
        details['albedo'] = dict(
            unavailable='own capture without GT albedo; the RGB target is the white composite '
            'with the predicted (SAM 2) alpha'
        )
    elif dataset != 'llff' and has_albedo:
        details['albedo'] = albedo_metrics(predictions, dataset, data_path, count, shape, q)
        details['albedo']['data_path'] = str(data_path)
        metrics.update(details['albedo']['summary'])
    elif dataset != 'llff':
        details['albedo'] = dict(unavailable='method exported no albedo')
    train, render = meta.get('training_seconds'), meta.get('render_seconds_per_image')
    metrics.update(
        training_seconds=train, render_seconds_per_image=render, render_fps=(1.0 / render if render else None)
    )
    details['evaluation_seconds'] = time.perf_counter() - started
    details['prediction_folder'] = None if memory is not None else str(folder.resolve())
    details['predictions'] = 'in memory (not written)' if memory is not None else 'files'
    from igrid.config import update_record

    update_record(run, protocol={'prefix' if prefix else 'final': dict(metrics=metrics, details=details)})
    if memory is None and not keep_predictions:  # the run's own export files: scored, not kept
        import shutil

        shutil.rmtree(folder / 'pred')
    return metrics


def albedo_truth(dataset, data_path, count, shape):
    """GT albedo of every test view (albedo_gt; Ship water excluded), decoded once per process in a thread pool:
    per view (white-composite GT albedo, GT RGB alpha, foreground mask, water record or None)."""
    entry = truth(dataset, data_path)
    if 'albedo' not in entry:
        paths = albedo_paths(data_path)
        waters = water_paths(paths)

        def one(view):
            gt, alpha, mask = albedo_gt(paths[view], shape)
            record = None
            if waters is not None:
                with Image.open(paths[view]) as image:
                    size = image.size
                gt, mask, record = exclude_water(waters[view], gt, mask, size)
            return gt, alpha, mask, record

        entry['albedo'] = dict(views=parallel_map(one, range(count)), water=waters is not None)
    return entry['albedo']


def albedo_metrics(folder, dataset, data_path, count, shape, quality):
    """folder: the prediction files (<export>/pred) or a dict view -> arrays (in-memory export). Pixel operations on the
    GPU (float32 as the NumPy version; error sums of the correction scale in float64)."""
    import torch

    gts = albedo_truth(dataset, data_path, count, shape)
    water = gts['water']

    def cuda(view):
        gt, alpha, mask, record = gts['views'][view]
        return (
            torch.as_tensor(gt, device='cuda'),
            torch.as_tensor(alpha, device='cuda'),
            torch.as_tensor(mask, device='cuda'),
            record,
        )

    with torch.no_grad():
        # Pass 1: NeRFactor per-channel linear least-squares scale from the held-out calibration views (GT alpha > 0.9,
        # water excluded; supplementary metric only).
        gp = torch.zeros(3, device='cuda', dtype=torch.float64)
        pp = torch.zeros(3, device='cuda', dtype=torch.float64)
        for view in CALIBRATION_VIEWS:
            if view >= count:
                continue
            gt, alpha, mask, _ = cuda(view)
            pred = cuda_prediction(folder, view, shape)['albedo'].clamp_min(0.0)
            white = (pred * alpha[..., None] + 1.0 - alpha[..., None]).clamp(0.0, 1.0)
            fit = mask & (alpha > CORRECTION_ALPHA)
            g, q = gt[fit].double(), white[fit].double()
            gp, pp = gp + (g * q).sum(0), pp + (q * q).sum(0)
        gp, pp = gp.cpu().numpy(), pp.cpu().numpy()
        if not (pp > 0).all():
            raise ValueError('No GT alpha > 0.9 calibration pixels for the albedo correction')
        scale = (gp / pp).astype(np.float32)
        scale_t = torch.as_tensor(scale, device='cuda')
        # Scalar: one scale for the three channels (linear least squares on the same pixels of the same views)
        scalar = np.float32(gp.sum() / pp.sum())
        views = []
        for view in range(count):
            if view in CALIBRATION_VIEWS:
                # every reflectance score (raw, corrected, scalar-corrected) on the views not used for any correction
                # fit (180 of 200); RGB keeps every test view
                continue
            gt, alpha, mask, water_record = cuda(view)
            record = dict(view=view)
            if water:
                record['water'] = water_record
            pred = cuda_prediction(folder, view, shape)['albedo'].clamp_min(0.0)
            target = srgb_encode(gt)
            for prefix, value in (('', pred), ('corrected_', pred * scale_t), ('scalar_corrected_', pred * scalar)):
                white = srgb_encode(value * alpha[..., None] + 1.0 - alpha[..., None])
                if water:
                    white = torch.where(((alpha > 0) & ~mask)[..., None], 1.0, white)
                error = (white - target).square()
                record[prefix + 'white_background'] = dict(psnr=psnr(error.mean()), **quality.full(white, target))
                record[prefix + 'foreground'] = dict(
                    psnr=psnr(error[mask].mean()), **quality.foreground(white, target, mask)
                )
            views.append(record)
    keys = (
        'white_background',
        'foreground',
        'corrected_white_background',
        'corrected_foreground',
        'scalar_corrected_white_background',
        'scalar_corrected_foreground',
    )
    summary = {
        f'test_albedo_{m}_{k}': float(np.mean([v[k][m] for v in views if k in v]))
        for k in keys
        for m in ('psnr', 'ssim', 'lpips', 'lpips_alex')
    }
    return dict(
        summary=summary,
        scale_linear=scale.tolist(),
        scalar_linear=float(scalar),
        calibration_views=list(CALIBRATION_VIEWS),
        scored_views=len(views),
        correction=dict(
            method='nerfactor_per_channel_least_squares',
            alpha_threshold=CORRECTION_ALPHA,
            fit_views=list(CALIBRATION_VIEWS),
            scored_views=sum('corrected_white_background' in v for v in views),
        ),
        water_excluded=water,
        per_view=views,
        protocol=(
            'GT linear (NeRF-synthetic PNG values linear; Synthetic4Relight PNG gamma 2.2), prediction '
            'linear; white composite with the GT RGB alpha (GT albedo with its own alpha); standard sRGB '
            'encoding; foreground = GT alpha > 0 (water excluded); corrected = NeRFactor per-channel '
            'linear least squares on GT alpha > 0.9 pixels of the held-out calibration views; scalar-corrected = '
            'one least-squares scale for all channels on the same pixels; every albedo score (raw, corrected, '
            'scalar-corrected) on the views other than the calibration views'
        ),
    )


def srgb_decode_extended(x):
    """Standard sRGB decode; values above 1 follow the same power law (our R may exceed 1). NumPy or torch."""
    import torch

    if isinstance(x, torch.Tensor):
        x = x.float().clamp_min(0.0)
        return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    x = np.maximum(np.asarray(x, np.float32), 0.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def dataset_of(document):
    name = document.get('dataset') or document['details']['dataset']
    if name.startswith('llff_'):
        return 'llff', name.removeprefix('llff_')
    if name.startswith('s4r_'):
        return 's4r', name.removeprefix('s4r_')
    if name.startswith('real_'):  # own object captures (igrid.train.pipeline --data)
        return 'real_object', name.removeprefix('real_')
    return 'nerf_synthetic', name.removesuffix('_city')


@contextlib.contextmanager
def renderer(grid, background):
    """Evaluation renderer settings (as el.eval_mode, with the dataset background) on a model that is still training;
    the training settings are restored afterwards (also on exceptions)."""
    import torch

    names = ('step_size', 'stop_thresh', 'near_clip', 'background_brightness')
    old, stop = {n: getattr(grid.opt, n) for n in names}, grid.stop_thresh
    try:
        grid.opt.step_size = 0.5
        grid.opt.stop_thresh = grid.stop_thresh = 1e-7
        grid.opt.near_clip = 0.0
        grid.opt.background_brightness = background
        with torch.no_grad():
            yield
    finally:
        for name, value in old.items():
            setattr(grid.opt, name, value)
        grid.stop_thresh = stop


def export_grid(grid, run, dataset, scene, data_path, prefix='', files=False, **meta):
    """Render every test view of an in-memory model at the protocol resolution. files=False: the predictions and the
    export record (meta) stay in MEMORY for evaluate() in the same process, nothing is written; files=True:
    <run>/<prefix>protocol_v2/meta.json and pred/. meta: training_seconds, checkpoint, training_resolution, notes."""
    import torch
    from igrid.data import camera
    from igrid.render import components

    test = truth(dataset, data_path)['test']
    out = Path(run) / f'{prefix}{PROTOCOL}' / 'pred'
    if files:
        out.mkdir(parents=True, exist_ok=True)
    kept = {}
    times = []
    with torch.no_grad():
        for view in range(len(test.c2w)):
            cam = camera(test, view)
            if view < 3:  # warm-up (not timed)
                components(grid, cam)
            torch.cuda.synchronize()
            start = time.perf_counter()
            rgb, r, s, re, a = components(grid, cam)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            item = dict(
                rgb=rgb.float().cpu().numpy(),
                albedo=srgb_decode_extended(r).cpu().numpy(),
                opacity=a[..., 0].float().cpu().numpy(),
            )
            if files:
                np.savez(out / f'{view:03d}.npz', **item)
            else:
                kept[view] = item
    h, w = test.get_image_size(0)
    meta = (
        dict(
            method='ours',
            dataset=dataset,
            scene=scene,
            data_path=str(data_path),
            width=int(w),
            height=int(h),
            views=len(times),
            render_seconds_per_image=float(np.mean(times)),
        )
        | meta
    )
    if files:
        (out.parent / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    else:
        MEMORY[memory_key(run, prefix)] = (meta, kept)
    return meta


def export_prefix(grid, run, dataset, scene, data_path, background, training_seconds, files=False):
    """Test views of the prefix model (before the fit, no calibration), scored into metrics.json (protocol.prefix); in
    memory unless files=True (<run>/prefix_protocol_v2/)."""
    with renderer(grid, background):
        return export_grid(
            grid,
            run,
            dataset,
            scene,
            data_path,
            prefix='prefix_',
            files=files,
            checkpoint=None,
            training_seconds=training_seconds,
            notes='prefix model (no calibration); albedo = R/opacity '
            'decoded from the sRGB working space (standard curve); rgb as rendered',
        )


def export_prefix_file(run, files=False, data=None):
    """Load <run>/prefix.npz (train.py --diagnose) and export its test views as the prefix model."""
    import torch
    from igrid.model import SparseGrid
    from igrid.train.pipeline import run_settings

    run = Path(run)
    settings = run_settings(run, data)
    grid = SparseGrid.load(str(run / 'prefix.npz'), device='cuda')
    grid.requires_grad_(False)
    background = float(settings['cfg']['BACKGROUND_BRIGHTNESS']) if settings['dataset'] == 'llff' else 1.0
    seconds = settings['details'].get('prefix_training_seconds')
    meta = export_prefix(
        grid, run, settings['dataset'], settings['scene'], settings['data_path'], background, seconds, files
    )
    del grid
    torch.cuda.empty_cache()
    return meta


def load_final(run, data=None):
    """The final model of a run in evaluation mode, with its run settings (igrid.train.pipeline.run_settings)."""
    from igrid.model import SparseGrid
    from igrid.train import materials as el
    from igrid.train.pipeline import run_settings

    settings = run_settings(Path(run), data)
    grid = SparseGrid.load(str(Path(run) / 'final.npz'), device='cuda')
    grid.requires_grad_(False)
    el.eval_mode(grid)
    if settings['dataset'] == 'llff':
        grid.opt.background_brightness = float(settings['cfg']['BACKGROUND_BRIGHTNESS'])
    return grid, settings


def export(run, files=False, data=None):
    """Load <run>/final.npz and export its test views (predictions in memory unless files=True). data: dataset scene
    folder replacing the recorded one (released weights without metrics.json: igrid.train.pipeline.run_settings)."""
    import torch

    run = Path(run)
    grid, settings = load_final(run, data)
    details, dataset, scene = settings['details'], settings['dataset'], settings['scene']
    record = run / 'metrics.json'
    metrics = json.loads(record.read_text()).get('metrics', {}) if record.is_file() else {}
    meta = export_grid(
        grid,
        run,
        dataset,
        scene,
        settings['data_path'],
        files=files,
        checkpoint=str(run / 'final.npz'),
        training_seconds=metrics.get('training_seconds'),
        training_resolution=details.get('images'),
        notes='albedo = R/opacity decoded from the sRGB working space (standard curve); material-level '
        'gauge already applied in final.npz (no GT); rgb as rendered (white background for '
        'synthetic, BACKGROUND_BRIGHTNESS for LLFF)',
    )
    del grid
    torch.cuda.empty_cache()
    return meta


# --- shared brightness rule (Rule column of Table I) ---

RULE_QUANTILE = 0.75
RULE_ALPHA = 0.9
RULE_DARK = 1.0 / 255.0


def to_uint8(x):
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


class QuantizedAlbedo(dict):
    """{view: {'albedo': linear reflectance}} read lazily from 8-bit white composites, scaled by k in sRGB; a dict
    subclass so that albedo_metrics treats it as an in-memory export."""

    def __init__(self, albedo_png, alphas, k=1.0):
        super().__init__()
        self.png, self.alphas, self.k = albedo_png, alphas, float(k)

    def __len__(self):
        return len(self.png)

    def __getitem__(self, view):
        alpha = self.alphas[view][..., None]
        weighted = srgb_decode(self.png[view].astype(np.float32) / 255.0) - 1.0 + alpha  # a * alpha
        a = np.where(alpha > 0, np.clip(weighted, 0.0, None) / np.maximum(alpha, 1e-8), 0.0).astype(np.float32)
        if self.k != 1.0:
            a = srgb_decode(np.clip(self.k * srgb_encode(a), 0.0, None)).astype(np.float32)
        return dict(albedo=a)


def rule_scale(albedo_png, rgb, alphas, masks):
    """k = Q_0.75 of the pixel shading S_p = mean_c C / mean_c R over the foreground pixels (GT alpha > 0.9, R mean
    above 1/255) of every test view; returns (k, pixel count)."""
    samples = []
    for view in range(len(albedo_png)):
        alpha = alphas[view]
        omega = masks[view] & (alpha > RULE_ALPHA)
        weighted = srgb_decode(albedo_png[view][omega].astype(np.float32) / 255.0) - 1.0 + alpha[omega][:, None]
        a = srgb_encode(np.clip(weighted, 0.0, None) / alpha[omega][:, None]).mean(-1)
        c = rgb[view][omega].astype(np.float32).mean(-1) / 255.0
        keep = a > RULE_DARK
        samples.append((c[keep] / a[keep]).astype(np.float32))
    samples = np.concatenate(samples)
    return float(np.quantile(samples, RULE_QUANTILE)), int(samples.size)


def brightness_rule(run, data=None):
    """Score the raw reflectance of the final model after the shared brightness rule: the 8-bit white composites of
    reflectance and RGB (as exported for every method) give k = rule_scale, and the reflectance scaled by k in sRGB is
    scored as the raw reflectance. Written to the 'rule' entry of the protocol section of <run>/metrics.json."""
    import torch

    from igrid.config import update_record
    from igrid.data import camera
    from igrid.render import components

    grid, settings = load_final(run, data)
    dataset, data_path = settings['dataset'], settings['data_path']
    if dataset not in ('nerf_synthetic', 's4r'):
        raise ValueError('the brightness rule needs reference albedo (NeRF-Synthetic, Synthetic4Relight)')
    test = truth(dataset, data_path)['test']
    count = len(test.c2w)
    shape = tuple(int(v) for v in test.get_image_size(0))
    views = albedo_truth(dataset, data_path, count, shape)['views']
    alphas, masks = [v[1] for v in views], [v[2] for v in views]
    albedo, rgb = [], []
    with torch.no_grad():
        for view in range(count):
            c, r, _, _, _ = components(grid, camera(test, view))
            a = np.clip(srgb_decode_extended(r).cpu().numpy(), 0.0, None)
            alpha = alphas[view][..., None]
            albedo.append(to_uint8(srgb_encode(a * alpha + 1.0 - alpha)))
            rgb.append(to_uint8(c.float().cpu().numpy()))
    del grid
    torch.cuda.empty_cache()
    k, pixels = rule_scale(albedo, rgb, alphas, masks)
    result = albedo_metrics(QuantizedAlbedo(albedo, alphas, k), dataset, data_path, count, shape, quality())
    document = dict(metrics=result['summary'], k=k, pixels=pixels)
    update_record(run, protocol=dict(rule=document))
    return document
