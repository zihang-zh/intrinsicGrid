"""Editor session: the run bundle (final.npz, labels and cameras written once per run), the editable model on the GPU,
voxel picking and selections, and the edit operations (recolour, image mapping, shading, density, correction).

    python -m igrid.edit.session RUN  # build the editor bundle of a run (outputs/editor_bundles/)
"""

import argparse
import contextlib
import io
import re
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from igrid.edit import image as P
from igrid.paths import ROOT

# --- run bundle ---

BUNDLES = ROOT / 'outputs/editor_bundles'
BUNDLE_VERSION = 1
BUNDLE_FIELDS = ('density', 'albedo', 'shading', 'residual')
BUNDLE_CAMERAS = ('test_c2w', 'test_intrinsics', 'test_size', 'path_c2w', 'ndc_coeffs', 'up')
DROP = ('obs_', 'observed_')  # training-only caches and their metadata


def checkpoint_path(run, checkpoint=None):
    """The checkpoint to edit: <run>/final.npz by default; a relative `checkpoint` is looked up in the run folder first,
    then in the current folder."""
    run = Path(run).resolve()
    if not checkpoint:
        return run / 'final.npz'
    path = Path(checkpoint).expanduser()
    if not path.is_absolute():
        path = run / path if (run / path).is_file() else Path.cwd() / path
    return path.resolve()


def checkpoint_tag(run, checkpoint):
    """Name of a checkpoint other than <run>/final.npz in bundle and session folders (None for final.npz)."""
    run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
    if checkpoint == run / 'final.npz':
        return None
    try:
        name = str(checkpoint.relative_to(run).with_suffix('')).replace('/', '_')
    except ValueError:
        name = f'{checkpoint.parent.name}_{checkpoint.stem}'
    return re.sub(r'[^\w.-]', '_', name)


def flat_name(folder):
    """One folder name for a path: relative to the repository when inside it, '/' replaced by '_'."""
    folder = Path(folder).resolve()
    try:
        folder = folder.relative_to(ROOT)
    except ValueError:
        pass
    return re.sub(r'[^\w.@-]', '_', str(folder).strip('/'))


def bundle_dir(run, checkpoint=None):
    """outputs/editor_bundles/<run path flattened> (a cache), plus @<checkpoint name> for another checkpoint than
    final.npz."""
    run = Path(run).resolve()
    tag = checkpoint_tag(run, checkpoint_path(run, checkpoint))
    return BUNDLES / (flat_name(run) + (f'@{tag}' if tag else ''))


def read_run(run, data=None, checkpoint=None):
    """Run record: configuration, data path (`data`, else the one recorded in metrics.json), K (metrics.json
    details.calibration; 1 when absent), the camera record
    (<run>/cameras.npz, None when absent), whether the scene is LLFF (NDC), the checkpoint to edit (`checkpoint`,
    default final.npz) and the labels (<run>/labels.npz, None when absent). Released weights without metrics.json:
    igrid.train.pipeline.run_settings."""
    from igrid.render import read_cameras
    from igrid.train.pipeline import run_settings

    run = Path(run).resolve()
    ckpt = checkpoint_path(run, checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    settings = run_settings(run, data)
    data_path, K = settings['data_path'], settings['K']
    cameras = read_cameras(run)
    return dict(
        run=run,
        dataset=settings['dataset'],
        scene=settings['scene'],
        checkpoint=ckpt,
        tag=checkpoint_tag(run, ckpt),
        labels=run / 'labels.npz' if (run / 'labels.npz').is_file() else None,
        cfg=settings['cfg'],
        data_path=data_path,
        K=K,
        cameras=cameras,
        llff=bool(cameras['llff']) if cameras is not None else (data_path / 'poses_bounds.npy').is_file(),
    )


def _test_views(record):
    if record['llff']:
        from igrid.data import LLFFInputs

        return LLFFInputs(record['data_path'], record['cfg']['SCALE']).test_views()
    from igrid.data import test_dataset

    return test_dataset(record['data_path'], record['cfg']['SCALE'])


def dataset_cameras(record):
    """Camera record computed from the run's dataset (record['data_path']); an error naming the --data option when
    the dataset is not on this machine."""
    from igrid.render import CAMERAS_FILE, camera_record

    if not record['data_path'].is_dir():
        raise FileNotFoundError(
            f"{record['run']} has no {CAMERAS_FILE} and its dataset {record['data_path']} is not on this machine; "
            f"write the camera record from a copy of the dataset: "
            f"python -m igrid.edit.session {record['run']} --cameras --data <dataset scene folder>"
        )
    return camera_record(_test_views(record), record['llff'])


def _cameras(record):
    """Bundle cameras (test cameras, main-video path, NDC coefficients, up) and the path description: the run's
    cameras.npz, else computed from its dataset (not written back to the run)."""
    cameras = record['cameras'] if record['cameras'] is not None else dataset_cameras(record)
    return {k: cameras[k] for k in BUNDLE_CAMERAS}, str(cameras['path_description'])


def _inherit(coords, rows):
    """Owner of every voxel: its own label position, else the nearest labelled voxel."""
    from scipy.spatial import cKDTree

    owner = np.full(len(coords), -1, np.int64)
    owner[rows] = np.arange(len(rows))
    missing = np.nonzero(owner < 0)[0]
    distance = 0.0
    if len(missing):
        d, index = cKDTree(coords[rows]).query(coords[missing], workers=8)
        owner[missing] = index
        distance = float(d.max())
    return owner.astype(np.int32), distance


MIN_LABEL_COVERAGE = 0.5  # below this share of the labelled voxels found in the checkpoint: no labels


def build(run, out=None, log=print, data=None, checkpoint=None):
    """Write the bundle of `run` (CPU); returns the bundle folder. data: dataset folder replacing the recorded one
    when the run has no cameras.npz. checkpoint: another checkpoint than <run>/final.npz; the run's labels follow it
    by voxel coordinates (labels.npz coords), the voxels without a label inherit as usual; when the run has no labels
    or fewer than MIN_LABEL_COVERAGE of them are found, the bundle has none (regions, materials and label views are
    off in the editor) and its surface is the voxels with density > 0.1 and observation weight > 0.01."""
    from igrid.render import label_colours
    from igrid.train.materials import level_name

    start = time.time()
    record = read_run(run, data, checkpoint)
    run, ckpt = record['run'], record['checkpoint']
    log('bundle: cameras' + ('' if record['cameras'] is not None else f' (from the dataset {record["data_path"]})'))
    cameras, path = _cameras(record)
    out = Path(out) if out else bundle_dir(run, ckpt)
    partial = out.with_name(out.name + '.partial')
    if partial.exists():
        import shutil

        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    log(f'bundle: reading {ckpt}')
    with np.load(ckpt) as z:
        links = z['links']
        grid_shape = [int(v) for v in links.shape]
        meta_arrays = {k: z[k] for k in z.files if z[k].ndim == 0 and not k.startswith(DROP)}
        meta_arrays.update(radius=z['radius'], center=z['center'])
        fields = {name: z[f'{name}_data'] for name in BUNDLE_FIELDS}
        has_obs = 'obs_weight_data' in z.files
        n = len(fields['albedo'])
        obs_weight = z['obs_weight_data'].reshape(-1).astype(np.float32) if has_obs else np.ones(n, np.float32)
    capacity = len(fields['albedo'])
    xyz = np.argwhere(links >= 0)
    if len(xyz) != capacity or max(links.shape) > np.iinfo(np.int16).max:
        raise ValueError('links do not match the field rows')
    coords = np.empty((capacity, 3), np.int16)
    coords[links[tuple(xyz.T)]] = xyz
    del xyz
    np.savez(partial / 'grid_meta.npz', **meta_arrays)
    np.save(partial / 'coords.npy', coords)
    for name in ('density', 'albedo', 'shading'):
        np.save(partial / f'{name}.npy', fields[name].astype(np.float32))
    np.save(partial / 'residual.npy', fields['residual'].astype(np.float16))
    np.save(partial / 'obs_weight.npy', obs_weight)
    log('bundle: labels and inherited owners')
    coverage, has_labels = 0.0, False
    if record['labels'] is not None:
        with np.load(record['labels']) as z:
            levels = [level_name(k) for k in z['levels']]
            label_coords = z['coords'].astype(np.int64) if 'coords' in z.files else None
            rows = z['rows'].astype(np.int64)
            labels = {f'{t}_{k}': z[f'{t}_{k}'].astype(np.int32) for t in ('material', 'region') for k in levels}
            surface = int(z['surface_voxels'])
        if label_coords is not None:  # the labels follow the checkpoint by voxel coordinates
            inside = (label_coords >= 0).all(1) & (label_coords < np.array(grid_shape)).all(1)
            found = np.full(len(label_coords), -1, np.int64)
            found[inside] = links[tuple(label_coords[inside].T)]
            keep = found >= 0
            coverage = float(keep.mean()) if len(keep) else 0.0
            rows, surface = found[keep], int(keep[:surface].sum())
            labels = {k: v[keep] for k, v in labels.items()}
        elif record['tag'] is None and rows.max() < capacity:  # labels of older runs (no coords): final.npz only
            coverage = 1.0
        has_labels = coverage >= MIN_LABEL_COVERAGE
        found_text = f'bundle: {100 * coverage:.1f}% of the labelled voxels found in {ckpt.name}'
        log(found_text + ('' if has_labels else ' (no labels)'))
    del links
    if not has_labels:  # surface voxels of the checkpoint, one material and region 0
        density = np.maximum(fields['density'].reshape(-1), 0)
        eligible = (density > 0.1) & ((obs_weight > 0.01) if has_obs else True)
        rows = np.flatnonzero(eligible).astype(np.int64)
        levels, surface = ['1'], len(rows)
        labels = {'material_1': np.zeros(len(rows), np.int32), 'region_1': np.zeros(len(rows), np.int32)}
    if len(rows) and (not np.array_equal(np.unique(rows), np.sort(rows)) or rows.max() >= capacity):
        raise ValueError('label rows do not match the checkpoint')
    owner, distance = _inherit(coords.astype(np.int64), rows)
    for k in levels:
        colours, _ = label_colours(labels[f'material_{k}'].astype(np.int64), coords[rows].astype(np.int64))
        labels[f'material_colours_{k}'] = colours
    np.savez(partial / 'labels.npz', rows=rows.astype(np.int32), owner=owner, **labels)
    np.savez(partial / 'cameras.npz', **cameras)
    cfg = record['cfg']
    meta = dict(
        kind='igrid_editor_bundle',
        version=BUNDLE_VERSION,
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        source_run=str(run),
        source_checkpoint=str(ckpt),
        checkpoint_tag=record['tag'],
        source_mtime=ckpt.stat().st_mtime,
        has_labels=has_labels,
        label_coverage=coverage,
        data_path=str(record['data_path']),
        dataset=record['dataset'],
        scene=record['scene'],
        seed_folder=run.parts[-1],
        K=record['K'],
        llff=record['llff'],
        capacity=capacity,
        grid_shape=grid_shape,
        levels=levels,
        align_level=level_name(cfg.get('ALIGN_BANDWIDTH') or levels[-1]) if has_labels else levels[-1],
        surface=surface,
        labelled=int(len(rows)),
        owner_max_distance_voxels=distance,
        background_brightness=float(cfg.get('BACKGROUND_BRIGHTNESS') or 1.0) if record['llff'] else 1.0,
        log_bounds=[float(meta_arrays['log_component_min']), float(meta_arrays['log_component_max'])],
        residual_storage='float16',
        test_views=int(len(cameras['test_c2w'])),
        path=path,
        path_frames=int(len(cameras['path_c2w'])),
    )
    (partial / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    if out.exists():
        import shutil

        shutil.rmtree(out)
    partial.rename(out)
    size = sum(f.stat().st_size for f in out.iterdir())
    log(f'bundle: {out} ({size / 2**30:.2f} GiB, {time.time() - start:.0f} s)')
    return out


def is_current(out, run=None, checkpoint=None):
    """The bundle exists, has the current version and is not older than its source checkpoint (when available)."""
    out = Path(out)
    try:
        meta = json.loads((out / 'meta.json').read_text())
    except (OSError, ValueError):
        return False
    if meta.get('version') != BUNDLE_VERSION:
        return False
    if run:
        source = checkpoint_path(run, checkpoint)
    else:
        source = Path(meta.get('source_checkpoint') or Path(meta['source_run']) / 'final.npz')
    return not source.is_file() or source.stat().st_mtime <= meta['source_mtime']


def ensure(run=None, bundle=None, log=print, checkpoint=None):
    """Bundle folder for a run and checkpoint (built when missing or outdated) or an explicit bundle folder."""
    if bundle:
        if not is_current(bundle):
            raise ValueError(
                f'{bundle} is not a current editor bundle (version {BUNDLE_VERSION}); rebuild it from the run'
            )
        return Path(bundle)
    out = bundle_dir(run, checkpoint)
    if not is_current(out, run, checkpoint):
        build(run, out, log, checkpoint=checkpoint)
    return out


class Bundle:
    """Loaded bundle arrays (numpy); `grid(device)` builds the CUDA render grid."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / 'meta.json').read_text())
        if self.meta.get('version') != BUNDLE_VERSION:
            raise ValueError(f'{self.path}: bundle version {self.meta.get("version")} != {BUNDLE_VERSION}')
        self.coords = np.load(self.path / 'coords.npy')
        self.fields = {name: np.load(self.path / f'{name}.npy') for name in BUNDLE_FIELDS}
        self.obs_weight = np.load(self.path / 'obs_weight.npy')
        with np.load(self.path / 'labels.npz') as z:
            self.labels = {k: z[k] for k in z.files}
        with np.load(self.path / 'cameras.npz') as z:
            self.cameras = {k: z[k] for k in z.files}
        with np.load(self.path / 'grid_meta.npz') as z:
            self.grid_meta = {k: z[k] for k in z.files}

    @property
    def levels(self):
        return list(self.meta['levels'])

    def links(self):
        links = np.full(self.meta['grid_shape'], -1, np.int32)
        links[tuple(self.coords.T.astype(np.int64))] = np.arange(len(self.coords), dtype=np.int32)
        return links

    def grid(self, device='cuda'):
        """Evaluation-mode igrid.model grid: igrid.model reads a metadata-only skeleton, then takes the bundle tensors."""
        import torch

        from igrid.model import SparseGrid

        skeleton = dict(
            self.grid_meta,
            links=np.full((1, 1, 1), -1, np.int32),
            **{f'{name}_data': value[:0].astype(np.float32) for name, value in self.fields.items()},
        )
        buffer = io.BytesIO()
        np.savez(buffer, **skeleton)
        buffer.seek(0)
        grid = SparseGrid.load(buffer, device=device, reflectance_interpolation='valid_corner')
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
        grid.density_data = torch.nn.Parameter(to(self.fields['density']))
        grid.albedo_data = torch.nn.Parameter(to(self.fields['albedo']))
        grid.shading_data = torch.nn.Parameter(to(self.fields['shading']))
        grid._replace_residual_storage_(to(self.fields['residual']), trainable=True)
        grid.enforce_component_trainability_()
        grid.links = torch.from_numpy(self.links()).to(device)
        grid.capacity = grid.shading_data.size(0)
        grid._sync_auxiliary_tensors_device()
        grid.reset_observed_chroma()
        grid.requires_grad_(False)
        grid.eval()
        grid.opt.step_size = 0.5
        grid.opt.stop_thresh = grid.stop_thresh = 1e-7
        grid.opt.near_clip = 0.0
        grid.opt.background_brightness = float(self.meta['background_brightness'])
        return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        'run',
        type=Path,
        help='finished run folder (final.npz, labels.npz; metrics.json or a released <dataset>/<scene> folder)',
    )
    parser.add_argument('--out', type=Path, help='bundle folder (default outputs/editor_bundles/<run path flattened>)')
    parser.add_argument('--force', action='store_true', help='rebuild even when the bundle is current')
    parser.add_argument(
        '--cameras',
        action='store_true',
        help='only write the camera record <run>/cameras.npz from the dataset (runs trained before it was written)',
    )
    parser.add_argument(
        '--data',
        type=Path,
        help='dataset scene folder replacing the one recorded in metrics.json (or the default one of a released run)',
    )
    parser.add_argument('--checkpoint', type=Path, help='checkpoint to edit (default <run>/final.npz)')
    o = parser.parse_args()
    if o.cameras:
        from igrid.render import write_cameras

        record = read_run(o.run, o.data)
        if not record['data_path'].is_dir():
            raise SystemExit(f'dataset not found: {record["data_path"]} (give the scene folder with --data)')
        print(f'cameras: {write_cameras(record["run"], _test_views(record), record["llff"])}')
        return
    out = o.out or bundle_dir(o.run, o.checkpoint)
    if not o.force and is_current(out, o.run, o.checkpoint):
        print(f'bundle is current: {out}')
        return
    build(o.run, out, data=o.data, checkpoint=o.checkpoint)


# --- editable model ---

EXPORTS = ROOT / 'outputs/editor'  # exported weights: outputs/editor/<session name>/ (each opens as a run)
FIELDS = ('albedo', 'shading', 'density')
EDIT_FIELDS = FIELDS + ('residual', 'labels', 'owner')  # residual: the correction; labels / owner: new_material
LOG_FIELDS = ('albedo', 'shading')
CHECKPOINT_KEYS = dict(albedo='albedo_data', shading='shading_data', density='density_data')
CORNERS = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
UNLABELLED = (0.75, 0.75, 0.75)
PICK_BATCH = 160000  # rays per renderer call in Editor.pick (40k: ~15 % slower, same memory)
VISIBLE_FILE = 'visible_v2.npy'  # Editor.rendered_voxels cache in the bundle folder (version in the name)
APPEARANCE_FILE = 'appearance_v1.npy'  # Editor.appearance cache in the bundle folder
APPEARANCE_VIEWS = 48  # cameras of the rendered appearance (test views and main-video path, evenly)


def level_key(level):
    """Label level spelling of the bundle files: 2 -> '2', 2.5 -> '2.5'."""
    return f'{float(level):g}'


class Editor:
    """Model state, layers and selection of one bundle; rendering needs `grid` (igrid.edit.session.Bundle.grid)."""

    def __init__(self, bundle, grid=None, device=None):
        self.bundle, self.meta, self.grid = bundle, bundle.meta, grid
        self.device = torch.device(device or ('cuda' if grid is not None else 'cpu'))
        dev = self.device
        self.K = float(self.meta['K'])
        self.log_min, self.log_max = map(float, self.meta['log_bounds'])
        self.llff = bool(self.meta['llff'])
        self.ndc = tuple(float(v) for v in bundle.cameras['ndc_coeffs'])
        self.coords = torch.as_tensor(bundle.coords.astype(np.int64), device=dev)
        self.capacity = len(self.coords)
        if grid is not None:
            self.links = grid.links
            self.fields = dict(
                albedo=grid.albedo_data.data, shading=grid.shading_data.data, density=grid.density_data.data
            )
        else:
            self.links = torch.as_tensor(bundle.links(), device=dev)
            self.fields = {k: torch.as_tensor(bundle.fields[k], device=dev).float() for k in FIELDS}
        self.shape = torch.tensor(self.links.shape, device=dev)
        self.original = {k: v.clone() for k, v in self.fields.items()}
        # reflectance edits make the residual of the edited voxels gray (igrid.edit.scene.GrayResidual), weighted like R
        if grid is not None:
            from igrid.edit.scene import GrayResidual

            self.gray = GrayResidual(grid)
        else:
            self.gray = None
        self.weight = torch.as_tensor(bundle.obs_weight, device=dev).double().clamp_min(0) + 1e-12
        lab = bundle.labels
        self.levels = list(bundle.levels)
        self.label_rows = torch.as_tensor(lab['rows'].astype(np.int64), device=dev)
        self.owner = torch.as_tensor(lab['owner'].astype(np.int64), device=dev)
        self.own = torch.full((self.capacity,), -1, dtype=torch.long, device=dev)
        self.own[self.label_rows] = torch.arange(len(self.label_rows), device=dev)
        self.labels = {
            kind: {k: torch.as_tensor(lab[f'{kind}_{k}'].astype(np.int64), device=dev) for k in self.levels}
            for kind in ('material', 'region')
        }
        self.material_colours = {
            k: torch.as_tensor(lab[f'material_colours_{k}'], device=dev).float() for k in self.levels
        }
        self.original_labels = {kind: {k: v.clone() for k, v in values.items()} for kind, values in self.labels.items()}
        self.original_owner = self.owner.clone()
        self.surface_rows = self.label_rows[: int(self.meta['surface'])]
        self.selected = torch.zeros(self.capacity, dtype=torch.bool, device=dev)
        self.selection_weight = None  # soft weights of an appearance selection (capacity floats), else None
        # one undo timeline for edits and selections: entries ('edit', layer) or ('selection', selected, weight) with
        # the selection before (history) or after (future) the step; a new step clears the future (linear history)
        self.history, self.future = [], []
        self.selection_mark = None  # (selected, weight) recorded as "before" by the next selection step
        self.groups = {}
        self.layers, self.redo_stack = [], []
        self.version = self.geometry_version = self.selection_version = 0
        self.saved_version = 0
        self._palette = {}
        self.voxel_size = float((2 * torch.as_tensor(self.grid_meta('radius')) / self.shape.cpu()).min())

    def grid_meta(self, key):
        return np.asarray(self.bundle.grid_meta[key], np.float64)

    # Values ----------------------------------------------------------------------------------------------------------
    def reflectance(self, rows):
        return self.fields['albedo'][rows].exp() * self.K

    def shading(self, rows):
        return self.fields['shading'][rows, 0].exp() / self.K

    def rho(self, rgb):
        """Stored log reflectance of display R values (clamped to the checkpoint bounds)."""
        rgb = torch.as_tensor(rgb, dtype=torch.float32, device=self.device)
        return (rgb.clamp_min(1e-6) / self.K).log().clamp(self.log_min, self.log_max)

    def ell(self, s):
        s = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        return (s.clamp_min(1e-6) * self.K).log().clamp(self.log_min, self.log_max)

    def mean_reflectance(self, rows):
        """Observation-weighted mean R of rows (the colour rules' reference)."""
        w = self.weight[rows][:, None]
        return ((w * self.reflectance(rows).double()).sum(0) / w.sum()).float()

    def describe(self, row):
        row = int(row)
        index = torch.tensor([row], device=self.device)
        info = dict(
            voxel=row,
            coords=self.coords[row].tolist(),
            R=[round(v, 3) for v in self.reflectance(index)[0].tolist()],
            S=round(float(self.shading(index)[0]), 3),
            sigma=round(float(self.fields['density'][row, 0]), 3),
            labelled=bool(self.own[row] >= 0),
        )
        for k in self.levels:
            info[f'material {k}'] = self.label_of(row, 'material', k)
            info[f'region {k}'] = self.label_of(row, 'region', k)
        return info

    # Labels ------------------------------------------------------------------------------------------------------------
    def label_of(self, row, kind, level, inherit=True):
        position = int((self.owner if inherit else self.own)[int(row)])
        return None if position < 0 else int(self.labels[kind][level_key(level)][position])

    def rows_of_labels(self, kind, level, ids, inherit=True):
        values = self.labels[kind][level_key(level)]
        hit = torch.isin(values, torch.as_tensor(list(ids), device=self.device))
        if not inherit:
            return self.label_rows[hit]
        return torch.nonzero(hit[self.owner])[:, 0]

    def palette(self, kind, level):
        """Display colour of every voxel by its (inherited) label: run label colours for materials, hashed for regions."""
        key = (kind, level_key(level))
        if key not in self._palette:
            values = self.labels[kind][key[1]]
            if kind == 'material':
                colours = self.material_colours[key[1]][values]
            else:
                from igrid.train.materials import palette

                colours = torch.as_tensor(palette(values.cpu().numpy()), dtype=torch.float32, device=self.device)
            full = torch.full((self.capacity, 3), UNLABELLED[0], device=self.device)
            full[:] = colours[self.owner]
            self._palette[key] = full
        return self._palette[key]

    # Selection ---------------------------------------------------------------------------------------------------------
    def combine(self, rows, mode='replace', remember=True):
        """Combine rows (long tensor or bool mask) with the selection; returns the new selection size."""
        mask = torch.zeros(self.capacity, dtype=torch.bool, device=self.device)
        if rows.dtype == torch.bool:
            mask |= rows.to(self.device)
        else:
            mask[rows.to(self.device)] = True
        if mode == 'replace':
            new = mask
        elif mode == 'add':
            new = self.selected | mask
        elif mode == 'subtract':
            new = self.selected & ~mask
        elif mode == 'intersect':
            new = self.selected & mask
        else:
            raise ValueError(mode)
        if remember:
            self.remember_selection(new)
        self.selected = new
        self.selection_weight = None  # any plain selection change ends the soft weights
        self.selection_version += 1
        return int(self.selected.sum())

    def set_weighted_selection(self, weight, remember=True):
        """Selection from soft weights (capacity floats in [0, 1]): selected where >= 0.5, the weights kept.
        remember=False: a re-application of the same selection (the tolerance slider) adds no history step."""
        if remember:
            self.remember_selection(weight >= 0.5, weight)
        self.selected = weight >= 0.5
        self.selection_weight = weight
        self.selection_version += 1
        return int(self.selected.sum())

    def mark_selection(self):
        """The current selection is the "before" of the next selection step (e.g. a polygon clears the selection at
        its start, unrecorded, and its result is one step from the selection before it)."""
        self.selection_mark = (self.selected, self.selection_weight)

    def restore_mark(self):
        """Back to the marked selection without a history step (a cancelled drawing)."""
        if self.selection_mark is not None:
            self.selected, self.selection_weight = self.selection_mark
            self.selection_mark = None
            self.selection_version += 1

    def remember_selection(self, new, weight=None):
        """Record a selection step on the undo timeline before the selection changes to `new` (not when nothing
        changes). The tensors are never modified in place, so the timeline keeps references, not copies; at most
        SELECTION_HISTORY selection steps are kept."""
        before = self.selection_mark or (self.selected, self.selection_weight)
        self.selection_mark = None
        if weight is None and before[1] is None and torch.equal(new, before[0]):
            return
        self.history.append(('selection',) + before)
        steps = [i for i, entry in enumerate(self.history) if entry[0] == 'selection']
        if len(steps) > SELECTION_HISTORY:
            del self.history[steps[0]]
        self.future.clear()
        self.redo_stack.clear()

    def step(self, back=True):
        """Undo (back) or redo the latest step of the timeline: an edit (undo / redo of the layer) or a selection
        change. Returns ('edit', layer), ('selection', voxels) or None when there is nothing to undo / redo."""
        source, target = (self.history, self.future) if back else (self.future, self.history)
        while source:
            entry = source.pop()
            if entry[0] == 'selection':
                target.append(('selection', self.selected, self.selection_weight))
                self.selected, self.selection_weight = entry[1], entry[2]
                self.selection_version += 1
                return 'selection', int(self.selected.sum())
            layer = entry[1]
            if back and (not self.layers or self.layers[-1] is not layer):
                continue  # deleted from the records meanwhile
            if not back and (not self.redo_stack or self.redo_stack[-1] is not layer):
                continue
            (self.undo if back else self.redo)()
            target.append(entry)
            return 'edit', layer
        return None

    def undo_all(self):
        """Undo every edit (selections stay); redo brings them back one by one. Returns the number undone."""
        count = 0
        while self.layers:
            layer = self.undo()
            self.history = [h for h in self.history if not (h[0] == 'edit' and h[1] is layer)]
            self.future.append(('edit', layer))
            count += 1
        return count

    def selection(self):
        return torch.nonzero(self.selected)[:, 0]

    @torch.no_grad()
    def appearance(self, progress=None):
        """Rendered colour of every voxel (capacity x 3): the mean colour of the pixels it dominates in up to
        APPEARANCE_VIEWS views of the original model (test views and main-video path); voxels never dominating a pixel
        take the nearest one that does. Cached in the bundle (APPEARANCE_FILE)."""
        cache = self.bundle.path / APPEARANCE_FILE
        if cache.is_file():
            out = torch.as_tensor(np.load(cache).astype(np.float32), device=self.device)
            return out
        from scipy.spatial import cKDTree

        c = self.bundle.cameras
        h, w = (int(v) for v in c['test_size'][0])
        fov = float(2 * np.arctan(0.5 * h / c['test_intrinsics'][0][1]))
        cams = [('test', v) for v in range(len(c['test_c2w']))] + [('path', k) for k in range(len(c['path_c2w']))]
        cams = [cams[i] for i in np.unique(np.linspace(0, len(cams) - 1, APPEARANCE_VIEWS).astype(int))]
        total = torch.zeros(self.capacity, 3, dtype=torch.float64, device=self.device)
        count = torch.zeros(self.capacity, dtype=torch.float64, device=self.device)
        self.rebuild([0.0] * len(self.layers))
        try:
            for i, (kind, k) in enumerate(cams):
                cam = self.test_camera(k) if kind == 'test' else self.camera(c['path_c2w'][k], fov, w, h)
                rgb = torch.as_tensor(self.display(cam, 'rgb')[0], device=self.device).double()
                rows = self.pick(cam)[0]
                ok = rows >= 0
                total.index_add_(0, rows[ok], rgb[ok])
                count.index_add_(0, rows[ok], torch.ones(int(ok.sum()), dtype=torch.float64, device=self.device))
                if progress is not None:
                    progress((i + 1) / len(cams))
        finally:
            self.rebuild()
        seen = count > 0
        out = torch.zeros(self.capacity, 3, device=self.device)
        out[seen] = (total[seen] / count[seen, None]).float()
        seen_rows, unseen = torch.nonzero(seen)[:, 0], torch.nonzero(~seen)[:, 0]
        if len(unseen) and len(seen_rows):
            k = cKDTree(self.coords[seen_rows].cpu().numpy()).query(self.coords[unseen].cpu().numpy(), workers=8)[1]
            out[unseen] = out[seen_rows[torch.as_tensor(k, device=self.device)]]
        try:
            np.save(cache, out.cpu().numpy().astype(np.float16))
        except OSError:  # read-only bundle: keep it in memory only
            pass
        return out

    @torch.no_grad()
    def rendered_voxels(self, progress=None, lock=None):
        """Voxels the renders show: the dominant voxel of some pixel (Editor.pick) in a test view or on the main-video
        path (every second frame), of the original model. Occluded voxels (e.g. the layer under a surface) and
        low-opacity floaters that never dominate a pixel are left out: lego keeps 0.54 M of its 0.74 M labelled surface
        voxels, fortress 1.30 M of 2.47 M. Cached in the bundle (VISIBLE_FILE; recomputed when missing; ~18 s for an
        800 x 800 scene). lock: taken per view when no edit is applied (the model is the original, the viewer keeps
        rendering in between); with edits the original is restored for the whole pass, under the lock."""
        import contextlib

        cache = self.bundle.path / VISIBLE_FILE
        if cache.is_file():
            return torch.as_tensor(np.load(cache).astype(np.int64), device=self.device)
        edited = any(layer['enabled'] for layer in self.layers)
        version = self.version  # an edit during a per-view pass: the result is used but not cached
        whole = lock if (lock is not None and edited) else contextlib.nullcontext()
        each = lock if (lock is not None and not edited) else contextlib.nullcontext()
        c = self.bundle.cameras
        cams = [self.test_camera(v) for v in range(len(c['test_c2w']))]
        h, w = (int(v) for v in c['test_size'][0])
        fov = float(2 * np.arctan(0.5 * h / c['test_intrinsics'][0][1]))
        cams += [self.camera(pose, fov, w, h) for pose in c['path_c2w'][::2]]
        with whole:
            if edited:
                self.rebuild([0.0] * len(self.layers))
            try:
                mask = torch.zeros(self.capacity, dtype=torch.bool, device=self.device)
                for i, cam in enumerate(cams):
                    with each:
                        rows = self.pick(cam)[0]
                    mask[rows[rows >= 0]] = True
                    if progress is not None:
                        progress((i + 1) / len(cams))
            finally:
                if edited:
                    self.rebuild()
        rows = torch.nonzero(mask)[:, 0]
        if self.version != version and not edited:
            return rows
        try:
            np.save(cache, rows.cpu().numpy().astype(np.int32))
        except OSError:  # read-only bundle: keep it in memory only
            pass
        return rows

    # Layers ------------------------------------------------------------------------------------------------------------
    def add_layer(self, name, op, params, changes, info=None):
        """changes: [(field, rows, new values)] computed from the current state; the layer is applied at full weight."""
        kept = []
        for field, rows, new in changes:
            if field not in EDIT_FIELDS or (field == 'residual' and (self.gray is None or self.gray.empty)):
                raise ValueError(f'{field} is not editable')
            rows = rows.to(self.device).long()
            if not len(rows):
                continue
            if field in ('labels', 'owner'):
                new = torch.as_tensor(new, device=self.device).long()
                self.set_labels(rows, new) if field == 'labels' else self.set_owner(rows, new)
                kept.append((field, rows, new))
                continue
            data = self.gray.data if field == 'residual' else self.fields[field]
            new = torch.as_tensor(new, device=self.device).to(data.dtype).expand(len(rows), data.shape[1]).clone()
            if field in LOG_FIELDS:
                new = new.clamp(self.log_min, self.log_max)
            data[rows] = new
            kept.append((field, rows, new))
        if not kept:
            return None
        if self.gray is not None and gray_layer(dict(info=info or {})):
            for field, rows, _ in kept:
                if field == 'albedo':
                    self.gray.blend(rows, 1.0)
        layer = dict(
            name=name,
            op=op,
            params=params,
            info=info or {},
            changes=kept,
            enabled=True,
            created=time.strftime('%Y-%m-%d %H:%M:%S'),
        )
        self.layers.append(layer)
        self.redo_stack.clear()
        self.history.append(('edit', layer))
        self.future.clear()
        self._changed(layer)
        return layer

    def retract(self, layer, rows, before):
        """Take back the last layer without a rebuild and without an undo step (the live recolour of igrid.edit.gui):
        `before` holds R ('albedo') and the residual of `rows` (every row the layer changed) from before the layer."""
        if not self.layers or self.layers[-1] is not layer:
            raise ValueError('only the last layer can be taken back')
        self.layers.pop()
        self.history = [h for h in self.history if not (h[0] == 'edit' and h[1] is layer)]
        self.fields['albedo'][rows] = before['albedo']
        if 'residual' in before:
            self.gray.data[rows] = before['residual']
        self._changed(layer)

    def _changed(self, *layers):
        self.version += 1
        if any(field == 'density' for layer in layers for field, _, _ in layer['changes']):
            self.geometry_version += 1

    def undo(self):
        if not self.layers:
            return None
        layer = self.layers.pop()
        self.redo_stack.append(layer)
        self.rebuild()
        self._changed(layer)
        return layer

    def redo(self):
        if not self.redo_stack:
            return None
        layer = self.redo_stack.pop()
        self.layers.append(layer)
        self.rebuild()
        self._changed(layer)
        return layer

    def set_enabled(self, index, enabled):
        layer = self.layers[index]
        layer['enabled'] = bool(enabled)
        self.rebuild()
        self._changed(layer)

    def remove(self, index):
        layer = self.layers.pop(index)
        self.history = [h for h in self.history if not (h[0] == 'edit' and h[1] is layer)]
        self.rebuild()
        self._changed(layer)
        return layer

    def rebuild(self, weights=None):
        """Recompute the fields: original, then every enabled layer (weights[i] in [0, 1]; default 1)."""
        for field in FIELDS:
            self.fields[field].copy_(self.original[field])
        residual = self.gray is not None and not self.gray.empty
        if residual:
            self.gray.reset()
        for kind, values in self.original_labels.items():
            for k, v in values.items():
                self.labels[kind][k].copy_(v)
        self.owner.copy_(self.original_owner)
        self._palette = {}
        for i, layer in enumerate(self.layers):  # in order: a later layer overrides the residual of an earlier one
            w = 1.0 if weights is None else float(weights[i])
            if not layer['enabled'] or w <= 0:
                continue
            for field, rows, new in layer['changes']:
                if field in ('labels', 'owner'):  # discrete: applied at any positive weight
                    self.set_labels(rows, new) if field == 'labels' else self.set_owner(rows, new)
                    continue
                if field == 'residual':
                    target = new
                else:
                    data = self.fields[field]
                    data[rows] = new if w >= 1 else (1 - w) * data[rows] + w * new
                    if not (field == 'albedo' and gray_layer(layer)):
                        continue
                    target = self.gray.coefficients(rows) if residual else None  # gray residual, blended like R
                if residual:
                    data = self.gray.data
                    data[rows] = target if w >= 1 else (1 - w) * data[rows] + w * target

    def set_labels(self, positions, new):
        """Label positions (rows of labels.npz) take new ids: new[:, j] material and new[:, L + j] region at level j;
        material ids beyond the run's colour table get new colours."""
        n = len(self.levels)
        for j, k in enumerate(self.levels):
            self.labels['material'][k][positions] = new[:, j]
            self.labels['region'][k][positions] = new[:, n + j]
            top = int(new[:, j].max()) + 1
            table = self.material_colours[k]
            if top > len(table):
                from igrid.train.materials import palette

                extra = torch.as_tensor(palette(np.arange(len(table), top)), dtype=table.dtype, device=self.device)
                self.material_colours[k] = torch.cat([table, extra])
        self._palette = {}

    def set_owner(self, rows, positions):
        """Unlabelled voxels inherit from other label positions."""
        self.owner[rows] = positions
        self._palette = {}

    def changed_rows(self, layer):
        rows = [self.label_rows[r] if field == 'labels' else r for field, r, _ in layer['changes']]
        return torch.unique(torch.cat(rows))

    @property
    def dirty(self):
        return self.version != self.saved_version

    # Geometry ----------------------------------------------------------------------------------------------------------
    def grid_to_world(self, g):
        """World (camera-space) positions of grid-index points; LLFF grids are in NDC and are inverted (near = 1)."""
        g = torch.as_tensor(g, device=self.device).float()
        radius = torch.as_tensor(self.grid_meta('radius'), device=self.device).float()
        center = torch.as_tensor(self.grid_meta('center'), device=self.device).float()
        p = ((g + 0.5) / self.shape - 0.5) * 2 * radius + center
        if self.llff:
            oz = 2 / (1 - p[:, 2]).clamp_min(1e-6)
            p = torch.stack((p[:, 0] * oz / self.ndc[0], p[:, 1] * oz / self.ndc[1], oz), -1)
        return p

    def voxel_corners(self, row):
        """The 8 world corners of one voxel (LLFF: the NDC cell mapped to the camera world)."""
        c = self.coords[int(row)].float()
        offsets = torch.tensor(
            [[i, j, k] for i in (-0.5, 0.5) for j in (-0.5, 0.5) for k in (-0.5, 0.5)], device=self.device
        )
        return self.grid_to_world(c + offsets).cpu().numpy()

    # Rendering (CUDA grid) ---------------------------------------------------------------------------------------------
    def camera(self, c2w, fov_y, width, height):
        """igrid.model pinhole camera (OpenCV) of a viewer pose: vertical field of view, centred principal point."""
        from igrid.model import Camera

        f = 0.5 * height / np.tan(0.5 * fov_y)
        return Camera(
            torch.as_tensor(np.asarray(c2w), dtype=torch.float32, device=self.device),
            float(f),
            float(f),
            width * 0.5,
            height * 0.5,
            int(width),
            int(height),
            ndc_coeffs=self.ndc,
        )

    def test_camera(self, view, scale=1.0):
        from igrid.model import Camera

        c = self.bundle.cameras
        fx, fy, cx, cy = (float(v) * scale for v in c['test_intrinsics'][view])
        h, w = (int(round(v * scale)) for v in c['test_size'][view])
        return Camera(
            torch.as_tensor(c['test_c2w'][view], device=self.device), fx, fy, cx, cy, w, h, ndc_coeffs=self.ndc
        )

    @torch.no_grad()
    def components(self, cam, albedo=None, scale=None):
        """rgb, R, S, residual, opacity (H, W, C torch); `albedo` temporarily replaces the stored log R."""
        from igrid.render import components

        render = lambda s: components(self.grid, cam, s)  # noqa: E731
        if albedo is None:
            return render(self.K if scale is None else scale)
        data = self.grid.albedo_data
        keep = data.data
        data.data = albedo
        try:
            return render(1.0 if scale is None else scale)
        finally:
            data.data = keep

    @torch.no_grad()
    def pick(self, cam):
        """Visible voxel per pixel (-1: none), camera depth (inf: none) and opacity. The renderer reports the sample of
        largest compositing weight on every ray (render_orbit_diagnostics: its distance along the ray); the visible
        voxel is the corner of that sample's trilinear cell with the largest weight x density."""
        from igrid.model import Rays

        rays = cam.gen_rays()
        dominant, weight, opacity = [], [], []
        for lo in range(0, len(rays.origins), PICK_BATCH):
            out = self.grid._volume_render_cuda_orbit_diagnostics(
                Rays(rays.origins[lo : lo + PICK_BATCH], rays.dirs[lo : lo + PICK_BATCH])
            )
            dominant.append(out['dominant_depth'].reshape(-1))
            weight.append(out['dominant_weight'].reshape(-1))
            opacity.append(out['accumulated_opacity'].reshape(-1))
        dominant, weight, a = torch.cat(dominant), torch.cat(weight), torch.cat(opacity)
        directions = torch.nn.functional.normalize(rays.dirs, dim=-1)
        position = self.grid.world2grid(rays.origins + directions * dominant[:, None])  # grid index space
        valid = (a > 0.5) & (weight > 0) & ((position > -1) & (position < self.shape)).all(-1)
        rows = torch.full((len(a),), -1, dtype=torch.long, device=self.device)
        density = self.fields['density'][:, 0].clamp_min(0)
        p = position[valid]
        base = p.floor().clamp(torch.zeros(3, device=self.device), (self.shape - 2).float())
        frac = (p - base).clamp(0, 1)
        corners = base.long()[:, None] + CORNERS.to(self.device)[None]
        link = self.links[corners[..., 0], corners[..., 1], corners[..., 2]].long()
        w = torch.where(CORNERS.to(self.device).bool()[None], frac[:, None], 1 - frac[:, None]).prod(-1)
        score = torch.where(link >= 0, w * (density[link.clamp_min(0)] + 1e-6), torch.full_like(w, -1.0))
        best = link.gather(1, score.argmax(1, keepdim=True))[:, 0]
        rows[valid] = torch.where(score.max(1).values > 0, best, torch.full_like(best, -1))
        depth = torch.full((len(a),), float('inf'), device=self.device)
        if valid.any():
            world = self.grid_to_world(p)
            c2w = cam.c2w.float()
            depth[valid] = (world - c2w[:3, 3]) @ c2w[:3, 2]
        shape = (cam.height, cam.width)
        return rows.reshape(shape), depth.reshape(shape), a.reshape(shape)

    @contextlib.contextmanager
    def isolated(self, mask, factor):
        """Temporarily scale the density of the voxels outside `mask` by `factor` (isolation: 0 hides them for the
        isolated render and for picking); a no-op for mask None."""
        if mask is None:
            yield
            return
        density = self.fields['density']
        keep = density.clone()
        density[~mask] *= float(factor)
        try:
            yield
        finally:
            density.copy_(keep)

    @torch.no_grad()
    def coverage(self, cam, mask):
        """Per-pixel opacity share of the voxels in `mask` (bool over rows)."""
        paint = torch.full((self.capacity, 3), self.log_min, device=self.device)
        paint[mask] = 0.0
        values = self.components(cam, paint, 1.0)
        return (values[1][..., 0] * values[4][..., 0]).clamp(0, 1)

    @torch.no_grad()
    def display(self, cam, mode='rgb', level=None, kind='material'):
        """Display image (H, W, 3 float numpy; empty R and S pixels in the background brightness of the run), opacity."""
        from igrid.render import on_background

        if mode == 'labels':
            values = self.components(cam, self.palette(kind, level or self.meta['align_level']).log(), 1.0)
        else:
            values = self.components(cam)
        rgb, r, s, re, a = (v.cpu().numpy() for v in values)
        if mode == 'rgb':
            image = np.clip(rgb, 0, 1)
        elif mode in ('reflectance', 'labels'):
            image = on_background(r, a, self.meta['background_brightness'])
        elif mode == 'shading':
            image = on_background(np.repeat(s / (1 + s), 3, -1), a, self.meta['background_brightness'])
        elif mode == 'residual':
            image = np.clip(np.abs(re), 0, 1) * np.clip(a, 0, 1)
        elif mode == 'opacity':
            image = np.repeat(np.clip(a, 0, 1), 3, -1)
        else:
            raise ValueError(mode)
        return np.clip(np.nan_to_num(image), 0, 1).astype(np.float32), a[..., 0]

    # Sessions ------------------------------------------------------------------------------------------------------------
    def save_session(self, out, extra=None):
        """Write layers (edits.json + edits.npz with rows and new values) and named selection groups to `out`."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        arrays, entries = {}, []
        for i, layer in enumerate(self.layers):
            record = {k: layer[k] for k in ('name', 'op', 'params', 'info', 'enabled', 'created')}
            record['changes'] = []
            for j, (field, rows, new) in enumerate(layer['changes']):
                arrays[f'l{i}_c{j}_rows'] = rows.cpu().numpy().astype(np.int32)
                arrays[f'l{i}_c{j}_new'] = new.cpu().numpy()
                record['changes'].append(dict(field=field, voxels=int(len(rows))))
            entries.append(record)
        groups = {}
        for k, (name, rows) in enumerate(self.groups.items()):
            groups[name] = f'group_{k}'
            arrays[f'group_{k}'] = rows.cpu().numpy().astype(np.int32)
        partial = out / '.edits.partial.npz'
        np.savez(partial, **arrays)
        partial.replace(out / 'edits.npz')
        info = dict(
            kind='igrid_editor_session',
            version=1,
            bundle=str(self.bundle.path),
            source_run=self.meta['source_run'],
            dataset=self.meta['dataset'],
            scene=self.meta['scene'],
            checkpoint_tag=self.meta.get('checkpoint_tag'),  # None: <run>/final.npz (sessions list by this, not name)
            K=self.K,
            layers=entries,
            groups=groups,
            rule='R: rho = log(R/K); S: ell = log(S K); sigma: raw relu density; residual of R-edited voxels gray '
            '(igrid.edit.scene.GrayResidual; not for corrections); layers are written in order over '
            'the original fields (enabled ones only)',
            saved=time.strftime('%Y-%m-%d %H:%M:%S'),
            **(extra or {}),
        )
        (out / 'edits.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n')
        self.saved_version = self.version
        return out

    def load_session(self, folder, merge=False):
        """Replace the layers and groups with a saved session's (same bundle topology); merge (the editor's Load): keep
        the current ones too (merge_session)."""
        folder = Path(folder)
        info = json.loads((folder / 'edits.json').read_text())
        layers = []
        with np.load(folder / 'edits.npz') as z:
            for i, record in enumerate(info['layers']):
                changes = []
                for j, change in enumerate(record['changes']):
                    rows = torch.as_tensor(z[f'l{i}_c{j}_rows'].astype(np.int64), device=self.device)
                    if len(rows) and int(rows.max()) >= self.capacity:
                        raise ValueError(f'{folder}: layer {i} does not fit this bundle')
                    changes.append((change['field'], rows, torch.as_tensor(z[f'l{i}_c{j}_new'], device=self.device)))
                layer = dict(
                    {k: record[k] for k in ('name', 'op', 'params', 'info', 'enabled', 'created')},
                    changes=changes,
                )
                layers.append(layer)
            groups = {
                name: torch.as_tensor(z[key].astype(np.int64), device=self.device)
                for name, key in info['groups'].items()
            }
        if merge:
            self.merge_session(layers, groups)
            return info
        self.layers, self.redo_stack, self.groups = layers, [], groups
        self.history, self.future = [('edit', layer) for layer in layers], []
        self.rebuild()
        self.version += 1
        self.geometry_version += 1
        self.saved_version = self.version
        return info

    def merge_session(self, layers, groups):
        """Add a loaded session's layers and groups to the current ones: the loaded layers come first (the
        current ones win on shared voxels) and are the starting state (not on the undo timeline). The loaded session
        keeps its names and new material / region ids unchanged (the editor may save the merge back into its folder);
        the current session's new materials and regions get
        ids after the loaded ones (the ids are absolute, two sessions may have used the same), and its names equal
        to a loaded one get the suffix (new)."""
        if self.labels is not None:
            n = len(self.levels)
            top = {}
            for kind in ('material', 'region'):
                for j, k in enumerate(self.levels):
                    top[kind, j] = int(self.original_labels[kind][k].max())
                    for layer in layers:
                        for field, _, new in layer['changes']:
                            if field == 'labels' and len(new):
                                top[kind, j] = max(top[kind, j], int(new[:, j if kind == 'material' else n + j].max()))
            for layer in self.layers:
                for i, (field, rows, new) in enumerate(layer['changes']):
                    if field != 'labels':
                        continue
                    new = new.clone()
                    for j, k in enumerate(self.levels):
                        for kind, col in (('material', j), ('region', n + j)):
                            ids = torch.unique(new[:, col])
                            fresh = torch.arange(1, len(ids) + 1, device=new.device, dtype=new.dtype) + top[kind, j]
                            top[kind, j] += len(ids)
                            mapping = dict(zip(ids.tolist(), fresh.tolist()))
                            new[:, col] = fresh[torch.searchsorted(ids, new[:, col])]
                            for record in (layer['info'], layer['params']):
                                if isinstance(record, dict) and isinstance(record.get(kind), dict):
                                    for key, value in list(record[kind].items()):
                                        if str(key) == str(k) and value in mapping:
                                            record[kind][key] = mapping[value]
                                            if kind == 'material' and k == self.meta['align_level']:
                                                layer['name'] = layer['name'].replace(
                                                    f'New material {value}', f'New material {mapping[value]}'
                                                )
                    layer['changes'][i] = (field, rows, new)

        def unique(name, taken):
            out = f'{name} (new)' if name in taken else name
            k = 2
            while out in taken:
                out = f'{name} (new {k})'
                k += 1
            return out

        taken = {layer['name'] for layer in layers}
        for layer in self.layers:
            layer['name'] = unique(layer['name'], taken)
            taken.add(layer['name'])
        merged = dict(groups)
        for name, rows in self.groups.items():
            merged[unique(name, set(merged))] = rows
        self.layers = layers + self.layers
        self.groups = merged
        self.rebuild()
        self.version += 1
        self.geometry_version += 1

    def export_checkpoint(self, out, session=None):
        """final.npz of the edited model: the loaded checkpoint with R / S / sigma and the residual replaced on the
        voxels of the enabled edits only (the others keep the checkpoint's exact values; the bundle stores the residual
        in float16), labels.npz with the session's new materials (none without labels), and copies of the run's
        calibration, metrics.json and cameras.npz, so that the folder opens in the editor as a run."""
        run = Path(self.meta['source_run'])
        source = Path(self.meta.get('source_checkpoint') or run / 'final.npz')
        if not source.is_file():
            raise FileNotFoundError(f'the source checkpoint {source} is not on this machine')
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with np.load(source) as z:
            arrays = {k: z[k] for k in z.files}
        voxel_fields = EDIT_FIELDS[:4]  # albedo, shading, density, residual (labels / owner rows are label positions)
        edited = [r for layer in self.layers if layer['enabled'] for f, r, _ in layer['changes'] if f in voxel_fields]
        edited = torch.unique(torch.cat(edited)) if edited else torch.zeros(0, dtype=torch.long, device=self.device)
        index = edited.cpu().numpy()
        for field, key in CHECKPOINT_KEYS.items():
            if self.fields[field].shape != arrays[key].shape:
                raise ValueError(f'{key} shape changed')
            arrays[key][index] = self.fields[field][edited].detach().cpu().numpy().astype(arrays[key].dtype)
        if self.gray is not None and not self.gray.empty:
            if self.gray.data.shape != arrays['residual_data'].shape:
                raise ValueError('residual_data shape changed')
            value = self.gray.data[edited].detach().float().cpu().numpy()
            arrays['residual_data'][index] = value.astype(arrays['residual_data'].dtype)
        partial = out / '.final.partial.npz'
        np.savez(partial, **arrays)
        partial.replace(out / 'final.npz')
        if self.meta.get('has_labels', True):
            np.savez(out / 'labels.npz', **self.labels_file(run))
        for name in ('calibration.json', 'metrics.json', 'cameras.npz'):  # the export opens as a run (editor --run)
            if (run / name).is_file():
                shutil.copy2(run / name, out / name)
        record = dict(
            kind='igrid_editor_export',
            exported=time.strftime('%Y-%m-%d %H:%M:%S'),
            source_run=str(run),
            source_checkpoint=str(source),
            session=None if session is None else str(session),
            edits=[layer['name'] for layer in self.layers if layer['enabled']],
        )
        (out / 'source.json').write_text(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
        return out / 'final.npz'

    def labels_file(self, run):
        """labels.npz arrays of the current labels: the run's file with the session's ids for final.npz, else a file in
        the rows of the loaded checkpoint (rows, coords, levels, surface_voxels, materials and regions); parent tables
        get the new ids appended."""
        current = {f'{kind}_{k}': v.cpu().numpy() for kind, values in self.labels.items() for k, v in values.items()}
        if self.meta.get('checkpoint_tag') is None and (run / 'labels.npz').is_file():
            with np.load(run / 'labels.npz') as z:
                labels = {k: z[k] for k in z.files}
            for key, value in current.items():
                if key in labels:
                    labels[key] = value.astype(labels[key].dtype)
        else:
            rows = self.label_rows.cpu().numpy()
            labels = dict(
                rows=rows.astype(np.int64),
                coords=self.coords[self.label_rows].cpu().numpy().astype(np.int64),
                levels=np.array([float(k) for k in self.levels]),
                surface_voxels=np.array(int(self.meta['surface'])),
                capacity=np.array(self.capacity),
                resolution=np.array(self.meta['grid_shape']),
                **{key: value.astype(np.int64) for key, value in current.items()},
            )
            for fine, coarse in zip(self.levels[:-1], self.levels[1:]):
                labels[f'parent_{fine}_to_{coarse}'] = np.zeros(0, np.int64)
        for key in [k for k in labels if k.startswith('parent_')]:  # parent_<fine>_to_<coarse>: missing ids appended
            fine, coarse = key[len('parent_') :].split('_to_')
            child, parent = labels[f'material_{fine}'], labels[f'material_{coarse}']
            table = labels[key]
            if len(child) and child.max() >= len(table):
                grown = np.full(int(child.max()) + 1, -1, table.dtype)
                grown[: len(table)] = table
                for i in range(len(table), len(grown)):
                    hit = parent[child == i]
                    grown[i] = hit[0] if len(hit) else -1
                labels[key] = grown
        return labels


def session_root(meta):
    """Sessions (saved edits and screenshots) live with the edited weights: <run>/editor/. A bundle opened away
    from its run (--bundle on another machine) keeps them in outputs/editor/<run path flattened>/editor/."""
    run = Path(meta['source_run'])
    if run.is_dir():
        return run / 'editor'
    return EXPORTS / flat_name(run) / 'editor'


def session_prefix(meta):
    """Session names of the bundle's checkpoint: session-<time>, or <checkpoint name>-session-<time>."""
    tag = meta.get('checkpoint_tag')
    return f'{tag}-session-' if tag else 'session-'


def session_tag(folder):
    """Checkpoint tag of a saved session: recorded in edits.json, or for sessions saved before it was recorded, read
    from the folder name (<tag>-session-<time>; any other name, e.g. a renamed folder, belongs to final.npz)."""
    info = json.loads((Path(folder) / 'edits.json').read_text())
    if 'checkpoint_tag' in info:
        return info['checkpoint_tag']
    name = Path(folder).name
    return name.split('-session-')[0] if '-session-' in name else None


def sessions(meta):
    """Saved sessions of the bundle's checkpoint: every folder of session_root with an edits.json, whatever its name."""
    root = session_root(meta)
    if not root.is_dir():
        return []
    tag = meta.get('checkpoint_tag')
    return [q.parent for q in root.glob('*/edits.json') if session_tag(q.parent) == tag]


def new_session(meta):
    return session_root(meta) / (session_prefix(meta) + time.strftime('%Y%m%d-%H%M%S'))


# --- voxels ---

CHUNK = 200_000
SELECTION_HISTORY = 30  # selection steps kept on the undo timeline (references to capacity masks, a few MB each)
CUBE_LIMIT = 200_000
EDGE_LIMIT = 50_000  # cube edges are drawn only up to this many displayed cubes
EDGE_COLOUR = (40, 40, 40)
EDGE_WIDTH = 0.08  # edge line thickness (share of the cube edge length, world units: thinner when far)
BANDS = 6  # LLFF point-size bands by depth
CUBE_VERTICES = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], np.float32)
CUBE_FACES = np.array(
    [
        [0, 1, 3],
        [0, 3, 2],
        [4, 6, 7],
        [4, 7, 5],
        [0, 4, 5],
        [0, 5, 1],
        [2, 3, 7],
        [2, 7, 6],
        [0, 2, 6],
        [0, 6, 4],
        [1, 5, 7],
        [1, 7, 3],
    ],
    np.int32,
)
# the 12 cube edges as pairs of CUBE_VERTICES indices (vertices differing in one coordinate)
CUBE_EDGES = np.array(
    [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(CUBE_VERTICES[a] - CUBE_VERTICES[b]).sum() == 1],
    np.int64,
)


def cube_edges(positions, sizes, tolerance):
    """Line segments (N, 2, 3) of the 12 edges of axis-aligned cubes (centres `positions`, edge lengths `sizes`); edges
    shared by touching cubes are kept once (endpoints equal within `tolerance`)."""
    corners = positions[:, None, :] + CUBE_VERTICES[None] * sizes[:, None, None]  # (n, 8, 3)
    seg = corners[:, CUBE_EDGES].reshape(-1, 2, 3)  # endpoints in CUBE_VERTICES order: a < b in every coordinate
    key = np.round(seg.reshape(len(seg), 6) / tolerance).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return seg[np.sort(first)].astype(np.float32)


def colours(e, rows, mode, kind='material', level=None):
    if mode == 'reflectance':
        c = e.reflectance(rows)
    elif mode == 'shading':
        s = e.shading(rows)
        c = (s / (1 + s))[:, None].expand(-1, 3)
    elif mode == 'rs':
        c = e.reflectance(rows) * e.shading(rows)[:, None]
    elif mode == 'labels':
        c = e.palette(kind, level or e.meta['align_level'])[rows]
    else:
        raise ValueError(mode)
    return c.clamp(0, 1)


class VoxelLayer:
    """One set of voxel nodes under `name` in the scene of `server`."""

    def __init__(self, server, name='/voxels'):
        self.server, self.name = server, name
        self.handles, self.rows, self.groups, self.inverse = [], None, None, None
        self.factor, self.shape = 1, 'points'
        self.generation = 0  # node names alternate between two generations: a rebuild adds the new nodes first

    def clear(self):
        for handle in self.handles:
            handle.remove()
        self.handles, self.rows = [], None

    def node(self, suffix):
        return f'{self.name}/g{self.generation % 2}/{suffix}'

    def displayed(self, e, rows, inverse, count, factor):
        """Block centres (world) and per-voxel world positions of `rows`."""
        shown = e.coords[rows].float()
        centre = torch.zeros(len(count), 3, device=e.device).index_add_(0, inverse, shown) / count[:, None]
        if factor > 1:  # block centre
            block = torch.tensor([factor, factor, 1 if e.llff else factor], device=e.device)
            centre = (centre // block) * block + (block - 1) / 2
        return e.grid_to_world(centre), e.grid_to_world(shown)

    def build(self, e, rows, shape='points', size=1.0, limit=1_500_000, edges=False, opacity=None):
        """Create the nodes for `rows` (merging blocks above `limit`); `edges`: dark cube edges (cubes only, up to
        EDGE_LIMIT displayed cubes). LLFF blocks are factor x factor x 1: an NDC cell is a rod along the depth in the
        world, so merging depth layers would spread a block's voxels far outside its displayed cube (picking uses the
        voxel positions and would land on other blocks in side views). The new nodes are added before the old ones
        are removed (no empty frame in between)."""
        old, self.handles, self.rows = self.handles, [], None
        self.generation += 1
        self.edge_count = 0
        if not len(rows):
            for handle in old:
                handle.remove()
            return dict(shown=0, factor=1, block='1', edges=0)
        factor = 1
        if shape == 'cubes':
            limit = min(limit, CUBE_LIMIT)
        while True:
            block = torch.tensor([factor, factor, 1 if e.llff else factor], device=e.device)
            key = e.coords[rows] // block
            flat = (key[:, 0] * (e.shape[1] + 1) + key[:, 1]) * (e.shape[2] + 1) + key[:, 2]
            groups, inverse = torch.unique(flat, return_inverse=True)
            if len(groups) <= limit or factor >= 32:
                break
            factor *= 2
        count = torch.zeros(len(groups), device=e.device).index_add_(0, inverse, torch.ones(len(rows), device=e.device))
        position, self.row_positions = self.displayed(e, rows, inverse, count, factor)  # row_positions: for picking
        self.rows, self.inverse, self.count, self.factor, self.shape = rows, inverse, count, factor, shape
        positions = position.cpu().numpy().astype(np.float32)
        base = e.voxel_size * factor * size
        if e.llff:  # NDC cell -> world size grows with depth (x: oz / ndc_x per NDC unit)
            depth = position[:, 2]
            scale = (
                (depth * (2 * float(np.asarray(e.grid_meta('radius'))[0]) / float(e.shape[0])) / abs(e.ndc[0]))
                .cpu()
                .numpy()
            )
            sizes = scale * factor * size
        else:
            sizes = np.full(len(positions), base, np.float32)
        self.row_sizes = torch.as_tensor(sizes, device=e.device).float()[inverse]
        self.group_sizes = np.asarray(sizes, np.float32)
        order = np.argsort(sizes, kind='stable')
        self.order = torch.as_tensor(order, device=e.device)
        colours_ = np.zeros((len(positions), 3), np.uint8)
        if shape == 'cubes':
            self.handles.append(
                self.server.scene.add_batched_meshes_simple(
                    self.node('cubes'),
                    CUBE_VERTICES,
                    CUBE_FACES,
                    np.tile(np.array([[1.0, 0, 0, 0]], np.float32), (len(order), 1)),
                    positions[order],
                    batched_scales=sizes[order].astype(np.float32),
                    batched_colors=colours_[order],
                    opacity=opacity,
                    flat_shading=True,
                    lod='off',
                    cast_shadow=False,
                    receive_shadow=False,
                )
            )
            self.slices = [slice(0, len(order))]
            if edges and len(order) <= EDGE_LIMIT:
                tolerance = 1e-3 * float(np.min(sizes))
                segments = cube_edges(positions, sizes.astype(np.float32), tolerance)
                self.edge_count = len(segments)
                self.handles.append(
                    self.server.scene.add_line_segments(
                        self.node('edges'),
                        segments,
                        EDGE_COLOUR,
                        thickness=EDGE_WIDTH * float(np.median(sizes)),
                        thickness_units='world',
                    )
                )
            elif edges:
                self.edge_count = None  # requested but skipped (too many cubes)
        else:
            bands = np.array_split(np.arange(len(order)), BANDS) if e.llff else [np.arange(len(order))]
            self.slices = []
            for b, band in enumerate(bands):
                for lo in range(0, len(band), CHUNK):
                    part = band[lo : lo + CHUNK]
                    if not len(part):
                        continue
                    self.handles.append(
                        self.server.scene.add_point_cloud(
                            self.node(f'b{b}_{lo}'),
                            positions[order[part]],
                            colours_[order[part]],
                            point_size=float(np.median(sizes[order[part]])),
                            point_shape='square',
                            precision='float32',
                            point_shading='flat',
                        )
                    )
                    self.slices.append(slice(int(part[0]), int(part[-1]) + 1))
        for handle in old:  # the new nodes are already there
            handle.remove()
        return dict(
            shown=int(len(groups)),
            factor=factor,
            block=(f'{factor}×{factor}×1' if e.llff else f'{factor}³'),
            voxels=int(len(rows)),
            edges=self.edge_count,
        )

    def paint(self, e, mode, kind='material', level=None, highlight=None, highlight_colour=(1.0, 0.2, 0.6), alpha=0.6):
        """Update the colours (mean per merged block; selected voxels tinted)."""
        if self.rows is None or not self.handles:
            return
        c = colours(e, self.rows, mode, kind, level)
        if highlight is not None:
            sel = highlight[self.rows][:, None].float()
            c = c * (1 - alpha * sel) + torch.tensor(highlight_colour, device=e.device) * alpha * sel
        block = torch.zeros(len(self.count), 3, device=e.device).index_add_(0, self.inverse, c) / self.count[:, None]
        block = (block[self.order].clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
        for handle, part in zip(self.handles, self.slices):  # the edge node (last handle) has no slice
            if self.shape == 'cubes':
                handle.batched_colors = block[part]
            else:
                handle.colors = block[part]

    def resize(self, e, size):
        if self.shape == 'points' and not e.llff:
            for handle in self.handles:
                handle.point_size = e.voxel_size * self.factor * size

    def pick(self, origin, direction):
        """Displayed voxel nearest to the camera along a ray (within its displayed size of the ray), or None."""
        if self.rows is None or not len(self.rows):
            return None
        o = torch.as_tensor(origin, dtype=torch.float32, device=self.row_positions.device)
        d = torch.nn.functional.normalize(torch.as_tensor(direction, dtype=torch.float32, device=o.device), dim=0)
        v = self.row_positions - o
        t = v @ d
        dist2 = (v * v).sum(-1) - t * t
        hit = (t > 0) & (dist2 < (0.6 * self.row_sizes) ** 2)
        if not hit.any():
            return None
        index = torch.nonzero(hit)[:, 0]
        return int(self.rows[index[t[index].argmin()]])


# --- selections ---


def at_pixel(pick_rows, x, y, radius=6):
    """Visible voxel at pixel (x, y), or the nearest one within `radius` pixels; None when there is none."""
    H, W = pick_rows.shape
    x, y = int(round(x)), int(round(y))
    if 0 <= x < W and 0 <= y < H and int(pick_rows[y, x]) >= 0:
        return int(pick_rows[y, x])
    y0, y1, x0, x1 = max(y - radius, 0), min(y + radius + 1, H), max(x - radius, 0), min(x + radius + 1, W)
    if y0 >= y1 or x0 >= x1:
        return None
    window = pick_rows[y0:y1, x0:x1]
    ys, xs = torch.nonzero(window >= 0, as_tuple=True)
    if not len(ys):
        return None
    d = (ys + y0 - y) ** 2 + (xs + x0 - x) ** 2
    k = int(d.argmin())
    return int(window[ys[k], xs[k]])


def label(e, row, kind, level, inherit=True):
    """All voxels with the label (material or region at `level`) of voxel `row`; None when it has none."""
    value = e.label_of(row, kind, level, inherit)
    if value is None:
        return None, None
    return e.rows_of_labels(kind, level, [value], inherit), value


def connected(e, candidates, seeds):
    """6-connected parts of the candidate voxels (mask) that contain a seed row."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from igrid.train.materials import coordinate_edges

    index = torch.nonzero(candidates)[:, 0].cpu().numpy()
    if not len(index):
        return torch.zeros_like(candidates)
    u, v = coordinate_edges(e.coords[torch.as_tensor(index, device=e.device)].cpu().numpy())
    graph = coo_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(len(index), len(index)))
    part = connected_components(graph, directed=False)[1]
    position = np.full(e.capacity, -1, np.int64)
    position[index] = np.arange(len(index))
    seeds = np.asarray(seeds, np.int64)
    keep = np.unique(part[position[seeds][position[seeds] >= 0]])
    out = np.zeros(e.capacity, bool)
    out[index[np.isin(part, keep)]] = True
    return torch.as_tensor(out, device=e.device)


NEIGHBOURS26 = np.array([o for o in np.ndindex(3, 3, 3) if o != (1, 1, 1)], np.int64) - 1
HALF26 = NEIGHBOURS26[[tuple(o) > (0, 0, 0) for o in NEIGHBOURS26]]  # one of each +-pair (13 edge directions)


def surface_mask(e):
    """Surface voxels (the labels' observed surface, sigma > 0.1 and q > 0.01 in training) that still have density."""
    mask = torch.zeros(e.capacity, dtype=torch.bool, device=e.device)
    mask[e.surface_rows] = True
    return mask & (e.fields['density'][:, 0] > 0)


def box_rows(e, lo, hi):
    """Rows (-1: none) of the grid box [lo, hi] (inclusive, clamped to the grid) and its corner."""
    lo = np.maximum(np.asarray(lo, np.int64), 0)
    hi = np.minimum(np.asarray(hi, np.int64), e.shape.cpu().numpy() - 1)
    links = e.links[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1]
    return links.long().cpu().numpy(), lo


def snap_to_surface(e, row, surface, radius=4):
    """The clicked voxel, or the nearest surface voxel within `radius` voxels (the click may land on a voxel just
    inside or outside the observed surface)."""
    row = int(row)
    if bool(surface[row]):
        return row
    c = e.coords[row].cpu().numpy()
    rows, lo = box_rows(e, c - radius, c + radius)
    cand = rows[rows >= 0]
    cand = cand[surface[torch.as_tensor(cand, device=e.device)].cpu().numpy()] if len(cand) else cand
    if not len(cand):
        return row
    d = ((e.coords[torch.as_tensor(cand, device=e.device)].cpu().numpy() - c) ** 2).sum(1)
    return int(cand[d.argmin()])


def _graph(e, rows_box, nodes, steps=HALF26, cost=None):
    """Sparse 26-neighbour graph of the `nodes` mask (box shaped) of a row box; edge weight = length in voxels x
    (1 + the mean `cost` of its two nodes; `cost` box shaped, 0 when None)."""
    from scipy.sparse import coo_matrix

    index = np.full(rows_box.shape, -1, np.int64)
    index[nodes] = np.arange(int(nodes.sum()))
    us, vs, ws = [], [], []
    shape = np.array(rows_box.shape)
    for o in steps:
        a = tuple(slice(max(-k, 0), n - max(k, 0)) for k, n in zip(o, shape))
        b = tuple(slice(max(k, 0), n - max(-k, 0)) for k, n in zip(o, shape))
        u, v = index[a], index[b]
        hit = (u >= 0) & (v >= 0)
        us.append(u[hit])
        vs.append(v[hit])
        extra = 0.0 if cost is None else 0.5 * (cost[a][hit] + cost[b][hit])
        ws.append(np.full(int(hit.sum()), float(np.linalg.norm(o))) * (1.0 + extra))
    n = int(nodes.sum())
    u, v, w = np.concatenate(us), np.concatenate(vs), np.concatenate(ws)
    return coo_matrix((np.concatenate([w, w]), (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n, n)).tocsr()


def surface_normal(e, points, surface, radius=6):
    """Unit normal of the surface around grid `points`: the direction of least spread (PCA) of the surface voxels
    within `radius` voxels of them."""
    points = np.asarray(points, np.float64)
    rows_box, lo = box_rows(e, points.min(0) - radius, points.max(0) + radius)
    valid = rows_box >= 0
    nodes = valid.copy()
    nodes[valid] = surface[torch.as_tensor(rows_box[valid], device=e.device)].cpu().numpy()
    g = (np.argwhere(nodes) + lo).astype(np.float64)
    if len(g) < 4:
        return np.array([0.0, 0.0, 1.0])
    near = np.min(np.linalg.norm(g[:, None] - points[None], axis=-1), 1) <= radius
    g = g[near] if near.sum() >= 4 else g
    return np.linalg.svd(g - g.mean(0), full_matrices=False)[2][2]


def surface_path(e, a, b, surface, normal=None, straight=1.0):
    """Voxel rows from `a` to `b` along the surface (shortest 26-connected path over the surface voxels near both);
    a straight voxel line when the surface does not connect them. Every voxel costs `straight` x its sideways distance
    (voxels) from the plane through a and b along `normal` (the surface's up; the view-independent plane through a, b
    and the grid axis closest to the surface normal when None), so of the many equally short voxel paths the one
    closest to the straight line is taken; climbing over a bump costs nothing extra."""
    from scipy.sparse.csgraph import dijkstra

    ca, cb = (e.coords[int(r)].cpu().numpy() for r in (a, b))
    margin = 6 + int(0.5 * np.abs(ca - cb).max())
    rows_box, lo = box_rows(e, np.minimum(ca, cb) - margin, np.maximum(ca, cb) + margin)
    valid = rows_box >= 0
    nodes = valid.copy()
    nodes[valid] = surface[torch.as_tensor(rows_box[valid], device=e.device)].cpu().numpy()
    for c in (ca, cb):
        nodes[tuple(c - lo)] = True
    ab = (cb - ca).astype(np.float64)
    if normal is None:  # the flattest direction of the surface voxels around both ends
        normal = surface_normal(e, np.stack([ca, cb]), surface)
    side = np.cross(ab, np.asarray(normal, np.float64))
    cost = None
    if np.linalg.norm(side) > 1e-9:
        side /= np.linalg.norm(side)
        grid = np.indices(rows_box.shape).reshape(3, -1).T + lo
        cost = (straight * np.abs((grid - ca) @ side)).reshape(rows_box.shape)
    order = rows_box[nodes]
    ia = int(np.flatnonzero(order == int(a))[0])
    ib = int(np.flatnonzero(order == int(b))[0])
    dist, pred = dijkstra(_graph(e, rows_box, nodes, cost=cost), indices=ia, return_predecessors=True)
    if not np.isfinite(dist[ib]):
        n = int(np.abs(cb - ca).max()) * 2 + 2
        line = np.rint(ca[None] + (cb - ca)[None] * np.linspace(0, 1, n)[:, None]).astype(np.int64)
        rows = e.links[tuple(torch.as_tensor(line, device=e.device).T)].long().cpu().numpy()
        rows = rows[rows >= 0]
        return np.array([r for i, r in enumerate(rows) if i == 0 or r != rows[i - 1]], np.int64)
    path, k = [], ib
    while k >= 0:
        path.append(order[k])
        k = pred[k]
    return np.asarray(path[::-1], np.int64)


def surface_polygon(e, loop, anchors, view_dir, surface, reach=8):
    """Voxels of the surface patch bounded by the closed surface path `loop` (rows in order, the last joined to the
    first) through the clicked `anchors`. The path voxels are all selected (a continuous boundary); the inside is
    decided without connectivity: a plane is fitted through the anchors (the view direction `view_dir`, grid axes, when they lie
    on a line), the path projected onto it is the polygon, and every surface voxel whose projection falls inside it and
    whose height above the plane is within `reach` voxels of the path's heights is inside (bumps such as studs are
    covered, a surface underneath is not). Fragments not connected to the path or to the plane are dropped, and the
    allocated non-surface voxels under the result and inside the boundary are added (the renderer interpolates them into
    its colour)."""
    from matplotlib.path import Path as Polygon
    from scipy.sparse.csgraph import connected_components

    loop = np.asarray(loop, np.int64)
    a_ = e.coords[torch.as_tensor(np.asarray(anchors, np.int64), device=e.device)].cpu().numpy().astype(np.float64)
    pc = e.coords[torch.as_tensor(loop, device=e.device)].cpu().numpy().astype(np.float64)
    centre = a_.mean(0)
    _, sv, vt = np.linalg.svd(a_ - centre)
    if len(a_) >= 3 and sv[1] > 1e-3 * max(sv[0], 1.0):
        normal = vt[2]
    else:
        normal = np.asarray(view_dir, np.float64) / np.linalg.norm(view_dir)
    u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    polygon = Polygon(np.stack([(pc - centre) @ u, (pc - centre) @ v], 1))
    hp = (pc - centre) @ normal
    rows_box, lo = box_rows(e, pc.min(0) - reach - 2, pc.max(0) + reach + 2)
    valid = rows_box >= 0
    nodes = valid.copy()
    nodes[valid] = surface[torch.as_tensor(rows_box[valid], device=e.device)].cpu().numpy()
    g = np.argwhere(nodes) + lo
    h = (g - centre) @ normal
    flat = np.stack([(g - centre) @ u, (g - centre) @ v], 1)
    take = (h >= hp.min() - reach) & (h <= hp.max() + reach) & polygon.contains_points(flat)
    keep = np.zeros_like(nodes)
    keep[nodes] = take
    keep[tuple((pc.astype(np.int64) - lo).T)] = True  # the boundary path itself
    count, part = connected_components(_graph(e, rows_box, keep), directed=False)
    kg = np.argwhere(keep) + lo  # the same order as the graph nodes
    kh = (kg - centre) @ normal
    on_path = np.zeros_like(keep)
    on_path[tuple((pc.astype(np.int64) - lo).T)] = True
    anchored = np.zeros(count, bool)  # parts that contain path voxels or reach the plane through the anchors
    np.logical_or.at(anchored, part, on_path[keep] | (np.abs(kh) <= 2.0))
    picked = rows_box[keep][anchored[part]]
    mask = torch.zeros(e.capacity, dtype=torch.bool, device=e.device)
    mask[torch.as_tensor(picked, device=e.device)] = True
    surface_count = int(mask.sum())
    # the allocated non-surface voxels right under the patch (the renderer interpolates them into its colour): within
    # `depth` voxels below it along the normal and inside the boundary, never beside it
    depth = 2
    sign = -1.0 if normal @ np.asarray(view_dir, np.float64) > 0 else 1.0  # normal pointing out of the surface
    pg = e.coords[mask].cpu().numpy().astype(np.float64)
    under_box, ulo = box_rows(e, pg.min(0) - depth - 1, pg.max(0) + depth + 1)
    allocated = under_box >= 0
    ug = np.argwhere(allocated) + ulo
    urows = under_box[allocated]
    not_surface = ~surface[torch.as_tensor(urows, device=e.device)].cpu().numpy()
    uh = sign * ((ug - centre) @ normal)
    top = sign * hp
    inside_flat = polygon.contains_points(np.stack([(ug - centre) @ u, (ug - centre) @ v], 1))
    below = (uh <= top.max() + 0.5) & (uh >= top.min() - reach - depth)
    near = np.zeros(len(urows), bool)
    if inside_flat.any():
        from scipy.spatial import cKDTree

        d = cKDTree(pg).query(ug[inside_flat], workers=8)[0]
        near[np.flatnonzero(inside_flat)] = d <= depth * 1.75
    under = urows[not_surface & inside_flat & below & near]
    mask[torch.as_tensor(under, device=e.device)] = True
    # consistent columns along the outward normal: a voxel under an unselected surface voxel is dropped (it would show
    # through at the edge), except on the path, where the surface voxels above are added (the boundary stays visible)
    out = torch.as_tensor(np.rint(sign * normal).astype(np.int64), device=e.device)
    on_path = torch.zeros_like(mask)
    on_path[torch.as_tensor(loop, device=e.device)] = True
    for _ in range(reach + depth + 1):
        rows = torch.nonzero(mask)[:, 0]
        q = (e.coords[rows] + out).clamp(torch.zeros(3, dtype=torch.long, device=e.device), e.shape - 1)
        above = e.links[q[:, 0], q[:, 1], q[:, 2]].long()
        open_ = (above >= 0) & surface[above.clamp_min(0)] & ~mask[above.clamp_min(0)]
        if not open_.any():
            break
        add = open_ & on_path[rows]
        mask[above[add]] = True
        on_path[above[add]] = True
        mask[rows[open_ & ~on_path[rows]]] = False
    return mask, dict(surface=surface_count, voxels=int(mask.sum()), path=int(len(np.unique(loop))))


# --- edit operations ---


def rule_d(colour, mean_r):
    """Rule D brightness of one target colour for a selection with mean R `mean_r`."""
    c = np.asarray(colour, float).clip(1e-3, None)
    mean_r = np.asarray(mean_r, float)
    by_mean = c * float(np.clip(mean_r.mean(), 0.3, 0.75)) / c.mean()
    lo, hi = (float(P.luminance(np.full(3, v))) for v in (0.3, 0.75))
    by_luma = P.scale_to_luminance(c, float(np.clip(P.luminance(mean_r), lo, hi)))
    return by_mean if by_mean.mean() <= by_luma.mean() else by_luma


def srgb_to_lab(rgb):
    """CIE Lab (D65) of sRGB-encoded colours (torch, ..., 3)."""
    c = rgb.clamp(0, 1)
    c = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], device=c.device)
    xyz = (c @ m.T) / torch.tensor([0.95047, 1.0, 1.08883], device=c.device)
    f = torch.where(xyz > (6 / 29) ** 3, xyz.clamp_min(1e-12) ** (1 / 3), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


SIMILARITY = {  # appearance selection: distance and the distance of a tolerance of 100 %
    'chroma': 0.15,  # colour only: chromaticity c / (r + g + b), invariant to the scalar shading S
    'lab': 50.0,  # colour and brightness: CIE Lab difference (dE76)
}


def similarity(colours, reference, mode='chroma', tolerance=0.3):
    """Soft similarity in [0, 1] of colours (N x 3) to a reference colour: 1 up to half the tolerance distance, 0.5 at
    the tolerance, 0 beyond 1.5 times it (smooth); tolerance in [0, 1] of SIMILARITY[mode]."""
    reference = torch.as_tensor(reference, dtype=torch.float32, device=colours.device)[None]
    if mode == 'chroma':
        a = colours / colours.sum(1, keepdim=True).clamp_min(1e-4)
        b = reference / reference.sum(1, keepdim=True).clamp_min(1e-4)
    else:
        a, b = srgb_to_lab(colours), srgb_to_lab(reference)
    d = (a - b).norm(dim=1)
    t = max(float(tolerance), 1e-3) * SIMILARITY[mode]
    x = ((d - 0.5 * t) / t).clamp(0, 1)
    return 1 - x * x * (3 - 2 * x)


def recolour_soft(e, rows, weights, colour, brightness='rule_d', texture=True, level=None):
    """Recolour with soft edges: R' = R + w (R_recolour - R), and the residual moved towards gray by the same w (a
    voxel half inside the selection changes half way)."""
    rows = torch.as_tensor(rows, device=e.device).long()
    w = torch.as_tensor(weights, device=e.device).float().clamp(0, 1)
    changes, info = recolour(e, rows, colour, brightness, texture, level)
    target = changes[0][2].exp() * e.K
    r = e.reflectance(rows)
    out = [('albedo', rows, e.rho(r + w[:, None] * (target - r)))]
    if e.gray is not None and not e.gray.empty:
        current = e.gray.data[rows]
        gray = e.gray.coefficients(rows)
        out.append(('residual', rows, current + w[:, None].to(current.dtype) * (gray - current)))
    return out, dict(info, residual='refit', soft=True, soft_voxels=int(((w > 0) & (w < 1)).sum()))


def recolour(e, rows, colour, brightness='rule_d', texture=True, level=None):
    """R' = c L(R) / L(mean R) (L the channel mean; the brightness texture kept), with the mean taken per material
    (`level`, default the alignment level) of the selection: a selection over several materials (e.g. a polygon)
    gives each of them the target colour on average, as recolouring each material on its own would; unlabelled voxels
    count with the material they inherit. brightness 'rule_d' scales the target to each material's brightness."""
    rows = torch.as_tensor(rows, device=e.device).long()
    r = e.reflectance(rows)
    level = level_key(level if level is not None else e.meta['align_level'])
    material = e.labels['material'][level][e.owner[rows].clamp_min(0)]
    material = torch.where(e.owner[rows] >= 0, material, torch.full_like(material, -1))
    new = torch.empty_like(r)
    groups = []
    for m in torch.unique(material).tolist():
        part = material == m
        mean = e.mean_reflectance(rows[part])
        c = rule_d(colour, mean.cpu().numpy()) if brightness == 'rule_d' else np.asarray(colour, float)
        c = torch.as_tensor(c, dtype=torch.float32, device=e.device)
        new[part] = c[None] * (r[part].mean(1, keepdim=True) / mean.mean().clamp_min(1e-6)) if texture else c[None]
        groups.append(dict(material=int(m), voxels=int(part.sum()), mean_r=mean.tolist(), target=c.tolist()))
    info = dict(
        level=level,
        materials=groups,
        mean_r=e.mean_reflectance(rows).tolist(),
        target=groups[0]['target'] if len(groups) == 1 else list(map(float, colour)),
        over_one=float((new.max(1).values > 1).float().mean()),
    )
    return [('albedo', rows, e.rho(new))], info


def project(e, cam, rows):
    """Pixel coordinates (centres at integers) and camera depth of voxel centres in an igrid.model camera."""
    p = e.grid_to_world(e.coords[rows])
    c2w = cam.c2w.float()
    q = (p - c2w[:3, 3]) @ c2w[:3, :3]
    z = q[:, 2]
    zs = torch.where(z.abs() < 1e-9, torch.full_like(z, 1e-9), z)
    return (cam.fx_val * q[:, 0] / zs + cam.cx_val - 0.5), (cam.fy_val * q[:, 1] / zs + cam.cy_val - 0.5), z


def texture_colours(e, rows, image, cam=None, projection='view', fit='cover', scale=1.0, rotate=0.0, flip=False):
    """Image colour per member voxel (NaN: unchanged, outside a contained picture)."""
    coords = e.coords[rows].cpu().numpy()
    weight = e.weight[rows].cpu().numpy()
    if projection == 'pca':
        colours, info = P.texture_pca(coords, image, dict(scale=scale, rotate=rotate, flip=flip, fit=fit))
        return colours, info
    px, py, z = (v.cpu().numpy().astype(np.float64) for v in project(e, cam, rows))
    valid = np.isfinite(px) & np.isfinite(py) & (z > 0)
    if not valid.any():
        raise ValueError('the selection is behind the camera')
    (x0, x1), (y0, y1) = np.percentile(px[valid], [0.5, 99.5]), np.percentile(py[valid], [0.5, 99.5])
    filtered, mapping = P.place(image, max(x1 - x0, 1.0), max(y1 - y0, 1.0), scale, (0.0, 0.0), rotate, flip, None, fit)
    x, y = mapping(px - (x0 + x1 - 1) / 2, py - (y0 + y1 - 1) / 2)
    colours = np.zeros((len(px), 3))
    colours[valid] = P.bilinear(filtered, x[valid], y[valid], 'reflect')
    framed = np.zeros(len(px), bool)
    if fit == 'contain':
        fh, fw = filtered.shape[:2]
        framed = valid & ((x < -0.5) | (x > fw - 0.5) | (y < -0.5) | (y > fh - 0.5))
    colours, info = P.fill(coords, colours, valid, weight, device=str(e.device))
    colours[framed] = np.nan
    return colours, info | dict(pixel_box=[float(x0), float(y0), float(x1), float(y1)], voxels=int(len(rows)))


def texture(
    e, rows, image, cam=None, projection='view', fit='cover', scale=1.0, rotate=0.0, flip=False, brightness='image'
):
    colours, info = texture_colours(e, rows, image, cam, projection, fit, scale, rotate, flip)
    return _paint(e, rows, colours, brightness, info)


def _paint(e, rows, colours, brightness, info):
    weight = e.weight[rows].cpu().numpy()
    mean = e.mean_reflectance(rows).cpu().numpy()
    painted, record = P.brightness_match(colours, weight, mean, brightness)
    keep = np.isnan(painted).any(1)
    painted[keep] = 1.0
    new = e.rho(torch.as_tensor(painted, device=e.device).float())
    keep_t = torch.as_tensor(keep, device=e.device)
    current = e.fields['albedo'][rows]
    new = torch.where(keep_t[:, None], current, new)
    return [('albedo', rows[~keep_t], new[~keep_t])], info | record


def shading_scale(e, rows, factor):
    if factor <= 0:
        raise ValueError('the shading factor must be positive')
    return [('shading', rows, e.fields['shading'][rows] + math.log(factor))], dict(factor=float(factor))


def shading_set(e, rows, value):
    """S' = value for every row (e.g. the mean shading of other voxels, assigned to the selection)."""
    if value <= 0:
        raise ValueError('the shading value must be positive')
    new = e.ell(torch.full((len(rows), 1), float(value), device=e.device))
    return [('shading', rows, new)], dict(value=float(value))


def mean_shading(e, rows):
    """Observation-weighted mean S of rows (the shading counterpart of Editor.mean_reflectance)."""
    w = e.weight[rows]
    return float((w * e.shading(rows).double()).sum() / w.sum())


def gray_layer(layer):
    """R changes of a layer make the residual of their voxels gray (igrid.edit.scene.GrayResidual), except the
    decomposition corrections (info residual = 'refit': they carry their own residual change)."""
    return layer.get('info', {}).get('residual') != 'refit'


def correct(e, rows, colour):
    """Decomposition correction: R' = c, S' = S L(R)/L(c) (L the channel
    mean) keeps the brightness, and the colour a scalar S cannot hold, delta = S (R - c L(R)/L(c)), moves into the
    residual (refitted per voxel and channel), so R'S' + Re' = RS + Re in every direction up to the fit and the tanh
    bound: the rendering stays, only the decomposition changes."""
    c = torch.as_tensor(colour, dtype=torch.float32, device=e.device).clamp_min(1e-3)
    r, s = e.reflectance(rows), e.shading(rows)
    ratio = r.mean(1) / c.mean()
    changes = [
        ('albedo', rows, e.rho(c.expand(len(rows), 3))),
        ('shading', rows, e.fields['shading'][rows] + ratio.clamp_min(1e-6).log()[:, None]),
    ]
    info = dict(colour=[round(float(v), 4) for v in c], residual='refit')
    if e.gray is not None and not e.gray.empty:
        delta = s[:, None] * (r - c[None] * ratio[:, None])
        coefficients, clipped, rms = e.gray.refit(rows, delta)
        changes.append(('residual', rows, coefficients))
        info.update(residual_clipped_share=clipped, residual_fit_rms=rms)
    return changes, info


def polyline_side(points, xy):
    """Side (+1 / -1) of pixel points `xy` (N, 2 torch) relative to the polyline `points` (pixels), whose first and
    last segments are extended to infinity: the sign of the cross product with the nearest segment."""
    q = torch.as_tensor(np.asarray(points, np.float32), device=xy.device)
    a, b = q[:-1], q[1:]
    ab = b - a
    t = ((xy[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)
    lo = torch.zeros(len(a), device=xy.device)
    hi = torch.ones(len(a), device=xy.device)
    lo[0], hi[-1] = -float('inf'), float('inf')  # extended ends
    t = torch.maximum(torch.minimum(t, hi[None]), lo[None])
    d = (xy[:, None] - (a[None] + t[..., None] * ab[None])).norm(dim=-1)
    k = d.argmin(1)
    rel = xy - a[k]
    cross = ab[k, 0] * rel[:, 1] - ab[k, 1] * rel[:, 0]
    return torch.where(cross >= 0, 1, -1).to(torch.int8)


PLANE_MIN_PIECE = 32  # plane cut: visible parts below this many voxels (specks of the shell) join the nearest piece


def plane_pieces(e, candidates, planes, solid=0.1):
    """Pieces of the candidate voxels (mask) cut by finite planes: each plane (centre, rotation, width, height: world
    centre, rotation columns = in-plane axes u, v and normal n, size in world units) is a rectangular knife of one
    voxel thickness, the knives of several planes are joined. The visible candidates (density > `solid`; a selection
    with inherited unlabelled voxels is mostly a near-empty halo around the surface, which would join the two sides
    around a plane's edge) without the knives split into 6-connected parts, parts below PLANE_MIN_PIECE voxels being
    specks; every other candidate (knife, halo, specks) joins the nearest part, on its own side of the plane when it
    lies within a rectangle's footprint (the nearest such plane). Returns (labels: int32 per row, 0 outside the
    candidates, pieces 1..; info: pieces, voxels, knife, split = some visible part connected before the cut is now in
    two pieces)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from igrid.train.materials import coordinate_edges

    labels = torch.zeros(e.capacity, dtype=torch.int32, device=e.device)
    rows = torch.nonzero(candidates)[:, 0]
    info = dict(pieces=0, voxels=int(len(rows)), knife=0, split=False)
    if not len(rows):
        return labels, info
    g = e.coords[rows].float()
    base = e.grid_to_world(g)
    neighbours = [e.grid_to_world(g + torch.eye(3, device=e.device)[i]) - base for i in range(3)]
    knife = torch.zeros(len(rows), dtype=torch.bool, device=e.device)
    sides, footprints, distance = [], [], []
    for centre, rotation, width, height in planes:
        rot = torch.as_tensor(np.asarray(rotation, np.float32), device=e.device)
        q = (base - torch.as_tensor(np.asarray(centre, np.float32), device=e.device)) @ rot
        n = rot[:, 2]
        # half thickness: half of the largest step of the signed distance between 6-neighbours (no 6-connected leak)
        step = torch.stack([(d @ n).abs() for d in neighbours]).max(0).values
        footprint = (q[:, 0].abs() <= width / 2) & (q[:, 1].abs() <= height / 2)
        knife |= footprint & (q[:, 2].abs() <= 0.5 * step)
        sides.append((q[:, 2] >= 0).cpu().numpy())
        footprints.append(footprint.cpu().numpy())
        distance.append(torch.where(footprint, q[:, 2].abs(), torch.full_like(q[:, 2], np.inf)).cpu().numpy())
    knife = knife.cpu().numpy()
    sides, footprints = np.stack(sides), np.stack(footprints)
    owner = np.argmin(np.stack(distance), 0)  # the nearest plane whose footprint holds the voxel
    within = footprints.any(0)
    visible = (e.fields['density'][rows, 0] > solid).cpu().numpy()
    if not visible.any():
        visible[:] = True
    coords = g.long().cpu().numpy()

    def parts(mask):
        index = np.nonzero(mask)[0]
        u, v = coordinate_edges(coords[index])
        graph = coo_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(len(index), len(index)))
        return index, connected_components(graph, directed=False)[1]

    core = visible & ~knife
    index, part = parts(core)
    if len(index):  # specks: only parts of PLANE_MIN_PIECE voxels or more stay (at least the largest)
        size = np.bincount(part)
        keep = (size >= PLANE_MIN_PIECE) | (size == size.max())
        core[index[~keep[part]]] = False
        index, part = index[keep[part]], part[keep[part]]
    out = np.zeros(len(coords), np.int64)
    out[index] = part + 1
    rest = np.nonzero(~core)[0]
    if len(index) and len(rest):
        near = cKDTree(coords[index]).query(coords[rest], workers=8)[1]
        out[rest] = out[index[near]]
        for k in range(len(sides)):  # within a footprint: the nearest part on the same side of that plane
            for s in (True, False):
                todo = rest[within[rest] & (owner[rest] == k) & (sides[k][rest] == s)]
                pool = index[sides[k][index] == s]
                if len(todo) and len(pool):
                    out[todo] = out[pool[cKDTree(coords[pool]).query(coords[todo], workers=8)[1]]]
    elif not len(index):
        out[:] = 1
    _, out = np.unique(out, return_inverse=True)
    labels[rows] = torch.as_tensor(out + 1, dtype=torch.int32, device=e.device)
    # split: the kept voxels (visible, not knife, not specks) of a part connected before the cut lie in more than
    # one piece now
    vis_index, before = parts(visible)
    kept = core[vis_index]
    pairs = np.unique(np.stack([before[kept], out[vis_index[kept]]], 1), axis=0)
    info.update(pieces=int(out.max() + 1), knife=int(knife.sum()), split=bool(len(pairs) > len(np.unique(pairs[:, 0]))))
    return labels, info


def split_sides(e, cam, candidates, points):
    """Side (+1 / -1; 0 outside `candidates` or behind the camera) of every voxel: the surface swept by the drawn
    polyline (pixels of `cam`) along the view rays splits the selection at every depth, connected or not."""
    sides = torch.zeros(e.capacity, dtype=torch.int8, device=e.device)
    rows = torch.nonzero(candidates)[:, 0]
    if not len(rows) or len(points) < 2:
        return sides
    x, y, z = project(e, cam, rows)
    side = polyline_side([(px - 0.5, py - 0.5) for px, py in points], torch.stack([x, y], 1))
    sides[rows[z > 0]] = side[z > 0]
    return sides


def new_material(e, rows):
    """The labelled voxels of `rows` become one new material and one new region at every level; the unlabelled voxels
    of `rows` inherit from the nearest of them (owner), so the new material covers the whole selection."""
    from scipy.spatial import cKDTree

    rows = torch.as_tensor(rows, device=e.device).long()
    own = e.own[rows]
    position = torch.unique(own[own >= 0])
    if not len(position):
        raise ValueError('The selection has no labeled voxels')
    ids = {}
    for kind in ('material', 'region'):
        ids[kind] = [int(e.labels[kind][k].max()) + 1 for k in e.levels]
    new = torch.tensor(ids['material'] + ids['region'], device=e.device).expand(len(position), -1).clone()
    info = dict(material=dict(zip(e.levels, ids['material'])), region=dict(zip(e.levels, ids['region'])))
    changes = [('labels', position, new)]
    inside = torch.zeros(e.capacity, dtype=torch.bool, device=e.device)
    inside[rows] = True
    moved = torch.zeros(len(e.label_rows), dtype=torch.bool, device=e.device)
    moved[position] = True
    unlabelled = rows[own < 0]  # inside: inherit from the nearest new-material voxel
    owners, targets = [], []
    if len(unlabelled):
        tree = cKDTree(e.coords[e.label_rows[position]].cpu().numpy())
        nearest = tree.query(e.coords[unlabelled].cpu().numpy(), workers=8)[1]
        owners.append(unlabelled)
        targets.append(position[torch.as_tensor(nearest, device=e.device)])
    # outside, unlabelled, inheriting from a voxel that moved: the nearest labelled voxel that did not move
    outside = torch.nonzero((e.own < 0) & ~inside & (e.owner >= 0))[:, 0]
    outside = outside[moved[e.owner[outside]]]
    if len(outside):
        c = e.coords[outside]
        lo, hi = c.min(0).values - 16, c.max(0).values + 16
        keep_rows = e.label_rows[~moved]
        kc = e.coords[keep_rows]
        local = ((kc >= lo) & (kc <= hi)).all(1)
        candidates = torch.nonzero(~moved)[:, 0][local]
        if len(candidates):
            tree = cKDTree(e.coords[e.label_rows[candidates]].cpu().numpy())
            nearest = tree.query(c.cpu().numpy(), workers=8)[1]
            owners.append(outside)
            targets.append(candidates[torch.as_tensor(nearest, device=e.device)])
    if owners:
        changes.append(('owner', torch.cat(owners), torch.cat(targets)))
    return changes, info


def density_scale(e, rows, factor):
    return [('density', rows, e.fields['density'][rows] * float(factor))], dict(factor=float(factor))


def delete(e, rows):
    return [('density', rows, torch.zeros(len(rows), 1, device=e.device))], dict()


FRAGMENT_CONTACT = 0.5  # attached fragment: at least this share of a region's solid voxels touches the deleted part
FRAGMENT_SOLID = 0.1  # solid voxel: density > this (the surface rule of the bundle)


@torch.no_grad()
def attached_fragments(e, rows, level=None, contact=FRAGMENT_CONTACT):
    """Regions (at `level`, default the alignment level; inherited labels) attached to the part `rows` that is being
    deleted: at least `contact` of the region's solid voxels outside `rows` are 26-neighbours of a solid voxel of
    `rows`. These are pieces of the part that clustering put into small regions of their own (lego bucket: 67
    regions, at most 297 solid voxels each, contact 0.5-1.0; the kept parts next to it have contact <= 0.11); left
    in place they show as debris once the part is gone. Returns all their rows outside `rows` (any density) and info."""
    level = level_key(level if level is not None else e.meta['align_level'])
    rows = torch.as_tensor(rows, device=e.device).long()
    solid = e.fields['density'][:, 0] > FRAGMENT_SOLID
    inside = torch.zeros(e.capacity, dtype=torch.bool, device=e.device)
    inside[rows] = True
    empty = dict(regions=0, voxels=0, solid=0, contact=contact, level=level)
    seeds = rows[solid[rows]]
    if not len(seeds):
        return rows[:0], empty
    offsets = torch.as_tensor(NEIGHBOURS26, device=e.device)
    touching = []
    for lo in range(0, len(seeds), 1 << 18):
        p = (e.coords[seeds[lo : lo + (1 << 18)]][:, None] + offsets[None]).reshape(-1, 3)
        ok = ((p >= 0) & (p < e.shape)).all(1)
        link = e.links[p[ok, 0], p[ok, 1], p[ok, 2]].long()
        touching.append(link[link >= 0])
    touching = torch.unique(torch.cat(touching))
    touching = touching[solid[touching] & ~inside[touching]]
    if not len(touching):
        return rows[:0], empty
    region = e.labels['region'][level][e.owner]  # every voxel's (inherited) region
    size = int(region.max()) + 1
    total = torch.bincount(region[solid & ~inside], minlength=size)
    near = torch.bincount(region[touching], minlength=size)
    hit = (near > 0) & (near >= contact * total)
    extra = torch.nonzero(hit[region] & ~inside)[:, 0]
    info = dict(
        regions=int(hit.sum()), voxels=int(len(extra)), solid=int(solid[extra].sum()), contact=contact, level=level
    )
    return extra, info


def voxel_set(e, row, rgb, s, sigma):
    rows = torch.tensor([int(row)], device=e.device)
    return [
        ('albedo', rows, e.rho(torch.as_tensor([rgb], dtype=torch.float32))),
        ('shading', rows, e.ell(torch.tensor([[float(s)]]))),
        ('density', rows, torch.tensor([[float(sigma)]])),
    ], dict(voxel=int(row))


def load_image(data):
    """Float RGB image in [0, 1] from a path or encoded bytes."""
    import io

    from PIL import Image

    image = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data).convert('RGB')
    return np.asarray(image, dtype=np.float64) / 255.0


# --- screenshots ---


def screenshot(
    e,
    cam,
    out,
    mode,
    selection_coverage=None,
    style=None,
    extras=(),
    lines=None,
    record=None,
    level=None,
    kind='material',
):
    """Write <mode>.png (clean), <mode>_highlight.png and selection_mask.png (when there is a selection), extra
    component images, and shot.json (camera, size, display settings) into the folder `out`."""
    from PIL import Image

    from igrid.edit import gui

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save = lambda name, image: Image.fromarray((np.clip(np.asarray(image), 0, 1) * 255 + 0.5).astype(np.uint8)).save(
        out / name
    )
    image = e.display(cam, mode, level, kind)[0]
    save(f'{mode}.png', image)
    written = [f'{mode}.png']
    style = style or {}
    if selection_coverage is not None:
        lit = (
            gui.highlight(
                image,
                selection_coverage,
                style.get('colour', (1.0, 0.2, 0.6)),
                style.get('alpha', 0.45),
                style.get('outline', 2),
                style.get('outline_colour'),
            )
            .cpu()
            .numpy()
        )
        if lines:
            for segments, colour in lines:
                lit = gui.draw_lines(lit, cam, segments, colour, style.get('box_width', 2))
        save(f'{mode}_highlight.png', lit)
        save('selection_mask.png', np.repeat(selection_coverage.cpu().numpy()[..., None], 3, -1))
        written += [f'{mode}_highlight.png', 'selection_mask.png']
    for extra in extras:
        if extra != mode:
            save(f'{extra}.png', e.display(cam, extra, level, kind)[0])
            written.append(f'{extra}.png')
    info = dict(
        files=written,
        mode=mode,
        width=int(cam.width),
        height=int(cam.height),
        c2w=cam.c2w.detach().cpu().numpy().tolist(),
        fx=float(cam.fx_val),
        fy=float(cam.fy_val),
        bundle=str(e.bundle.path),
        layers=[l['name'] for l in e.layers if l['enabled']],
        **(record or {}),
    )
    (out / 'shot.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n')
    return out


if __name__ == '__main__':
    main()
