"""A trained run loaded for rendering (igrid.render): model (final.npz), nested labels (labels.npz) and test cameras,
and the gray residual of reflectance edits (GrayResidual, used by the editor).

Voxel picking: a pixel maps to the labelled voxel at the renderer's weighted mean position along its ray.
"""

from pathlib import Path

import numpy as np

ORBIT_VIEWS = 225  # Plenoxels spiral: two sweeps of 225 views = 450 frames = 15 s
ENCODE_EPS = 0.02
SPHERE = 512  # GrayResidual: directions of the least-squares refit (Fibonacci sphere)
CLIP = 0.999  # GrayResidual: tanh bound of the refitted residual
GRAY_BATCH = 65536


def fibonacci_sphere(n):
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    phi = np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


class GrayResidual:
    """Residual of reflectance-edited voxels: the residual of an edited voxel is
    replaced by its achromatic part, Re'(d) = mean_c Re_c(d) (1, 1, 1) in every direction d, so the colour that the
    residual added to compensate the old reflectance (e.g. the cyan that desaturates a too saturated yellow R) does not
    stay on the new colour; brightness and view dependence of the residual are kept. The basis coefficients are refitted
    by least squares of atanh(Re' / scale) on SPHERE directions (fit error ~1e-3 in activated units). Keeps the
    original residual; gray coefficients are computed once per voxel when first needed.
      sync(albedo, original): residual = original, then gray on every row whose log R differs from `original`;
      blend(rows, w): residual of rows = original + w (gray - original) (crossfades), after sync;
      reset(): the original residual."""

    def __init__(self, grid):
        import torch

        self.grid = grid
        self.data = grid.residual_data.data
        self.original = self.data.detach().clone()
        self.gray = torch.empty_like(self.original)
        self.done = torch.zeros(len(self.original), dtype=torch.bool, device=self.original.device)
        self.pinv = self.basis = None
        # a model without residual (RESIDUAL_ABLATION=none, mode 8: empty storage): nothing to make gray
        self.empty = self.data.numel() == 0

    def bases(self):
        """Residual basis on the SPHERE directions and its pseudo-inverse (computed once)."""
        import torch

        if self.basis is None:
            grid = self.grid
            dirs = torch.as_tensor(fibonacci_sphere(SPHERE), device=self.data.device, dtype=torch.float32)
            start, dim = grid.residual_basis_start, grid.residual_basis_dim
            self.basis = grid.component_bases(dirs)[:, start : start + dim].float()
            self.pinv = torch.linalg.pinv(self.basis.double()).float()
        return self.basis, self.pinv

    def refit(self, rows, delta):
        """Coefficients of `rows` (from the current residual) refitted so that the activated residual gains `delta`
        (rows x 3, view independent) in every direction: least squares of atanh(tanh(z(d)) + delta / scale) on SPHERE
        directions. Returns the coefficients, the share of samples
        clipped at CLIP and the fit RMS (activated units)."""
        return self.transform(rows, lambda re, lo, hi: re + delta[lo:hi, :, None].float())

    def transform(self, rows, fn):
        """Coefficients of `rows` refitted to fn(Re, lo, hi): Re the current activated residual of rows[lo:hi]
        (v x 3 x SPHERE directions, units of the rendered colour), the result the new residual in the same units
        (least squares of atanh(new / scale) on SPHERE directions). Returns the coefficients, the share of samples
        clipped at CLIP and the fit RMS (activated units)."""
        import torch

        basis, pinv = self.bases()
        dim, scale = self.grid.residual_basis_dim, float(self.grid.residual_scale)
        out = torch.empty_like(self.data[rows])
        clipped = total = 0
        sq = 0.0
        for lo in range(0, len(rows), GRAY_BATCH):
            r = rows[lo : lo + GRAY_BATCH]
            z = torch.einsum('vcb,kb->vck', self.data[r].float().view(-1, 3, dim), basis)
            target = fn(scale * torch.tanh(z), lo, lo + len(r)) / scale
            clipped += int((target.abs() > CLIP).sum())
            total += target.numel()
            target = target.clamp(-CLIP, CLIP)
            new = torch.einsum('vck,bk->vcb', torch.atanh(target), pinv)
            fit = torch.tanh(torch.einsum('vcb,kb->vck', new, basis))
            sq += float(((fit - target) ** 2).sum()) * scale**2
            out[lo : lo + GRAY_BATCH] = new.reshape(len(r), -1).to(out.dtype)
        return out, clipped / max(total, 1), (sq / max(total, 1)) ** 0.5

    def coefficients(self, rows):
        import torch

        rows = torch.as_tensor(rows, device=self.data.device).long()
        todo = rows[~self.done[rows]].unique()
        if len(todo):
            grid = self.grid
            self.bases()
            dim = grid.residual_basis_dim
            for lo in range(0, len(todo), GRAY_BATCH):
                r = todo[lo : lo + GRAY_BATCH]
                z = torch.einsum('vcb,kb->vck', self.original[r].float().view(-1, 3, dim), self.basis)
                gray = torch.tanh(z).mean(1, keepdim=True).expand(-1, 3, -1)  # achromatic residual / residual_scale
                new = torch.einsum('vck,bk->vcb', torch.atanh(gray.clamp(-CLIP, CLIP)), self.pinv)
                self.gray[r] = new.reshape(len(r), -1).to(self.gray.dtype)
            self.done[todo] = True
        return self.gray[rows]

    def reset(self):
        self.data.copy_(self.original)

    def sync(self, albedo, original):
        import torch

        if self.empty:
            return
        self.reset()
        changed = torch.nonzero((albedo != original).any(1)).flatten()
        if len(changed):
            self.data[changed] = self.coefficients(changed)

    def weighted(self, rows, w):
        """Residual of rows = original + w (gray - original), w a tensor per row."""
        if self.empty:
            return
        rows = rows.long()
        w = w.to(self.original.dtype)[:, None]
        self.data[rows] = (1 - w) * self.original[rows] + w * self.coefficients(rows)

    def blend(self, rows, w):
        if self.empty:
            return
        rows = rows.long()
        if w >= 1:
            self.data[rows] = self.coefficients(rows)
        else:
            self.data[rows] = (1 - w) * self.original[rows] + w * self.coefficients(rows)


class RecordViews:
    """Test views of a run from its camera record (<run>/cameras.npz, igrid.render.read_cameras) with the attributes
    Scene uses of a dataset's test split: c2w, intrins.get, get_image_size, ndc_coeffs, render_c2w (the main-video
    path, used for LLFF)."""

    def __init__(self, run):
        import torch

        from igrid.render import read_cameras

        r = read_cameras(run)
        self.c2w = torch.as_tensor(r['test_c2w'])
        self._intrinsics, self._size = r['test_intrinsics'], r['test_size']
        self.ndc_coeffs = tuple(float(v) for v in r['ndc_coeffs'])
        self.render_c2w = torch.as_tensor(r['path_c2w'])
        self.intrins = self

    def get(self, key, view):
        return float(self._intrinsics[view, ('fx', 'fy', 'cx', 'cy').index(key)])

    def get_image_size(self, view):
        return int(self._size[view, 0]), int(self._size[view, 1])


class Scene:
    """Final model, labels and test cameras of one run (evaluation renderer settings)."""

    def __init__(self, dataset, scene, path, checkpoint='final.npz', data=None):
        """`path`: the run folder; `data`: a dataset scene folder replacing the recorded one."""
        import torch

        from igrid.model import SparseGrid
        from igrid.train import materials as el
        from igrid.train.pipeline import run_settings

        self.dataset, self.scene = dataset, scene
        self.path = Path(path)
        settings = run_settings(self.path, data)  # metrics.json, or the defaults of released weights
        self.cfg, self.data_path = settings['cfg'], settings['data_path']
        # checkpoint: final.npz, or fit_end.npz
        self.grid = SparseGrid.load(
            str(self.path / checkpoint), device='cuda', reflectance_interpolation='valid_corner'
        )
        self.grid.requires_grad_(False)
        el.eval_mode(self.grid)
        if dataset == 'llff':
            self.grid.opt.background_brightness = float(self.cfg['BACKGROUND_BRIGHTNESS'])
        if not self.data_path.is_dir() and (self.path / 'cameras.npz').is_file():
            self.test = RecordViews(self.path)  # dataset not on this machine: the run's camera record
        elif dataset == 'llff':
            from igrid.data import LLFFInputs

            self.test = LLFFInputs(self.data_path, self.cfg['SCALE']).test_views()
        else:
            from igrid.data import test_dataset

            self.test = test_dataset(self.data_path, self.cfg['SCALE'])
        z = np.load(self.path / 'labels.npz')
        self.levels = [float(v) for v in z['levels']]
        self.level = self.levels[-1]
        self.rows = torch.as_tensor(z['rows'], device='cuda').long()
        self.coords = z['coords'].astype(np.int64)
        self.material = {k: z[f'material_{el.level_name(k)}'] for k in self.levels}
        self.region = {k: z[f'region_{el.level_name(k)}'] for k in self.levels}
        self.original = self.grid.albedo_data.detach().clone()
        position = torch.full((self.grid.capacity,), -1, dtype=torch.long, device='cuda')
        position[self.rows] = torch.arange(len(self.rows), device='cuda')
        self.position = position

    def camera(self, view=None, pose=None):
        from igrid.data import camera

        return camera(self.test, 0 if view is None else view, pose)

    def render(self, cam):
        from igrid.render import components

        return [v.cpu().numpy() for v in components(self.grid, cam)]

    def pick(self, cam):
        """Per-pixel labelled index (into labels rows; -1: background/unlabelled) at the weighted mean position."""
        import torch

        from igrid.render import components

        grid, data = self.grid, self.grid.albedo_data.data
        stored = torch.nonzero(grid.links >= 0)
        shape = torch.tensor(grid.links.shape, device='cuda', dtype=data.dtype)
        # log R = eps * normalized coordinate; the displayed R is locally linear in it (exp and the working-space
        # transfer), calibrated per pixel with two constant paintings (0 and eps/2).
        try:
            data.zero_()
            r0 = components(grid, cam)[1]
            data.fill_(ENCODE_EPS * 0.5)
            r1 = components(grid, cam)[1]
            data[grid.links[tuple(stored.T)].long()] = (stored.to(data.dtype) / shape) * ENCODE_EPS
            values = components(grid, cam)
        finally:
            data.copy_(self.original)
        r, a = values[1], values[4][..., 0]
        mean = 0.5 * (r - r0) / (r1 - r0).clamp_min(1e-12) * shape
        index = mean.round().long()
        out = torch.full(a.shape, -1, dtype=torch.long, device='cuda')
        valid = (a > 0.5) & ((index >= 0) & (index < shape.long())).all(-1)
        # nearest labelled voxel among the 27 cells around the mean position (centre first)
        offsets = sorted(
            ((i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)), key=lambda o: sum(map(abs, o))
        )
        bound = torch.tensor(grid.links.shape, device='cuda')
        for offset in offsets:
            todo = valid & (out < 0)
            if not todo.any():
                break
            cell = index[todo] + torch.tensor(offset, device='cuda')
            inside = ((cell >= 0) & (cell < bound)).all(-1)
            found = torch.full((len(cell),), -1, dtype=torch.long, device='cuda')
            row = grid.links[tuple(cell[inside].T)].long()
            found[inside] = torch.where(row >= 0, self.position[row.clamp_min(0)], torch.full_like(row, -1))
            sub = out[todo]
            sub[found >= 0] = found[found >= 0]
            out[todo] = sub
        return out.cpu().numpy()

    def poses(self):
        if self.dataset == 'llff':
            return (
                self.test.render_c2w.numpy(),
                'Plenoxels LLFF render path (render_path_spiral, 120 frames, 2 rotations)',
            )
        from igrid.render import _auto_up_vector, build_orbit_poses, resolve_orbit_radius

        radius, _, _ = resolve_orbit_radius(None, self.test, np.zeros(3))
        poses = build_orbit_poses('spiral', ORBIT_VIEWS, -45.0, -12.0, radius, np.zeros(3), _auto_up_vector(self.test))
        return (
            poses,
            f'Plenoxels spiral, {ORBIT_VIEWS} views x 2 elevation sweeps, elevation -45 -> -12, radius {radius:.3f}',
        )
