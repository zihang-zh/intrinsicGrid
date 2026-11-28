"""Rendering of trained runs: MP4 writing and orbit camera paths, the component images (RGB, R, S, residual, opacity),
overview mosaics, material-label images, and the render.py command line (orbit videos and test-view component images
of a run)."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from igrid.data import pose_spherical
import json
import math
import time
import torch
from PIL import Image, ImageDraw
from igrid.data import camera


class Mp4VideoWriter:
    """Stream RGB frames to a browser/Windows-compatible H.264 MP4.

    FFmpeg writes into a local temporary folder (its ``faststart`` rewrite is unreliable on network file systems);
    the finished file is then copied next to the output and renamed into place.
    """

    def __init__(self, output_path, fps, width, height):
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.frame_count = 0
        self._closed = False
        # H.264 yuv420p needs even dimensions: odd frames lose their last
        # row / column in the encoder (crop filter); the frames passed in keep their size.
        crop = ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"] if self.width % 2 or self.height % 2 else []
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is required for portable H.264 MP4 output; activate the igrid Conda environment")
        self._temp_dir = tempfile.TemporaryDirectory(prefix="igrid-mp4-")
        self._partial_path = Path(self._temp_dir.name) / self.output_path.name
        self._publish_path = self.output_path.with_name(
            f".{self.output_path.stem}.{os.getpid()}.partial{self.output_path.suffix}"
        )
        bitrate = max(
            1_000_000,
            int(round(self.width * self.height * self.fps * 0.5)),
        )
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{self.width}x{self.height}",
            "-framerate",
            f"{self.fps:g}",
            "-i",
            "pipe:0",
            *crop,
            "-an",
            "-c:v",
            "libopenh264",
            "-profile:v",
            "constrained_baseline",
            "-pix_fmt",
            "yuv420p",
            "-b:v",
            str(bitrate),
            "-g",
            str(max(1, int(round(self.fps * 2.0)))),
            "-tag:v",
            "avc1",
            "-movflags",
            "+faststart",
            str(self._partial_path),
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except Exception:
            self._temp_dir.cleanup()
            raise

    def append_data(self, frame):
        if self._closed:
            raise RuntimeError("Cannot append a frame after closing the video")
        frame = np.asarray(frame)
        expected_shape = (self.height, self.width, 3)
        if frame.shape != expected_shape or frame.dtype != np.uint8:
            raise ValueError(f"Video frame must be uint8 {expected_shape}, got {frame.dtype} {frame.shape}")
        try:
            self._process.stdin.write(frame.tobytes(order="C"))
        except BrokenPipeError as exc:
            raise RuntimeError(f"FFmpeg stopped while encoding {self.output_path}") from exc
        self.frame_count += 1

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            try:
                self._process.stdin.close()
            except BrokenPipeError:
                pass
            stderr = self._process.stderr.read().decode("utf-8", errors="replace")
            returncode = self._process.wait()
            self._process.stderr.close()
            if returncode != 0:
                raise RuntimeError(
                    f"FFmpeg failed for {self.output_path} with exit code {returncode}: {stderr.strip()}"
                )
            if self.frame_count <= 0 or not self._partial_path.is_file() or self._partial_path.stat().st_size <= 0:
                raise RuntimeError(f"FFmpeg wrote no video data to {self.output_path}")
            shutil.copyfile(self._partial_path, self._publish_path)
            os.replace(self._publish_path, self.output_path)
        finally:
            self._publish_path.unlink(missing_ok=True)
            self._temp_dir.cleanup()


def build_orbit_poses(
    traj_type,
    num_views,
    elevation,
    elevation2,
    radius,
    offset,
    vec_up,
):
    """Build the Plenoxels circle/spiral path without changing pose order."""
    angles = np.linspace(-180, 180, num_views + 1)[:-1]
    if traj_type == "spiral":
        elevations = np.linspace(elevation, elevation2, num_views)
        poses = [pose_spherical(angle, ele, radius, offset, vec_up=vec_up) for ele, angle in zip(elevations, angles)]
        poses += [
            pose_spherical(angle, ele, radius, offset, vec_up=vec_up)
            for ele, angle in zip(reversed(elevations), angles)
        ]
        return np.stack(poses, axis=0)
    return np.stack(
        [pose_spherical(angle, elevation, radius, offset, vec_up=vec_up) for angle in angles],
        axis=0,
    )


def _parse_orbit_radius(raw):
    if raw is None or (isinstance(raw, str) and raw.lower() == "auto"):
        return None
    try:
        radius = float(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("orbit radius must be a positive number or 'auto'") from exc
    if not np.isfinite(radius) or radius <= 0.0:
        raise argparse.ArgumentTypeError("orbit radius must be a finite positive number or 'auto'")
    return radius


def resolve_orbit_radius(requested_radius, dset, offset):
    """Resolve a scene-scale orbit radius from the loaded camera sphere."""
    requested_radius = _parse_orbit_radius(requested_radius)
    centers = dset.c2w[:, :3, 3].detach().cpu().numpy().astype(np.float64)
    distances = np.linalg.norm(centers - np.asarray(offset)[None, :], axis=-1)
    distances = distances[np.isfinite(distances) & (distances > 0.0)]
    if not distances.size:
        raise ValueError("Dataset has no finite nonzero camera radius")
    camera_radius = {
        "min": float(distances.min()),
        "median": float(np.median(distances)),
        "max": float(distances.max()),
    }
    if requested_radius is None:
        return camera_radius["median"], "dataset_camera_median", camera_radius
    return float(requested_radius), "explicit", camera_radius


def _auto_up_vector(dset):
    up_rot = dset.c2w[:, :3, :3].cpu().numpy()
    ups = np.matmul(up_rot, np.array([0.0, -1.0, 0.0])[None, :, None])[..., 0]
    vec_up = np.mean(ups, axis=0)
    norm = np.linalg.norm(vec_up)
    if norm <= 0.0:
        raise ValueError("Could not infer a nonzero orbit up vector")
    return vec_up / norm


def albedo_paths(data, root, separate_intrinsics=False):
    """Require camera correspondence, not just matching filenames."""
    meta = json.loads((Path(data) / 'transforms_test.json').read_text())
    root = Path(root)
    from igrid.data import image_path

    if root == Path(data):
        if all(image_path(data, f).name.endswith('_rgba.png') for f in meta['frames']):
            from igrid.data import albedo_paths as native_paths

            paths = native_paths(root, meta['frames'])
            return paths, None if paths else f'Incomplete Synthetic4Relight evaluation pairs at {root}'
        paths = [image_path(data, frame).with_name('albedo.png') for frame in meta['frames']]
    else:
        paths = [root / f'test_{i:03d}' / 'albedo.png' for i in range(len(meta['frames']))]
    if not all(
        p.is_file() and p.with_name('rgba.png').is_file() and p.with_name('metadata.json').is_file() for p in paths
    ):
        return None, f'Complete albedo/RGBA/camera evaluation set unavailable at {root}'
    for i, (path, frame) in enumerate(zip(paths, meta['frames'])):
        ref = json.loads(path.with_name('metadata.json').read_text())
        pose = np.fromstring(ref['cam_transform_mat'], sep=',').reshape(4, 4)
        if not np.allclose(pose, frame['transform_matrix'], atol=1e-6, rtol=0):
            raise ValueError(f'Albedo test camera {i} does not match the RGB dataset')
        if abs(ref['cam_angle_x'] - meta['camera_angle_x']) > 1e-6 and not separate_intrinsics:
            raise ValueError(f'Albedo camera intrinsics differ at view {i}')
    return paths, None


def albedo_camera(data, view, path):
    """Use GT intrinsics when the RGB dataset was rendered with a different FOV.

    Extrinsics must already match in albedo_paths. The GT is evaluation-only.
    """
    if Path(path).name.endswith('_albedo.png'):
        # Native RGB/albedo pair uses the same transforms_test.json and size.
        return None
    ref = json.loads(Path(path).with_name('metadata.json').read_text())
    angle = float(ref['cam_angle_x'])
    if not 0 < angle < math.pi:
        raise ValueError('Invalid albedo camera field of view')
    height, width = data.get_image_size(view)
    focal = 0.5 * width / math.tan(0.5 * angle)
    rgb_focal = float(data.intrins.get('fx', view))
    if abs(focal - rgb_focal) <= 1e-3:
        return None
    cam = camera(data, view)
    cam.fx = cam.fy = focal
    return cam


@torch.no_grad()
def components(grid, cam, reflectance_scale=1.0):
    from igrid.model import Rays

    if not math.isfinite(reflectance_scale) or reflectance_scale <= 0:
        raise ValueError("Reflectance scale must be finite and positive")
    rays = cam.gen_rays()
    output = []
    for lo in range(0, len(rays.origins), 20000):
        ray = Rays(rays.origins[lo : lo + 20000], rays.dirs[lo : lo + 20000])
        rgb, r, s, re, a = grid._volume_render_cuda_with_opacity(ray)
        output.append((rgb, r / (a + 1e-8) * reflectance_scale, s / (a + 1e-8) / reflectance_scale, re / (a + 1e-8), a))
    return [torch.cat([part[j] for part in output]).reshape(cam.height, cam.width, -1) for j in range(5)]


def tile(value, label):
    value = np.asarray(value)
    if value.shape[-1] == 1:
        value = np.repeat(value, 3, axis=-1)
    pixels = np.uint8(np.clip(value, 0, 1) * 255 + 0.5)
    image = Image.new('RGB', (pixels.shape[1], pixels.shape[0] + 24), 'white')
    image.paste(Image.fromarray(pixels), (0, 24))
    ImageDraw.Draw(image).text((6, 5), label, fill='black')
    return image


def on_background(value, opacity, background=1.0):
    """Composite display-space components with model opacity, after tone mapping, on the background brightness the
    RGB is rendered with (grid.opt.background_brightness: 1 objects, 0.5 LLFF, 0 Replica), so empty rays look the same
    in every panel."""
    alpha = np.clip(opacity, 0.0, 1.0)
    background = float(background)
    return np.clip(value, 0.0, 1.0) * alpha + background - background * alpha  # background 1: bit-identical to before


def component_panels(values, background=1.0):
    rgb, r, s, re, a = values
    return [
        (rgb, 'RGB'),
        (on_background(r, a, background), 'Reflectance'),
        (on_background(s / 4, a, background), 'Shading / 4'),
        (on_background(s / (1 + s), a, background), 'Shading S/(1+S)'),
        (np.abs(re), '|Residual|'),
        (a, 'Opacity'),
    ]  # not amplified


def overview_panels(values, target, view, gt_albedo=None, background=1.0):
    items = [(target, f'GT RGB view {view}')] + component_panels(values, background)
    if gt_albedo is not None:
        items.insert(2, (np.clip(gt_albedo, 0, 1) ** (1 / 2.2), 'GT reflectance gamma 2.2'))
    return items


def mosaic(items, columns):
    images = [tile(value, label) for value, label in items]
    width, height = images[0].size
    result = Image.new('RGB', (columns * width, math.ceil(len(images) / columns) * height), 'white')
    for i, image in enumerate(images):
        result.paste(image, ((i % columns) * width, (i // columns) * height))
    return result


def overview(checkpoint, data_path, cfg, gt_root, path, reflectance_scale=1.0):
    """Overview image (path) of the checkpoint: five test views with RGB, GT and component panels (GT RGB and albedo
    are only displayed)."""
    from igrid.model import SparseGrid

    grid = SparseGrid.load(str(checkpoint), device='cuda')
    grid.eval()
    grid.requires_grad_(False)
    return overview_grid(grid, data_path, cfg, gt_root, Path(path), reflectance_scale)


def overview_grid(grid, data_path, cfg, gt_root, path, reflectance_scale=1.0):
    """The overview mosaic of a grid with the
    evaluation renderer settings; the grid's own settings are restored afterwards."""
    from igrid.data import test_dataset, gt_albedo

    started = time.perf_counter()
    test = test_dataset(data_path, cfg['SCALE'])
    paths, _ = albedo_paths(data_path, gt_root, separate_intrinsics=True)
    count = len(test.c2w)
    views = np.linspace(0, count, min(5, count), endpoint=False, dtype=int).tolist()
    images = []
    saved = (
        grid.opt.step_size,
        grid.opt.stop_thresh,
        grid.stop_thresh,
        grid.opt.near_clip,
        grid.opt.background_brightness,
    )
    grid.opt.step_size = 0.5
    grid.opt.stop_thresh = grid.stop_thresh = 1e-7
    grid.opt.near_clip = 0.0
    grid.opt.background_brightness = 1.0
    try:
        with torch.no_grad():
            for i in views:
                tensors = components(grid, camera(test, i), reflectance_scale)
                target = test.composited_gt[i]
                gt = None
                if paths is not None:
                    gt, _ = gt_albedo(paths[i], tensors[0].shape[:2])
                items = overview_panels(
                    [v.cpu().numpy() for v in tensors], target.cpu().numpy(), i, gt, grid.opt.background_brightness
                )
                separate_camera = albedo_camera(test, i, paths[i]) if paths is not None else None
                if separate_camera is not None:
                    albedo_numpy = [v.cpu().numpy() for v in components(grid, separate_camera, reflectance_scale)]
                    items[3] = (
                        on_background(albedo_numpy[1], albedo_numpy[4], grid.opt.background_brightness),
                        'Reflectance (GT albedo camera)',
                    )
                images.append(mosaic(items, len(items)))
    finally:
        (
            grid.opt.step_size,
            grid.opt.stop_thresh,
            grid.stop_thresh,
            grid.opt.near_clip,
            grid.opt.background_brightness,
        ) = saved
    picture = Image.new('RGB', (max(im.width for im in images), sum(im.height for im in images)), 'white')
    y = 0
    for image in images:
        picture.paste(image, (0, y))
        y += image.height
    picture.save(path)
    return dict(views=views, seconds=time.perf_counter() - started)


FPS = 30
SPIRAL_VIEWS = 150  # two elevation sweeps -> 300 frames = 10 s
RESIDUAL_GAIN = 1.0  # residual shown without amplification
COMPONENTS = ('rgb', 'reflectance', 'shading', 'residual', 'labels')
UNLABELLED = (0.75, 0.75, 0.75)
BOUNDARY = (0.12, 0.12, 0.12)
# Kelly's colours of maximum contrast (without white, black and the mid grey of unlabelled pixels) plus distinct extras.
PALETTE = [
    '#F3C300',
    '#875692',
    '#F38400',
    '#A1CAF1',
    '#BE0032',
    '#C2B280',
    '#008856',
    '#E68FAC',
    '#0067A5',
    '#F99379',
    '#604E97',
    '#F6A600',
    '#B3446C',
    '#DCD300',
    '#882D17',
    '#8DB600',
    '#654522',
    '#E25822',
    '#2B3D26',
    '#1CE6FF',
    '#FF34FF',
    '#00C2A0',
    '#7A4900',
    '#3B5DFF',
    '#FFB500',
    '#A30059',
]


def srgb_to_lab(rgb):
    rgb = np.asarray(rgb, np.float64)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def label_colours(material, coords):
    """Colour per material id: greedy in decreasing size, each material takes the palette colour with the largest CIELab
    distance to its already coloured voxel-adjacent materials (ties: the least used colour, then palette order)."""
    from igrid.train.materials import coordinate_edges

    count = int(material.max()) + 1
    rgb = np.array([[int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)] for c in PALETTE])
    lab = srgb_to_lab(rgb)
    us, vs = coordinate_edges(coords)
    a, b = material[us], material[vs]
    cross = a != b
    pairs = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1)[cross], axis=0)
    neighbours = [[] for _ in range(count)]
    for p, q in pairs:
        neighbours[p].append(q)
        neighbours[q].append(p)
    size = np.bincount(material, minlength=count)
    choice, used = np.full(count, -1), np.zeros(len(PALETTE), int)
    for m in np.argsort(-size, kind='stable'):
        done = [choice[n] for n in neighbours[m] if choice[n] >= 0]
        nearest = (
            np.linalg.norm(lab[:, None] - lab[done][None], axis=-1).min(1) if done else np.full(len(PALETTE), np.inf)
        )
        best = max(range(len(PALETTE)), key=lambda c: (nearest[c], -used[c], -c))
        choice[m] = best
        used[best] += 1
    return rgb[choice].astype(np.float32), dict(
        materials=count, adjacent_pairs=int(len(pairs)), colour_index=choice.tolist(), voxels=size.tolist()
    )


def label_image(index, material, colours, opacity, background=1.0):
    """Per-pixel colour from the picked labelled index (-1: none); boundaries where neighbouring labels differ; empty
    pixels (opacity <= 0.5, no label) in the background brightness of the RGB."""
    h, w = index.shape
    label = np.where(index >= 0, material[np.clip(index, 0, None)], -1)
    surface = opacity > 0.5
    out = np.full((h, w, 3), float(background), np.float32)
    out[surface & (label < 0)] = UNLABELLED
    out[label >= 0] = colours[label[label >= 0]]
    edge = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0)):
        p, q = label[: h - dy, : w - dx], label[dy:, dx:]
        cut = (p != q) & ((p >= 0) | (q >= 0))
        edge[: h - dy, : w - dx] |= cut
    out[edge] = BOUNDARY
    return out


def panels(values, gain=RESIDUAL_GAIN, background=1.0):
    """Display panels; R and S on the background brightness of the RGB (on_background)."""
    rgb, r, s, re, a = values
    return dict(
        rgb=np.clip(rgb, 0, 1),
        reflectance=on_background(r, a, background),
        shading=on_background(s / (1 + s), a, background),
        residual=np.clip(gain * np.abs(re), 0, 1) * np.clip(a, 0, 1),
    )


def residual_name(gain):
    return 'residual' if gain == RESIDUAL_GAIN else f'residual_x{gain:g}'


def to_uint8(x):
    """8-bit RGB (the scalar shading is shown as grey)."""
    x = np.broadcast_to(x, x.shape[:2] + (3,)) if x.shape[-1] == 1 else x
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def poses(scene):
    if scene.dataset == 'llff':
        return scene.poses()
    radius, _, _ = resolve_orbit_radius(None, scene.test, np.zeros(3))
    return (
        build_orbit_poses('spiral', SPIRAL_VIEWS, -45.0, -12.0, radius, np.zeros(3), _auto_up_vector(scene.test)),
        f'Plenoxels spiral, {SPIRAL_VIEWS} views x 2 elevation sweeps, elevation -45 -> -12, radius {radius:.3f}',
    )


# Camera record of a run (<run>/cameras.npz): the test cameras, the main-video path, the NDC coefficients and the up
# direction, so that the editor needs no dataset. Written by the training entries; older runs get it from their dataset
# (python -m igrid.edit.session RUN --cameras [--data DIR]).
CAMERAS_FILE = 'cameras.npz'
CAMERAS_VERSION = 1


def camera_record(test, llff):
    """Camera arrays of the test views `test` (NeRFDataset test split, or LLFFInputs.test_views() when llff)."""
    from types import SimpleNamespace

    n = len(test.c2w)
    size = np.array([test.get_image_size(i) for i in range(n)], np.int32)  # (height, width)
    intr = np.array([[float(test.intrins.get(k, i)) for k in ('fx', 'fy', 'cx', 'cy')] for i in range(n)], np.float32)
    c2w = test.c2w.detach().cpu().numpy().astype(np.float32)
    scene = SimpleNamespace(
        dataset='llff' if llff else 'object',
        test=test,
        poses=lambda: (test.render_c2w.numpy(), 'Plenoxels LLFF render path (120 frames, 2 rotations)'),
    )
    path, description = poses(scene)
    ups = c2w[:, :3, :3] @ np.array([0.0, -1.0, 0.0], np.float32)
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    ndc = np.asarray(test.ndc_coeffs, np.float32) if llff else np.array([-1.0, -1.0], np.float32)
    return dict(
        test_c2w=c2w,
        test_intrinsics=intr,
        test_size=size,
        path_c2w=np.asarray(path, np.float32),
        path_description=np.asarray(description),
        ndc_coeffs=ndc,
        up=up.astype(np.float32),
        llff=np.asarray(bool(llff)),
        version=np.asarray(CAMERAS_VERSION),
    )


def write_cameras(run, test, llff):
    """Write <run>/cameras.npz (atomically); returns its path."""
    path = Path(run) / CAMERAS_FILE
    temporary = path.with_name('cameras.tmp.npz')
    np.savez(temporary, **camera_record(test, llff))
    temporary.replace(path)
    return path


def read_cameras(run):
    """The camera record of a run as a dict of arrays, or None when the run has none."""
    path = Path(run) / CAMERAS_FILE
    if not path.is_file():
        return None
    with np.load(path) as z:
        record = {k: z[k] for k in z.files}
    if int(record['version']) != CAMERAS_VERSION:
        raise ValueError(f'{path}: camera record version {int(record["version"])} != {CAMERAS_VERSION}')
    return record


def render(
    run,
    out=None,
    frames=None,
    test_views=None,
    videos_only=False,
    components=COMPONENTS,
    gain=RESIDUAL_GAIN,
    test_only=False,
    data=None,
):
    """Orbit videos (out/videos/<component>.mp4) and test-view images (out/test/<component>/<view>.png) of the
    components of a run (default out: <run>/render). data: dataset scene folder replacing the recorded one."""
    import torch
    from PIL import Image

    from igrid.edit.scene import Scene
    from igrid.train.pipeline import run_settings

    run = Path(run).resolve()
    settings = run_settings(run, data)
    dataset, scene_name = settings['dataset'], settings['scene']
    out = Path(out) if out else run / 'render'
    scene = Scene(dataset, scene_name, path=run, data=data)
    level = float(scene.cfg['ALIGN_BANDWIDTH'])
    if level not in scene.levels:
        raise ValueError(f'{run}: ALIGN_BANDWIDTH {level} not in the saved label levels {scene.levels}')
    material = scene.material[level].astype(np.int64)
    colours, colour_record = label_colours(material, scene.coords)
    background = float(scene.grid.opt.background_brightness)  # of the RGB; R/S panels and label image use it too
    path_poses, path = poses(scene)
    path_poses = [] if test_only else path_poses[:frames] if frames else path_poses
    if not set(components) <= set(COMPONENTS):
        raise ValueError(f'components must be among {COMPONENTS}')
    names = tuple(components)
    out_name = lambda name: residual_name(gain) if name == 'residual' else name
    videos = out / 'videos'
    (out / 'test' if test_only else videos).mkdir(parents=True, exist_ok=True)
    writers = {}
    with torch.no_grad():
        try:
            for pose in path_poses:
                cam = scene.camera(pose=pose)
                values = scene.render(cam)
                images = panels(values, gain, background)
                if 'labels' in names:
                    images['labels'] = label_image(
                        np.asarray(scene.pick(cam)), material, colours, values[4][..., 0], background
                    )
                for name in names:
                    if name not in writers:
                        h, w = images[name].shape[:2]
                        writers[name] = Mp4VideoWriter(videos / f'{out_name(name)}.mp4', FPS, w, h)
                    writers[name].append_data(to_uint8(images[name]))
        finally:
            for writer in writers.values():
                writer.close()
        count = 0 if videos_only else len(scene.test.c2w) if not test_views else min(test_views, len(scene.test.c2w))
        for view in range(count):
            images = panels(scene.render(scene.camera(view)), gain, background)
            for name, image in images.items():
                if name not in names:
                    continue
                folder = out / 'test' / out_name(name)
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(to_uint8(image)).save(folder / f'{view:03d}.png')
    record = dict(
        dataset=dataset,
        scene=scene_name,
        run=str(run),
        frames=len(path_poses),
        fps=FPS,
        path=path,
        test_views=count,
        label_level=level,
        components=list(names),
        display=dict(
            rgb='as rendered, clipped',
            reflectance=f'R composited with opacity on background {background:g} (as the RGB)',
            shading=f'S/(1+S) composited with opacity on background {background:g} (as the RGB)',
            residual=f'min(1, {gain:g}|Re|) composited on black',
            labels='material labels at ALIGN_BANDWIDTH per pixel; grey = unlabelled',
        ),
        labels=colour_record,
    )
    (out / 'render.json').write_text(json.dumps(record, indent=1) + '\n')
    del scene
    torch.cuda.empty_cache()
    return {k: record[k] for k in ('dataset', 'scene', 'frames', 'test_views', 'label_level')} | dict(
        materials=colour_record['materials']
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='run folder with final.npz and labels.npz')
    parser.add_argument('--out', type=Path, help='output folder (default <run>/render)')
    parser.add_argument('--data', type=Path, help='dataset scene folder replacing the recorded one')
    parser.add_argument('--components', nargs='+', default=list(COMPONENTS), choices=COMPONENTS)
    parser.add_argument('--frames', type=int, help='only the first N video frames')
    parser.add_argument('--test-views', type=int, help='only the first N test views')
    parser.add_argument('--videos-only', action='store_true', help='videos only (no test images)')
    parser.add_argument('--test-only', action='store_true', help='test images only (no videos)')
    parser.add_argument('--residual-gain', type=float, default=RESIDUAL_GAIN, help='residual display gain')
    o = parser.parse_args()
    result = render(
        o.run, o.out, o.frames, o.test_views, o.videos_only, tuple(o.components), o.residual_gain, o.test_only, o.data
    )
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
