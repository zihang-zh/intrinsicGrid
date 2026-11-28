"""COLMAP command runner and text-model reader (the colmap conda environment; igrid.paths.COLMAP_COMMAND).

COLMAP world-to-camera convention (OpenCV camera: x right, y down, z forward): x_cam = R(q) x_world + t. The conversion of an undistorted model to the dataset formats of the training entries."""

import json
import os
import shlex
import subprocess
from pathlib import Path

import numpy as np

from igrid.paths import COLMAP_COMMAND


def tool_environment(**extra):
    """The caller's environment without the igrid launcher's library and Python paths (scripts/env.sh), so that a tool
    in its own conda environment (colmap, sam2) loads its own CUDA and Python libraries."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            'LD_LIBRARY_PATH',
            'CUDA_HOME',
            'CUDA_PATH',
            'PYTHONPATH',
            'TORCH_EXTENSIONS_DIR',
            'MKL_THREADING_LAYER',
        )
    }
    return env | extra


def run(command, *args, log=None, **options):
    """colmap <command> --key value...; stdout/stderr appended to `log` (a path) when given."""
    argv = shlex.split(COLMAP_COMMAND) + [command] + [str(a) for a in args]
    for key, value in options.items():
        argv += [f'--{key}', str(value)]
    if log is None:
        subprocess.run(argv, check=True, env=tool_environment())
        return
    with open(log, 'a') as stream:
        stream.write('$ ' + shlex.join(argv) + '\n')
        stream.flush()
        result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, env=tool_environment())
    if result.returncode:
        raise RuntimeError(f'colmap {command} failed (exit {result.returncode}); see {log}')


def quaternion_matrix(qw, qx, qy, qz):
    q = np.array([qw, qx, qy, qz], float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _lines(path):
    return [line for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith('#')]


def read_text_model(folder):
    """cameras.txt, images.txt and points3D.txt of a COLMAP text model.

    Returns cameras {id: dict(model, width, height, params)}, images {name: dict(id, camera, c2w (4x4, OpenCV axes),
    xy (N x 2 keypoints), point_ids (N,), -1 = none)} and points {id: dict(xyz, error, images (ids))}."""
    folder = Path(folder)
    cameras = {}
    for line in _lines(folder / 'cameras.txt'):
        words = line.split()
        cameras[int(words[0])] = dict(
            model=words[1], width=int(words[2]), height=int(words[3]), params=[float(v) for v in words[4:]]
        )
    # images.txt: two lines per image; the keypoint line is blank for an image without keypoints.
    rows = [line for line in (folder / 'images.txt').read_text().splitlines() if not line.startswith('#')]
    images = {}
    for header, keypoints in zip(rows[0::2], rows[1::2]):
        if not header.strip():
            break
        words = header.split()
        rotation = quaternion_matrix(*map(float, words[1:5]))
        translation = np.array([float(v) for v in words[5:8]])
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = rotation.T, -rotation.T @ translation
        values = np.array(keypoints.split(), float).reshape(-1, 3) if keypoints.strip() else np.zeros((0, 3))
        images[' '.join(words[9:])] = dict(
            id=int(words[0]), camera=int(words[8]), c2w=c2w, xy=values[:, :2], point_ids=values[:, 2].astype(np.int64)
        )
    points = {}
    for line in _lines(folder / 'points3D.txt'):
        words = line.split()
        track = np.array(words[8:], np.int64).reshape(-1, 2)
        points[int(words[0])] = dict(
            xyz=np.array([float(v) for v in words[1:4]]), error=float(words[7]), images=track[:, 0]
        )
    return cameras, images, points


def pinhole(camera):
    """(fx, fy, cx, cy) of an undistorted COLMAP camera (SIMPLE_PINHOLE or PINHOLE)."""
    p = camera['params']
    if camera['model'] == 'SIMPLE_PINHOLE':
        return p[0], p[0], p[1], p[2]
    if camera['model'] == 'PINHOLE':
        return tuple(p[:4])
    raise ValueError(f'Expected an undistorted pinhole camera, got {camera["model"]}')


def matrix_quaternion(r):
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0 (inverse of quaternion_matrix)."""
    w = np.sqrt(max(0.0, 1 + np.trace(r))) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def write_cameras_images(folder, cameras, images):
    """cameras.txt and images.txt of a text model (points3D.txt untouched: the tracks keep the image ids and the
    keypoint indices) from read_text_model's dicts."""
    folder = Path(folder)
    lines = ['# Camera list: CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]']
    for cid, cam in sorted(cameras.items()):
        lines.append(
            f'{cid} {cam["model"]} {cam["width"]} {cam["height"]} ' + ' '.join(repr(float(v)) for v in cam['params'])
        )
    (folder / 'cameras.txt').write_text('\n'.join(lines) + '\n')
    lines = ['# Image list: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME / POINTS2D[] as (X, Y, POINT3D_ID)']
    for name, image in sorted(images.items(), key=lambda item: item[1]['id']):
        r = image['c2w'][:3, :3].T
        t = -r @ image['c2w'][:3, 3]
        q = matrix_quaternion(r)
        lines.append(f'{image["id"]} ' + ' '.join(repr(float(v)) for v in (*q, *t)) + f' {image["camera"]} {name}')
        lines.append(' '.join(f'{x!r} {y!r} {int(p)}' for (x, y), p in zip(image['xy'].tolist(), image['point_ids'])))
    (folder / 'images.txt').write_text('\n'.join(lines) + '\n')


def rotate_quarter(cameras, images, turns):
    """The model after rotating every image by `turns` x 90 degrees counter-clockwise (PIL ROTATE_90), exact for a
    pinhole camera: a turn maps pixel (x, y) of a W x H image to (y, W - x), the camera axes (X, Y, Z) to (Y, -X, Z),
    (fx, fy, cx, cy) to (fy, fx, cy, W - cx) and the size to H x W."""
    cameras = {k: dict(v, params=list(v['params'])) for k, v in cameras.items()}
    images = {k: dict(v, c2w=v['c2w'].copy(), xy=v['xy'].copy()) for k, v in images.items()}
    for _ in range(turns % 4):
        widths = {}
        for cid, cam in cameras.items():
            if cam['model'] != 'PINHOLE':
                raise ValueError(f'rotate_quarter expects an undistorted PINHOLE camera, got {cam["model"]}')
            fx, fy, cx, cy = cam['params']
            widths[cid] = cam['width']
            cam.update(width=cam['height'], height=cam['width'], params=[fy, fx, cy, cam['width'] - cx])
        for image in images.values():
            c2w = image['c2w']
            c2w[:3, 0], c2w[:3, 1] = c2w[:3, 1].copy(), -c2w[:3, 0].copy()
            x, y = image['xy'][:, 0].copy(), image['xy'][:, 1].copy()
            image['xy'][:, 0], image['xy'][:, 1] = y, widths[image['camera']] - x
    return cameras, images


# --- conversion to the dataset formats ---

OBJECT_VOTE = 0.8  # share of a point's observations that must fall inside the alpha (>.5)
OBJECT_RADIUS = 1.0  # largest half-extent of the object points after normalisation (box half-size 1.5)
OBJECT_PERCENTILE = 2.0  # robust extent of the object points (percent at each end)
MASK_AGREEMENT = 0.5  # a camera is dropped when fewer of the object points project into its alpha


FORWARD_SPREAD = 20.0  # median angle (degrees) of the view directions to their mean below which = face-forward
ORBIT_SPREAD = 30.0  # ... above which, with the optical axes converging in front of the cameras, = object orbit


def trajectory(images):
    """Kind of capture from the camera poses: 'forward' (llff), 'orbit' (object) or 'unclear' (e.g. turning inside a
    room). Spread = median angle between each view direction and their mean (orbits 39-61 deg,
    fern / horns / desk 6-7 deg); convergence = the least-squares point nearest to all optical axes lies in front of
    >= 90% of the cameras, at a median miss of < 20% of its distance."""
    c = np.array([v['c2w'][:3, 3] for v in images.values()])
    f = np.array([v['c2w'][:3, 2] for v in images.values()])
    mean = f.mean(0) / max(np.linalg.norm(f.mean(0)), 1e-9)
    spread = np.degrees(np.arccos(np.clip(f @ mean, -1, 1)))
    a, b = np.zeros((3, 3)), np.zeros(3)
    for ci, fi in zip(c, f):
        q = np.eye(3) - np.outer(fi, fi)
        a, b = a + q, b + q @ ci
    point = np.linalg.lstsq(a, b, rcond=None)[0]
    depth = ((point - c) * f).sum(1)
    miss = np.linalg.norm(np.cross(f, point - c), axis=1) / np.maximum(np.abs(depth), 1e-9)
    front, miss = float(np.mean(depth > 0)), float(np.median(miss))
    median = float(np.median(spread))
    kind = (
        'forward'
        if median < FORWARD_SPREAD
        else 'orbit'
        if median > ORBIT_SPREAD and front >= 0.9 and miss < 0.2
        else 'unclear'
    )
    return dict(
        kind=kind,
        spread_median=median,
        spread_max=float(spread.max()),
        axes_in_front=front,
        axes_miss=miss,
        convergence=point.tolist(),
    )


def orbit_up(images):
    """World up of an orbit capture from the camera path only: the normal of the plane the
    camera centres circle in (smallest principal axis), signed so that the cameras look down on the object (mean of
    view direction. up < 0). Returns (up, mean view elevation term); a term near 0 (cameras level with the object)
    leaves the sign weakly determined."""
    c = np.array([v['c2w'][:3, 3] for v in images.values()])
    f = np.array([v['c2w'][:3, 2] for v in images.values()])
    up = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][-1]
    down = float(np.mean(f @ up))
    if down > 0:
        up, down = -up, -down
    return up, down


def upright_turns(images, up):
    """Counter-clockwise quarter turns (0-3, PIL ROTATE_90 each) that bring the world `up` to the top of the images:
    up in each camera's image plane (OpenCV: x right, y down), summed over the views, then the turn count whose
    rotated direction points most upwards (a turn maps an image direction (x, y) to (y, -x))."""
    d = np.zeros(2)
    for v in images.values():
        u = v['c2w'][:3, :3].T @ up
        d += u[:2] / max(np.linalg.norm(u[:2]), 1e-9)
    best, turns = None, 0
    for k in range(4):
        if best is None or -d[1] > best:
            best, turns = -d[1], k
        d = np.array([d[1], -d[0]])
    return turns


def crop_to_aspect(width, height, aspect):
    """Centred crop (w, h, x0, y0) to `aspect` (width / height), the crop margins equal on both sides (the principal
    point stays at the centre): the cropped side keeps the parity of the original side."""
    if width / height > aspect + 1e-9:
        w = int(round(height * aspect))
        w -= (width - w) % 2
        return w, height, (width - w) // 2, 0
    if width / height < aspect - 1e-9:
        h = int(round(width / aspect))
        h -= (height - h) % 2
        return width, h, 0, (height - h) // 2
    return width, height, 0, 0


def training_size(width, height, long_side):
    """(w, h) with the longer side = long_side (never upsampled), both even (H.264 videos of the renders)."""
    k = min(1.0, long_side / max(width, height))
    return 2 * round(width * k / 2), 2 * round(height * k / 2)


def split(names, test_glob=None, every=8):
    """Test names: those matching test_glob, else every 8th of the sorted names (LLFF convention)."""
    names = sorted(names)
    if test_glob:
        test = {n for n in names if Path(n).match(test_glob)}
        if not test or len(test) == len(names):
            raise ValueError(f'--test-glob {test_glob} must select some but not all images')
        return [n for n in names if n not in test], sorted(test)
    return [n for i, n in enumerate(names) if i % every], names[::every]


def depth_bounds(image, points):
    c2w = image['c2w']
    ids = image['point_ids'][image['point_ids'] >= 0]
    xyz = np.array([points[i]['xyz'] for i in ids if i in points])
    if len(xyz) < 10:
        raise ValueError('Too few points to bound the depth of an image')
    depth = (xyz - c2w[:3, 3]) @ c2w[:3, 2]
    return np.percentile(depth, 0.1), np.percentile(depth, 99.9)


def poses_bounds(names, images, points, hwf):
    """N x 17 LLFF rows for the sorted image names; hwf = (h, w, f) of images/."""
    rows = []
    for name in names:
        c2w = images[name]['c2w']
        matrix = np.concatenate(
            [c2w[:3, 1:2], c2w[:3, 0:1], -c2w[:3, 2:3], c2w[:3, 3:4], np.array(hwf, float).reshape(3, 1)], 1
        )
        rows.append(np.concatenate([matrix.ravel(), depth_bounds(images[name], points)]))
    return np.array(rows)


def opengl(c2w):
    out = c2w.copy()
    out[:3, 1:3] *= -1
    return out


def rotation_to_z(up):
    """Rotation taking the unit vector `up` to +z (Rodrigues; the antiparallel case flips about x)."""
    up = up / np.linalg.norm(up)
    z = np.array([0.0, 0.0, 1.0])
    axis, c = np.cross(up, z), float(up @ z)
    if np.linalg.norm(axis) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def object_points(images, points, alphas, scale):
    """Sparse points whose observations lie inside the alpha (>.5) in >= OBJECT_VOTE of their track (>= 3 views).
    alphas: {name: H x W float alpha at the training size}; scale: training / undistorted pixel ratio."""
    votes = {}
    for name, image in images.items():
        alpha = alphas[name]
        keep = image['point_ids'] >= 0
        xy = np.floor(image['xy'][keep] * scale).astype(int)
        xy[:, 0] = np.clip(xy[:, 0], 0, alpha.shape[1] - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, alpha.shape[0] - 1)
        inside = alpha[xy[:, 1], xy[:, 0]] > 0.5
        for pid, hit in zip(image['point_ids'][keep], inside):
            total, hits = votes.get(pid, (0, 0))
            votes[pid] = (total + 1, hits + int(hit))
    chosen = [pid for pid, (total, hits) in votes.items() if total >= 3 and hits >= OBJECT_VOTE * total]
    chosen = [pid for pid in chosen if pid in points]
    return np.array([points[pid]['xyz'] for pid in chosen]).reshape(-1, 3), set(chosen)


def mask_agreement(images, xyz, alphas, focal):
    """Per image: share of the object points that project (pinhole, principal point at the centre, `focal` in training
    pixels) inside the image and into its alpha (>.5). A wrongly registered camera (e.g. placed inside the object or
    below the table by the SfM) sees the object points away from its mask."""
    out = {}
    for name, image in images.items():
        alpha, c2w = alphas[name], image['c2w']
        h, w = alpha.shape
        cam = (xyz - c2w[:3, 3]) @ c2w[:3, :3]
        front = cam[:, 2] > 1e-6
        uv = np.floor(cam[front, :2] / cam[front, 2:] * focal + np.array([w / 2, h / 2])).astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        hits = alpha[uv[inside, 1], uv[inside, 0]] > 0.5
        out[name] = float(hits.sum() / max(len(xyz), 1))
    return out


# --- ground square: the object mask united with a square of the floor around it ---

GROUND_FACTOR = 1.5  # half-side of the square, x the largest horizontal half-width of the object
GROUND_SEARCH = 3.0  # candidate floor points: horizontal distance to the object centre < this x object half-width
GROUND_BAND = 0.25  # ... and height within this x object size of the object bottom
GROUND_INLIER = 0.01  # RANSAC inlier distance, x object size
GROUND_TILT = 30.0  # largest angle (degrees) between the floor normal and the camera up
GROUND_MIN_INLIERS = 200  # fewer -> the fallback plane (object bottom, normal = camera up)
GROUND_ITERATIONS = 2000


def object_extent(rotated):
    """(lo, hi) robust extent (OBJECT_PERCENTILE) of points already rotated to z-up."""
    return np.percentile(rotated, OBJECT_PERCENTILE, 0), np.percentile(rotated, 100 - OBJECT_PERCENTILE, 0)


def ground_plane(images, points, xyz, object_ids):
    """Floor plane under the object from the sparse points that are not object points: RANSAC over the points near
    the object bottom, normal within GROUND_TILT of the camera up (mean -y of the cameras), refined by least squares
    on the inliers. Returns (normal, point on the plane) in world coordinates (normal pointing up) and a record."""
    if len(xyz) < 50:
        raise ValueError(f'Only {len(xyz)} sparse points fall inside the masks; check the segmentation')
    up = -np.mean([image['c2w'][:3, 1] for image in images.values()], 0)
    up /= np.linalg.norm(up)
    rotation = rotation_to_z(up)
    lo, hi = object_extent(xyz @ rotation.T)
    half = float(np.max((hi - lo)[:2]) / 2)
    size = float(max(2 * half, hi[2] - lo[2]))
    centre = (lo + hi) / 2
    other = np.array([p['xyz'] for pid, p in points.items() if pid not in object_ids]).reshape(-1, 3) @ rotation.T
    near = (np.linalg.norm(other[:, :2] - centre[:2], axis=1) < GROUND_SEARCH * half) & (
        np.abs(other[:, 2] - lo[2]) < GROUND_BAND * size
    )
    candidates = other[near]
    record = dict(candidates=int(len(candidates)), inliers=0)
    best = None
    if len(candidates) >= 3:
        rng = np.random.default_rng(0)
        cos_tilt = np.cos(np.radians(GROUND_TILT))
        for _ in range(GROUND_ITERATIONS):
            a, b, c = candidates[rng.choice(len(candidates), 3, replace=False)]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-12:
                continue
            n /= np.linalg.norm(n)
            if abs(n[2]) < cos_tilt:
                continue
            inliers = np.abs((candidates - a) @ n) < GROUND_INLIER * size
            if best is None or inliers.sum() > best.sum():
                best = inliers
    if best is not None and best.sum() >= GROUND_MIN_INLIERS:
        chosen = candidates[best]
        mean = chosen.mean(0)
        n = np.linalg.svd(chosen - mean, full_matrices=False)[2][-1]
        n = n if n[2] > 0 else -n
        tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
        residual = np.abs((chosen - mean) @ n)
        record.update(
            source='ransac',
            inliers=int(best.sum()),
            tilt_degrees=tilt,
            inlier_distance_median=float(np.median(residual) / size),
            object_bottom_above_plane=float((lo[2] - mean[2]) * n[2] / size),
        )
        normal, point = rotation.T @ n, rotation.T @ mean
    else:
        record.update(source='fallback', inliers=int(0 if best is None else best.sum()))
        print(f'WARNING: no floor plane found ({record}); the plane through the object bottom is used', flush=True)
        normal, point = up, rotation.T @ np.array([centre[0], centre[1], lo[2]])
    return normal, point, record


def ground_normalisation(xyz, normal, point, factor=GROUND_FACTOR):
    """(rotation, centre, scale, square): z-up along the floor normal; the square of half-side factor x the
    largest horizontal half-width of the object, centred under the object on the floor, sides along x / y; the object
    points and the square corners together normalised to OBJECT_RADIUS.
    square: world centre, axes, half-side, normal."""
    rotation = rotation_to_z(normal)
    rotated = xyz @ rotation.T
    lo, hi = object_extent(rotated)
    floor = float(rotation @ point @ np.array([0.0, 0.0, 1.0]))
    half = factor * float(np.max((hi - lo)[:2]) / 2)
    middle = (lo + hi)[:2] / 2
    corners = np.array([[middle[0] + sx * half, middle[1] + sy * half, floor] for sx in (-1, 1) for sy in (-1, 1)])
    lo, hi = np.minimum(lo, corners.min(0)), np.maximum(hi, corners.max(0))
    centre = (lo + hi) / 2
    square = dict(
        centre=rotation.T @ np.array([middle[0], middle[1], floor]),
        axes=(rotation.T[:, 0], rotation.T[:, 1]),
        half=half,
        normal=rotation.T[:, 2],
    )
    return rotation, centre, OBJECT_RADIUS / float(np.max((hi - lo) / 2)), square


def square_alpha(c2w, shape, focal, square):
    """Binary alpha of the floor square in one view: the pixel-centre ray (pinhole, principal point at the centre,
    `focal` in training pixels; OpenCV camera) meets the floor plane in front of the camera inside the square."""
    h, w = shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([(u - w / 2) / focal, (v - h / 2) / focal, np.ones_like(u)], -1) @ c2w[:3, :3].T
    origin, n = c2w[:3, 3], square['normal']
    t = ((square['centre'] - origin) @ n) / np.where(np.abs(rays @ n) < 1e-12, 1e-12, rays @ n)
    local = origin + t[..., None] * rays - square['centre']
    inside = (np.abs(local @ square['axes'][0]) <= square['half']) & (
        np.abs(local @ square['axes'][1]) <= square['half']
    )
    return ((t > 0) & inside).astype(np.float32)


# --- SAM 2 prompt from the sparse points of the object box ---

BOX_FLOOR_GAP, BOX_TOP_GAP = 0.03, 0.05  # box above the floor / above the 99.5% object height (normalised units)
COARSE_DILATE, COARSE_CLOSE = 0.008, 0.015  # coarse mask of the projected box points, x image diagonal
PROMPT_POSITIVES, PROMPT_NEGATIVES = 8, 8


def box_points(images, points, xyz, object_ids):
    """xyz of the sparse points (track >= 3) inside the floor square x object height (ground_plane /
    ground_normalisation of the object points), above the floor: the object with the parts a first SAM 2 pass misses
    in single frames (the box comes from the 3D vote of all frames)."""
    normal, point, _ = ground_plane(images, points, xyz, object_ids)
    rotation, centre, scale, square = ground_normalisation(xyz, normal, point)
    pid = np.array([i for i, p in points.items() if len(p['images']) >= 3])
    world = np.array([points[i]['xyz'] for i in pid])
    q = scale * (world @ rotation.T - centre)
    middle = scale * (rotation @ square['centre'] - centre)
    half = scale * square['half']
    top = np.percentile(scale * (xyz @ rotation.T - centre)[:, 2], 99.5) + BOX_TOP_GAP
    inside = (np.abs(q[:, 0] - middle[0]) <= half) & (np.abs(q[:, 1] - middle[1]) <= half)
    inside &= (q[:, 2] > middle[2] + BOX_FLOOR_GAP) & (q[:, 2] < top)
    return world[inside], set(pid[inside].tolist())


def project(c2w, x, focal, w, h):
    """Pixel coordinates (pinhole, principal point at the centre, OpenCV camera) of the points in front of the camera
    and inside the w x h image."""
    cam = (x - c2w[:3, 3]) @ c2w[:3, :3]
    uv = cam[:, :2] / np.maximum(cam[:, 2:], 1e-9) * focal + np.array([w / 2, h / 2])
    keep = (cam[:, 2] > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv[keep]


def coarse_mask(uv, w, h):
    """The projected points dilated by COARSE_DILATE and closed by COARSE_CLOSE (x image diagonal); no global hole
    filling, so that real openings (between wing blades) stay open."""
    import cv2

    diagonal = np.hypot(w, h)
    mask = np.zeros((h, w), np.uint8)
    mask[uv[:, 1].astype(int), uv[:, 0].astype(int)] = 1
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    mask = cv2.dilate(mask, disc(max(1, round(COARSE_DILATE * diagonal))))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disc(max(1, round(COARSE_CLOSE * diagonal)))).astype(bool)


def spread(uv, count):
    """Farthest-point sample of `count` rows of uv, starting next to their mean."""
    if not len(uv):
        return []
    chosen = [uv[np.argmin(np.linalg.norm(uv - uv.mean(0), axis=1))]]
    d = np.linalg.norm(uv - chosen[0], axis=1)
    while len(chosen) < count and d.max() >= 1:
        chosen.append(uv[np.argmax(d)])
        d = np.minimum(d, np.linalg.norm(uv - chosen[-1], axis=1))
    return [[float(a), float(b)] for a, b in chosen]


def point_prompt(image, box_xyz, box_ids, focal, w, h, scale):
    """SAM 2 box + clicks of one frame from the projected box points (not a mask prompt: SAM 2.1 takes a mask input
    as the frame's output, use_mask_input_as_output_without_sam): box = 2-98 percentile of the projections with a
    margin of 3% of the diagonal; PROMPT_POSITIVES clicks spread over the dense core (projections with at least the
    median number of neighbours within 1% of the diagonal); PROMPT_NEGATIVES clicks on keypoints of the frame that are
    not box points, inside the box and outside the coarse mask. scale: training / undistorted pixel ratio."""
    from scipy.spatial import cKDTree

    uv = project(image['c2w'], box_xyz, focal, w, h)
    if len(uv) < 10:
        raise ValueError('Too few box points project into the prompt frame')
    diagonal = np.hypot(w, h)
    x0, y0 = np.percentile(uv, 2, 0) - 0.03 * diagonal
    x1, y1 = np.percentile(uv, 98, 0) + 0.03 * diagonal
    box = [float(max(x0, 0)), float(max(y0, 0)), float(min(x1, w - 1)), float(min(y1, h - 1))]
    counts = np.array([len(n) for n in cKDTree(uv).query_ball_point(uv, 0.01 * diagonal)])
    positives = spread(uv[counts >= np.median(counts)], PROMPT_POSITIVES)
    keep = image['point_ids'] >= 0
    key, pid = image['xy'][keep] * scale, image['point_ids'][keep]
    inside = (key[:, 0] >= box[0]) & (key[:, 0] <= box[2]) & (key[:, 1] >= box[1]) & (key[:, 1] <= box[3])
    inside &= (key[:, 0] < w) & (key[:, 1] < h) & np.array([i not in box_ids for i in pid], bool)
    key = key[inside]
    key = key[~coarse_mask(uv, w, h)[key[:, 1].astype(int), key[:, 0].astype(int)]]
    negatives = spread(key, PROMPT_NEGATIVES)
    return dict(box=box, points=positives + negatives, labels=[1] * len(positives) + [0] * len(negatives))


def object_transforms(names, images, rotation, centre, scale, camera_angle_x):
    frames = []
    for name in names:
        c2w = opengl(images[name]['c2w'])
        out = np.eye(4)
        out[:3, :3] = rotation @ c2w[:3, :3]
        out[:3, 3] = scale * (rotation @ c2w[:3, 3] - centre)
        frames.append(dict(file_path=f'./images/{Path(name).stem}', transform_matrix=out.tolist()))
    return dict(camera_angle_x=float(camera_angle_x), frames=frames)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1) + '\n')
