"""photos -> training dataset (object: NeRF-synthetic layout for train.py --dataset real_object; llff: LLFF layout for --dataset real_llff).

Stages (each rewrites only its own outputs; --stages reruns a subset, e.g. segment,convert,check after a new prompt):
  ingest photos, or a video (igrid.capture.video: sharpest frame of each of --frames windows). Photos: EXIF
           orientation applied (re-encoded only when rotated); EXIF exposure / ISO / white balance / focal length and
           a sharpness score per photo; warnings when the exposure settings vary or the white balance is automatic.
  sfm COLMAP (igrid.paths.COLMAP_COMMAND): one shared camera (CAMERA_MODEL, principal point not refined), feature
           extraction, sequential matching with loop detection on every frame (default; exhaustive or vocabulary-tree
           matching by --matcher), incremental SfM with fewer global bundle adjustments (SFM_OPTIONS; global_mapper
           by --mapper global; other COLMAP options by --colmap-option), the
           largest model undistorted to a centred pinhole camera, converted to text; model turned upright (the
           frames are turned by the frames stage)
.
  frames camera path checked against --mode; undistorted images (llff: centred crop
           to --aspect 4:3) resized (Lanczos) to the training size (object: frames for SAM 2; llff: images/ at 4x and
           images_4/, renamed 0000.jpg/.png in sorted order of the photo names).
  segment object only: SAM 2 alpha (igrid.capture.segment in the sam2 environment, igrid.paths.SAM2_PYTHON); prompt
           automatic from the cameras' axis convergence, else numbered candidates check/candidates.jpg + --pick;
           then a second pass prompted with the box + clicks of the projected sparse points of the object box,
           alpha = the larger of the two passes.
  convert object: images/<stem>.png RGBA + transforms_{train,test}.json; llff: poses_bounds.npy (igrid.capture.colmap).
           Object alpha: the SAM 2 alpha > .5 united with a square of the floor (half-side colmap.GROUND_FACTOR x the
           object half-width) under the object; object and square normalised together.
  check registration, reprojection error, camera / object-box preview and mask overlays in <scene>/check/.
Records: <scene>/capture.json (every stage), the COLMAP log <scene>/work/colmap.log.
The predicted alpha is used freely in training on own captures; the evaluation
datasets keep their alpha rules.

python -m igrid.capture.run --mode object --images DIR --scene NAME (automatic object prompt)
python -m igrid.capture.run --mode object --scene NAME --stages segment,convert,check --pick 3 (after candidates)
python -m igrid.capture.run --mode llff --images DIR --scene NAME
python -m igrid.capture.run --mode object --images VIDEO.MOV --frames 200 --long-side 1024 --scene NAME
"""

import argparse
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from igrid.capture import colmap
from igrid.paths import COLMAP_VOCAB_TREE, REAL_ROOT, ROOT, SAM2_PYTHON

STAGES = ('ingest', 'sfm', 'frames', 'segment', 'convert', 'check')
# COLMAP options of the sfm stage (about half the time of exhaustive matching with the same registration): loop
# detection on every frame (a frame range of a weakly textured object is otherwise cut off from its time neighbours),
# fewer global bundle adjustments of the incremental mapper.
SFM_OPTIONS = {
    'sequential_matcher': {'SequentialMatching.loop_detection': 1, 'SequentialMatching.loop_detection_period': 1},
    'mapper': {
        'Mapper.ba_global_frames_ratio': 1.4,
        'Mapper.ba_global_points_ratio': 1.4,
        'Mapper.ba_global_ignore_redundant_points3D': 1,
    },
}
EXTENSIONS = ('.jpg', '.jpeg', '.png', '.heic', '.heif')  # HEIC / HEIF read with pillow-heif
LONG_SIDE = dict(object=800, llff=1008)  # training size: NeRF-synthetic 800 x 800, LLFF 1/4 scale 1008 x 756
LLFF_FACTOR = 4  # images/ = 4 x images_4/ (configs/llff.conf SCALE=0.25)
EXIF_KEYS = dict(
    ExposureTime=33434,
    FNumber=33437,
    ISO=34855,
    ExposureMode=41986,
    WhiteBalance=41987,
    FocalLength=37386,
    DateTimeOriginal=36867,
)


def eval_aspect(text):
    """'4:3' -> 4/3."""
    a, _, b = text.partition(':')
    return float(a) / float(b or 1)


def colour_space(image):
    """'sRGB', 'Display P3' (HEIC nclx primaries 12 or a P3 ICC profile) or the description of another ICC profile.
    Untagged images are taken as sRGB."""
    icc = image.info.get('icc_profile')
    if icc:
        import io

        from PIL import ImageCms

        name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
        return 'sRGB' if 'srgb' in name.lower() else 'Display P3' if 'p3' in name.lower() else name
    nclx = image.info.get('nclx_profile')
    if isinstance(nclx, dict) and nclx.get('color_primaries') == 12:
        return 'Display P3'
    return 'sRGB'


def to_srgb(rgb, image, space):
    """The RGB image in sRGB: Display P3 by the exact matrix (igrid.capture.video), other ICC profiles by LittleCMS."""
    if space == 'sRGB':
        return rgb
    from PIL import Image

    if space == 'Display P3':
        from igrid.capture import video as colour

        return Image.fromarray(np.round(colour.p3_to_srgb(np.asarray(rgb, np.float64) / 255.0) * 255).astype(np.uint8))
    import io

    from PIL import ImageCms

    source = ImageCms.ImageCmsProfile(io.BytesIO(image.info['icc_profile']))
    return ImageCms.profileToProfile(rgb, source, ImageCms.createProfile('sRGB'), outputMode='RGB')


class Capture:
    def __init__(self, o):
        self.o, self.scene = o, Path(o.out)
        self.work = self.scene / 'work'
        self.record_path = self.scene / 'capture.json'
        self.record = json.loads(self.record_path.read_text()) if self.record_path.is_file() else {}

    def save(self, stage, value, started):
        self.record[stage] = dict(value, seconds=round(time.perf_counter() - started, 1))
        self.record_path.write_text(json.dumps(self.record, indent=1) + '\n')
        print(f'[{stage}] done in {self.record[stage]["seconds"]} s', flush=True)

    # -----------------------------------------------------------------------------------------------------------------
    def ingest(self):
        if Path(self.o.images).is_file():
            return self.ingest_video()
        from PIL import Image, ImageOps

        photos = sorted(p for p in Path(self.o.images).iterdir() if p.suffix.lower() in EXTENSIONS)
        if len(photos) < 10:
            raise ValueError(f'{self.o.images}: {len(photos)} photos (jpg/png/heic); at least 10 are needed')
        if any(p.suffix.lower() in ('.heic', '.heif') for p in photos):
            try:
                from pillow_heif import register_heif_opener
            except ImportError:
                raise RuntimeError('HEIC photos need pillow-heif: pip install pillow-heif (or export JPEG)') from None
            register_heif_opener()  # applies the HEIF rotation itself (orientation tag reset to 1)
        stems = [p.stem for p in photos]
        if len(set(stems)) != len(stems):
            raise ValueError('Photo names must be unique without their extension')
        folder = self.work / 'images'
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        rows = []
        for path in photos:
            with Image.open(path) as image:
                exif = image.getexif()
                sub = exif.get_ifd(0x8769)
                row = dict(name=path.name, model=exif.get(272), orientation=exif.get(274, 1))
                for key, tag in EXIF_KEYS.items():
                    value = sub.get(tag, exif.get(tag))
                    row[key] = float(value) if isinstance(value, (int, float)) or hasattr(value, 'numerator') else value
                upright = ImageOps.exif_transpose(image) if row['orientation'] != 1 else image
                row['size'] = list(upright.size)
                # colour space -> sRGB (ICC profile other than sRGB, or an HEIC nclx P3 tag); HEIC -> JPEG
                row['colour'] = colour_space(image)
                if row['orientation'] != 1 or row['colour'] != 'sRGB' or path.suffix.lower() in ('.heic', '.heif'):
                    to_srgb(upright.convert('RGB'), image, row['colour']).save(
                        folder / (path.stem + '.jpg'), quality=95
                    )
                    row['file'] = path.stem + '.jpg'
                else:
                    (folder / path.name).symlink_to(path.resolve())
                    row['file'] = path.name
                gray = np.asarray(upright.convert('L').reduce(max(1, max(upright.size) // 800)), np.float32)
            laplacian = gray[1:-1, :-2] + gray[1:-1, 2:] + gray[:-2, 1:-1] + gray[2:, 1:-1] - 4 * gray[1:-1, 1:-1]
            row['sharpness'] = float(laplacian.var())
            rows.append(row)
        warnings = []
        for key in ('ExposureTime', 'FNumber', 'ISO', 'FocalLength', 'WhiteBalance'):
            values = {r[key] for r in rows if r[key] is not None}
            if len(values) > 1:
                warnings.append(f'{key} varies between photos: {sorted(values, key=str)[:6]}')
        if any(r['WhiteBalance'] == 0 for r in rows):
            warnings.append('automatic white balance (EXIF WhiteBalance=0) in some photos; lock it in the camera app')
        if len({tuple(r['size']) for r in rows}) > 1:
            raise ValueError('All photos must have the same size (one camera, one zoom)')
        converted = sorted({r['colour'] for r in rows} - {'sRGB'})
        if converted:
            warnings.append(f'converted to sRGB from {converted}')
        median = float(np.median([r['sharpness'] for r in rows]))
        blurry = [r['name'] for r in rows if r['sharpness'] < 0.4 * median]
        if blurry:
            warnings.append(f'possibly blurred (sharpness < 0.4 x median): {blurry}')
        for line in warnings:
            print('WARNING:', line, flush=True)
        return dict(photos=rows, warnings=warnings, source=str(Path(self.o.images).resolve()))

    def ingest_video(self):
        """a video instead of photos (igrid.capture.video: the sharpest frame of each of --frames windows)."""
        from igrid.capture import video

        folder = self.work / 'images'
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        rows, info = video.frames(self.o.images, folder, self.o.frames)
        warnings = [
            'video: exposure and white balance are recorded for the clip start only and cannot be checked; '
            f'clip settings {info["settings"]}'
        ]
        if info['transfer'] not in (None, 'bt709', 'iec61966-2-1'):
            warnings.append(f'video transfer {info["transfer"]} is not SDR (HDR video needs tone mapping)')
        blurry = [r['name'] for r in rows if r['sharpness'] < 0.4 * info['sharpness_all']['median']]
        if blurry:
            warnings.append(f'possibly blurred even after selection (sharpness < 0.4 x clip median): {blurry}')
        for line in warnings:
            print('WARNING:', line, flush=True)
        return dict(photos=rows, warnings=warnings, source=str(Path(self.o.images).resolve()), video=info)

    def sfm(self):
        images, database, log = self.work / 'images', self.work / 'database.db', self.work / 'colmap.log'
        for path in (database, self.work / 'sparse', self.work / 'undistorted'):
            shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
        (self.work / 'sparse').mkdir()
        times = {}

        def step(name, *args, **options):
            tick = time.perf_counter()
            colmap.run(name, *args, log=log, **options)
            times[name] = round(time.perf_counter() - tick, 1)

        matcher = f'{self.o.matcher}_matcher'
        mapper = 'mapper' if self.o.mapper == 'incremental' else 'global_mapper'
        # COLMAP options: SFM_OPTIONS of the matcher and mapper in use, then --colmap-option command:Key=Value
        extra = {command: dict(SFM_OPTIONS.get(command, {})) for command in ('feature_extractor', matcher, mapper)}
        prefix = dict(sequential='SequentialMatching', vocab_tree='VocabTreeMatching').get(self.o.matcher)
        if prefix is None:
            extra[matcher] = {}
        elif str(self.o.vocab_tree) == 'none':  # sequential without loop detection
            if self.o.matcher == 'vocab_tree':
                raise ValueError('--matcher vocab_tree needs a vocabulary tree')
            extra[matcher] = {}
        else:  # sequential: loop detection on every frame; vocab_tree: the retrieval index
            tree = Path(self.o.vocab_tree or COLMAP_VOCAB_TREE).resolve()
            if not tree.is_file():
                raise FileNotFoundError(
                    f'COLMAP vocabulary tree {tree} not found: download it (docs/capture.md), set '
                    'IGRID_COLMAP_VOCAB_TREE or pass --vocab-tree, or use --vocab-tree none / --matcher exhaustive'
                )
            extra[matcher][f'{prefix}.vocab_tree_path'] = tree
        for item in self.o.colmap_option:
            command, _, pair = item.partition(':')
            key, _, value = pair.partition('=')
            if command not in extra:
                raise ValueError(f'--colmap-option for a command not run: {command}')
            extra[command][key] = value
        step(
            'feature_extractor',
            database_path=database,
            image_path=images,
            **{'ImageReader.camera_model': self.o.camera_model, 'ImageReader.single_camera': 1},
            **extra['feature_extractor'],
        )
        step(matcher, database_path=database, **extra[matcher])
        step(mapper, database_path=database, image_path=images, output_path=self.work / 'sparse', **extra[mapper])
        models = []
        for model in sorted(
            m for m in (self.work / 'sparse').iterdir() if m.is_dir()
        ):  # global_mapper adds project.ini
            text = self.work / 'sparse_txt' / model.name
            shutil.rmtree(text, ignore_errors=True)
            text.mkdir(parents=True)
            colmap.run('model_converter', log=log, input_path=model, output_path=text, output_type='TXT')
            models.append((len(colmap.read_text_model(text)[1]), model))
        if not models:
            raise RuntimeError(f'COLMAP reconstructed no model; see {log}')
        registered, best = max(models)
        step(
            'image_undistorter',
            image_path=images,
            input_path=best,
            output_path=self.work / 'undistorted',
            output_type='COLMAP',
        )
        text = self.work / 'undistorted/sparse_txt'
        text.mkdir()
        colmap.run(
            'model_converter', log=log, input_path=self.work / 'undistorted/sparse', output_path=text, output_type='TXT'
        )
        cameras, posed, points = colmap.read_text_model(text)
        turns, upright = self.upright(cameras, posed, text)
        if turns:
            cameras, posed, points = colmap.read_text_model(text)
        total = len(list(images.iterdir()))
        errors = [p['error'] for p in points.values()]
        record = dict(
            models=[[n, m.name] for n, m in models],
            model=best.name,
            registered=len(posed),
            photos=total,
            unregistered=sorted(set(p.name for p in images.iterdir()) - set(posed)),
            points=len(points),
            mean_reprojection_error=float(np.mean(errors)) if errors else None,
            camera=next(iter(cameras.values())),
            mapper=mapper,
            matcher=self.o.matcher,
            camera_model=self.o.camera_model,
            colmap_options={command: {k: str(v) for k, v in options.items()} for command, options in extra.items()},
            step_seconds=times,
            upright=upright,
        )
        if record['unregistered']:
            print(
                f'WARNING: {len(record["unregistered"])} photos not registered: {record["unregistered"][:10]}',
                flush=True,
            )
        return record

    def upright(self, cameras, images, text):
        """the undistorted frames and the text model
        turned by quarter turns so that the world up points to the top of the frames (phones held sideways or upside
        down; the video rotation tag does not always follow the phone). Object: up = the orbit normal
        (colmap.orbit_up), turns automatic. llff: the up of a face-forward path cannot be found from the cameras,
        turns from --rotate (degrees counter-clockwise); a warning when the camera moved mainly along the frames'
        vertical axis (a sideways capture). --rotate overrides the object mode too."""
        record = {}
        if self.o.rotate is not None:
            if self.o.rotate % 90:
                raise ValueError('--rotate takes 0, 90, 180 or 270 (degrees counter-clockwise)')
            turns = self.o.rotate // 90 % 4
            record['source'] = '--rotate'
        elif self.o.mode == 'object' and colmap.trajectory(images)['kind'] == 'orbit':
            up, down = colmap.orbit_up(images)
            turns = colmap.upright_turns(images, up)
            record.update(source='orbit normal', up=up.tolist(), look_down=down)
            if abs(down) < 0.1:
                print(
                    'WARNING: the cameras are almost level with the object: the up direction (and the frame '
                    'rotation) may be flipped; check check/masks.jpg and pass --rotate if needed',
                    flush=True,
                )
        else:
            turns = 0
            record['source'] = 'none'
            c = np.array([v['c2w'][:3, 3] for v in images.values()])
            axis = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0]
            r = np.mean([v['c2w'][:3, :3] for v in images.values()], 0)
            along = r.T @ axis
            if self.o.mode == 'llff' and abs(along[1]) > abs(along[0]):
                print(
                    'WARNING: the camera moved mainly along the vertical axis of the frames: a capture held sideways? '
                    'rerun the sfm stage with --rotate 90 or 270 (degrees counter-clockwise)',
                    flush=True,
                )
        # image_turns: quarter turns still to apply to work/undistorted/images when the frames stage reads them
        # (the files are not re-saved here; records without the key had their files turned in this stage)
        record['turns'] = record['image_turns'] = turns
        if turns:
            cameras, images = colmap.rotate_quarter(cameras, images, turns)
            colmap.write_cameras_images(text, cameras, images)
            print(
                f'[sfm] frames turned {90 * turns} degrees counter-clockwise (up from {record["source"]})', flush=True
            )
        return turns, record

    def model(self):
        return colmap.read_text_model(self.work / 'undistorted/sparse_txt')

    def frames(self):
        from PIL import Image

        cameras, images, _ = self.model()
        if len(cameras) != 1:
            raise ValueError('Expected one shared undistorted camera')
        # the camera path must suit the mode (colmap.trajectory); --force-mode skips the check
        path = colmap.trajectory(images)
        expected = dict(object='orbit', llff='forward')[self.o.mode]
        if path['kind'] != expected:
            advice = dict(
                forward='the cameras face one direction: use --mode llff (no box needed)',
                orbit='the cameras circle an object: use --mode object',
                unclear='neither face-forward nor an orbit around an object (e.g. turning inside a room); '
                'this kind of capture is not supported',
            )[path['kind']]
            message = (
                f'camera path looks "{path["kind"]}" (view spread median {path["spread_median"]:.1f} deg), not '
                f'"{expected}" as --mode {self.o.mode} needs: {advice}'
            )
            if not self.o.force_mode:
                raise ValueError(message + ' (--force-mode to continue anyway)')
            print('WARNING:', message, flush=True)
        camera = next(iter(cameras.values()))
        width, height = camera['width'], camera['height']
        # llff images are cropped (centred) to 4:3, the aspect of the LLFF grid of configs/llff.conf
        crop = (
            (width, height, 0, 0)
            if self.o.mode != 'llff' or self.o.aspect == 'none'
            else colmap.crop_to_aspect(width, height, eval_aspect(self.o.aspect))
        )
        if crop[:2] != (width, height):
            print(f'[frames] centred crop {width}x{height} -> {crop[0]}x{crop[1]} ({self.o.aspect})', flush=True)
        w, h = colmap.training_size(crop[0], crop[1], self.o.long_side)
        names = sorted(images)
        turns = self.record['sfm']['upright'].get('image_turns', 0)  # see upright()
        turn = {1: Image.Transpose.ROTATE_90, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_270}.get(turns)
        targets = {}
        if self.o.mode == 'object':
            targets['frames'] = (self.work / 'frames', (w, h), lambda i, name: Path(name).stem + '.png')
        else:
            targets['images'] = (
                self.scene / 'images',
                (LLFF_FACTOR * w, LLFF_FACTOR * h),
                lambda i, name: f'{i:04d}.jpg',
            )
            targets[f'images_{LLFF_FACTOR}'] = (
                self.scene / f'images_{LLFF_FACTOR}',
                (w, h),
                lambda i, name: f'{i:04d}.png',
            )
        for folder, size, rename in targets.values():
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            for i, name in enumerate(names):
                with Image.open(self.work / 'undistorted/images' / name) as image:
                    image = image.convert('RGB')
                    if turn is not None:
                        image = image.transpose(turn)
                    if crop[:2] != (width, height):
                        image = image.crop((crop[2], crop[3], crop[2] + crop[0], crop[3] + crop[1]))
                    if image.size != size:
                        image = image.resize(size, Image.Resampling.LANCZOS)
                    image.save(
                        folder / rename(i, name), **({'quality': 95} if rename(i, name).endswith('.jpg') else {})
                    )
        return dict(
            undistorted=[width, height],
            cropped=list(crop[:2]),
            crop_offset=list(crop[2:]),
            trajectory=path,
            training=[w, h],
            pinhole=list(colmap.pinhole(camera)),
            names={name: rename(i, name) for i, name in enumerate(names)} if self.o.mode == 'llff' else None,
        )

    def segment(self):
        """SAM 2 alpha (igrid.capture.segment). Prompt: --box / --points if given, else --pick of the numbered
        candidates (work/candidates.npz, check/candidates.jpg), else automatic (--candidates: only write the
        candidates). Automatic: the prompt frame is the one where the cameras' axis convergence projects nearest to
        the image centre (unless --prompt-image), the projected point is the SAM 2 prompt."""
        if self.o.mode != 'object':
            return dict(skipped='llff mode has no alpha')
        _, images, points = self.model()
        stems = {Path(n).stem: n for n in images}
        frames = self.record['frames']
        w, h = frames['training']
        focal = frames['pinhole'][0] * w / frames['undistorted'][0]
        point = np.array((frames.get('trajectory') or colmap.trajectory(images))['convergence'])

        def project(stem):
            c2w = images[stems[stem]]['c2w']
            cam = c2w[:3, :3].T @ (point - c2w[:3, 3])
            return None if cam[2] <= 0 else (cam[0] / cam[2] * focal + w / 2, cam[1] / cam[2] * focal + h / 2)

        npz, sheet = self.work / 'candidates.npz', self.scene / 'check' / 'candidates.jpg'
        if self.o.pick and not self.o.prompt_image:
            start = str(np.load(npz)['frame'])  # the frame the numbered candidates belong to
        elif self.o.prompt_image:
            start = Path(self.o.prompt_image).stem
        else:
            seen = {s: project(s) for s in stems}
            start = min(
                (s for s in seen if seen[s]), key=lambda s: (seen[s][0] - w / 2) ** 2 + (seen[s][1] - h / 2) ** 2
            )
        if start not in stems:
            raise ValueError(f'prompt frame {start} is not a registered photo')
        # nearest-neighbour chain of the camera centres from the prompt image: consecutive frames are close views
        centres = {s: images[n]['c2w'][:3, 3] for s, n in stems.items()}
        order, left = [start], set(stems) - {start}
        while left:
            last = centres[order[-1]]
            order.append(min(left, key=lambda s: float(np.sum((centres[s] - last) ** 2))))
            left.remove(order[-1])
        (self.work / 'segment_order.json').write_text(json.dumps(order))
        photo = self.record['ingest']['photos'][0]['size']
        turned = self.record['sfm'].get('upright', {}).get('turns', 0) % 2
        k = w / photo[1 if turned else 0]  # photo pixels (upright) -> training pixels (undistortion shifts ignored)
        rescale = lambda text, sep: sep.join(
            ','.join(f'{float(v) * k:.1f}' for v in item.split(',')) for item in text.split(sep)
        )
        argv = shlex.split(SAM2_PYTHON) + [
            '-m',
            'igrid.capture.segment',
            '--frames',
            str(self.work / 'frames'),
            '--order',
            str(self.work / 'segment_order.json'),
            '--out',
            str(self.work / 'alpha'),
            '--candidates',
            str(npz),
            '--sheet',
            str(sheet),
        ]
        if self.o.box or self.o.points:
            prompt = 'manual'
            argv += ['--box', rescale(self.o.box, ';')] if self.o.box else []
            argv += ['--points', rescale(self.o.points, ';')] if self.o.points else []
        elif self.o.pick:
            prompt = 'pick'
            argv += ['--pick', self.o.pick]
        else:
            prompt = 'candidates' if self.o.candidates else 'auto'
            target = project(start)
            if target is None and not self.o.candidates:
                raise ValueError(f'the axis convergence lies behind the prompt frame {start}; choose --prompt-image')
            argv += ['--candidates-only'] if self.o.candidates else []
            argv += ['--auto-point', f'{target[0]:.1f},{target[1]:.1f}'] if target is not None else []
        sheet.parent.mkdir(exist_ok=True)
        shutil.rmtree(self.work / 'alpha', ignore_errors=True)
        (self.work / 'segment.json').unlink(missing_ok=True)
        subprocess.run(argv, check=True, cwd=ROOT, env=colmap.tool_environment(PYTHONPATH=str(ROOT)))
        record = json.loads((self.work / 'segment.json').read_text())
        if record.get('status') == 'need_pick':
            reason = 'the automatic prompt failed its checks' if prompt == 'auto' else 'candidates requested'
            raise SystemExit(
                f'{reason}: look at {sheet} and rerun with the numbers of the object (several = union):\n'
                f'  ... --mode object --scene {self.scene.name} --stages segment,convert,check --pick 3'
            )
        # a second pass prompted on the first frame with the box + clicks of the projected sparse points of
        # the object box (colmap.box_points / point_prompt; the box from the 3D vote of the first pass, so parts the
        # first pass misses in single frames, e.g. transparent blades, are in it); per pixel the larger probability
        # of the two passes (the second pass alone may drop parts the first keeps)
        from PIL import Image

        scale = w / frames['undistorted'][0]
        load = lambda: {s: np.asarray(Image.open(self.work / 'alpha' / f'{s}.png'), np.float32) / 255.0 for s in stems}
        first, first_record = load(), record
        xyz, ids = colmap.object_points(images, points, {stems[s]: a for s, a in first.items()}, scale)
        box_xyz, box_ids = colmap.box_points(images, points, xyz, ids)
        second_prompt = colmap.point_prompt(images[stems[order[0]]], box_xyz, box_ids, focal, w, h, scale)
        (self.work / 'segment_prompt.json').write_text(json.dumps(second_prompt))
        (self.work / 'segment.json').unlink()
        subprocess.run(
            argv + ['--prompt', str(self.work / 'segment_prompt.json')],
            check=True,
            cwd=ROOT,
            env=colmap.tool_environment(PYTHONPATH=str(ROOT)),
        )
        record = json.loads((self.work / 'segment.json').read_text())
        second = load()
        record['coverage'] = {}
        for s in stems:
            alpha = np.maximum(first[s], second[s])
            Image.fromarray(np.round(alpha * 255).astype(np.uint8)).save(self.work / 'alpha' / f'{s}.png')
            record['coverage'][s] = float((alpha > 0.5).mean())
        coverage = np.array(list(record['coverage'].values()))
        median = float(np.median(coverage))
        odd = [s for s, c in record['coverage'].items() if not 0.33 * median <= c <= 3 * median]
        if odd:
            print(
                f'WARNING: mask area far from the median in {odd}; check {self.scene}/check/masks.jpg (if the '
                f'object is wrong: --stages segment,convert,check --candidates, then --pick)',
                flush=True,
            )
        return dict(
            prompt=prompt,
            prompt_image=start,
            box=self.o.box,
            points=self.o.points,
            pick=self.o.pick,
            auto=first_record.get('auto'),
            box_points=len(box_ids),
            second_prompt=second_prompt,
            first_pass_median_coverage=float(np.median([(a > 0.5).mean() for a in first.values()])),
            second_pass_median_coverage=float(np.median([(a > 0.5).mean() for a in second.values()])),
            scale=k,
            median_coverage=median,
            unusual_coverage=odd,
        )

    def convert(self):
        _, images, points = self.model()
        frames = self.record['frames']
        w, h = frames['training']
        width, height = frames['undistorted']
        fx, fy, cx, cy = frames['pinhole']
        if abs(cx - width / 2) > 1 or abs(cy - height / 2) > 1 or abs(fx - fy) > 1e-3 * fx:
            raise ValueError(f'Undistorted camera is not a centred square-pixel pinhole: {frames["pinhole"]}')
        names = sorted(images)
        if self.o.mode == 'llff':
            cropped = frames.get('cropped', [width, height])[0]  # focal of the crop, scaled to images/
            hwf = (LLFF_FACTOR * h, LLFF_FACTOR * w, fx * LLFF_FACTOR * w / cropped)
            rows = colmap.poses_bounds(names, images, points, hwf)
            np.save(self.scene / 'poses_bounds.npy', rows)
            return dict(
                hwf=list(hwf),
                near=float(rows[:, -2].min()),
                far=float(rows[:, -1].max()),
                views=len(names),
                test=[frames['names'][n] for n in names[::8]],
            )
        from PIL import Image

        alphas = {
            n: np.asarray(Image.open(self.work / 'alpha' / (Path(n).stem + '.png')), np.float32) / 255.0 for n in names
        }
        xyz, object_ids = colmap.object_points(images, points, alphas, w / width)
        agreement = colmap.mask_agreement(images, xyz, alphas, fx * w / width)
        dropped = sorted(n for n, a in agreement.items() if a < colmap.MASK_AGREEMENT)
        if dropped:
            print(
                f'WARNING: dropped {len(dropped)} cameras whose pose disagrees with their mask: {dropped}', flush=True
            )
            images = {n: v for n, v in images.items() if n not in dropped}
            names = sorted(images)
        # training alpha: the SAM 2 alpha > .5 united with a square of the floor around the object
        # (colmap.ground_plane / ground_normalisation / square_alpha); object and square normalised together
        normal, point, plane = colmap.ground_plane(images, points, xyz, object_ids)
        rotation, centre, scale, square = colmap.ground_normalisation(xyz, normal, point)
        corners = np.array(
            [
                square['centre'] + sx * square['half'] * square['axes'][0] + sy * square['half'] * square['axes'][1]
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        )
        ground = dict(
            plane,
            factor=colmap.GROUND_FACTOR,
            square_corners=(scale * (corners @ rotation.T - centre)).tolist(),
            square_coverage={},
        )
        folder = self.scene / 'images'
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        for n in names:
            rgb = np.asarray(Image.open(self.work / 'frames' / (Path(n).stem + '.png')).convert('RGB'))
            floor = colmap.square_alpha(images[n]['c2w'], alphas[n].shape, fx * w / width, square)
            ground['square_coverage'][n] = float(floor.mean())
            alpha = np.maximum((alphas[n] > 0.5).astype(np.float32), floor)
            rgba = np.concatenate([rgb, np.round(alpha * 255).astype(np.uint8)[..., None]], -1)
            Image.fromarray(rgba, 'RGBA').save(folder / (Path(n).stem + '.png'))
        angle = 2 * np.arctan(w / (2 * fx * w / width))
        train, test = colmap.split(names, self.o.test_glob)
        for part, chosen in (('train', train), ('test', test)):
            colmap.write_json(
                self.scene / f'transforms_{part}.json',
                colmap.object_transforms(chosen, images, rotation, centre, scale, angle),
            )
        normalised = scale * (xyz @ rotation.T - centre)
        centres = np.array([scale * (rotation @ images[n]['c2w'][:3, 3] - centre) for n in names])
        inside = [n for n, c in zip(names, centres) if np.all(np.abs(c) < 1.5)]
        if inside:
            print(f'WARNING: cameras inside the [-1.5, 1.5]^3 box: {inside[:5]}', flush=True)
        np.save(self.work / 'object_points.npy', normalised.astype(np.float32))
        return dict(
            alpha='hard mask + floor square',
            ground=ground,
            object_points=len(xyz),
            dropped_cameras={n: agreement[n] for n in dropped},
            mask_agreement_min=float(min(agreement[n] for n in names)),
            rotation=rotation.tolist(),
            centre=centre.tolist(),
            scale=scale,
            camera_angle_x=float(angle),
            train=len(train),
            test=len(test),
            cameras_in_box=inside,
            camera_distance=[float(v) for v in np.percentile(np.linalg.norm(centres, axis=1), (0, 50, 100))],
        )

    def check(self):

        return previews(self)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('object', 'llff'), required=True)
    parser.add_argument(
        '--images',
        type=Path,
        help='folder of the photos (jpg/png), or a video file; needed by the ingest stage',
    )
    parser.add_argument(
        '--frames', type=int, default=200, help='video input: number of frames kept (sharpest per window)'
    )
    parser.add_argument('--scene', help=f'output {REAL_ROOT}/<mode>/<scene> (or --out)')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--stages', default=','.join(STAGES), help=f'comma list of {STAGES}')
    parser.add_argument('--long-side', type=int, help='training image long side (object 800, llff 1008)')
    parser.add_argument(
        '--camera-model',
        default='SIMPLE_RADIAL',
        help='COLMAP camera model (SIMPLE_PINHOLE for distortion-free renders)',
    )
    parser.add_argument(
        '--matcher',
        choices=('sequential', 'exhaustive', 'vocab_tree'),
        default='sequential',
        help='sequential (default; frames in the order of their names, with loop detection): videos and ordered '
        'photo series; exhaustive: unordered photo sets (all pairs, slower)',
    )
    parser.add_argument('--mapper', choices=('incremental', 'global'), default='incremental')
    parser.add_argument(
        '--vocab-tree',
        help=f'COLMAP vocabulary tree of the loop detection (sequential) or retrieval (vocab_tree); default '
        f'{COLMAP_VOCAB_TREE} (IGRID_COLMAP_VOCAB_TREE); none: sequential without loop detection',
    )
    parser.add_argument(
        '--colmap-option',
        action='append',
        default=[],
        help='COLMAP option command:Key=Value of feature_extractor, the matcher or the mapper (repeatable; overrides '
        'SFM_OPTIONS), e.g. feature_extractor:SiftExtraction.max_num_features=4096',
    )
    parser.add_argument(
        '--rotate',
        type=int,
        help='turn the frames by this many degrees counter-clockwise (0/90/180/270; '
        'default: object automatic from the orbit, llff none)',
    )
    parser.add_argument(
        '--aspect', default='4:3', help='llff: centred crop to this aspect before resizing (none: keep)'
    )
    parser.add_argument('--force-mode', action='store_true', help='continue when the camera path does not suit --mode')
    parser.add_argument('--test-glob', help='test views by name pattern (default every 8th sorted photo)')
    parser.add_argument(
        '--prompt-image',
        help='object: photo carrying the SAM 2 prompt (default: automatic, the photo '
        'that sees the object nearest to its centre)',
    )
    parser.add_argument('--pick', help='object: numbers of check/candidates.jpg forming the object, e.g. 3 or 3,5')
    parser.add_argument('--candidates', action='store_true', help='object: only write the numbered candidates')
    parser.add_argument('--box', help='object: SAM 2 box x0,y0,x1,y1 in the prompt photo pixels (instead of automatic)')
    parser.add_argument('--points', help='object: SAM 2 positive clicks x,y;x,y in the prompt photo pixels')
    o = parser.parse_args()
    if o.out is None:
        if not o.scene:
            parser.error('--scene or --out is required')
        o.out = REAL_ROOT / o.mode / o.scene
    o.long_side = o.long_side or LONG_SIDE[o.mode]
    stages = o.stages.split(',')
    if not set(stages) <= set(STAGES):
        parser.error(f'unknown stage in {o.stages}')
    if 'ingest' in stages and not o.images:
        parser.error('--images is required by the ingest stage')
    capture = Capture(o)
    capture.scene.mkdir(parents=True, exist_ok=True)
    capture.work.mkdir(exist_ok=True)
    capture.record['mode'] = o.mode
    for stage in STAGES:
        if stage in stages:
            print(f'[{stage}] ...', flush=True)
            started = time.perf_counter()
            capture.save(stage, getattr(capture, stage)(), started)


# --- check stage ---


def previews(capture):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    folder = capture.scene / 'check'
    folder.mkdir(exist_ok=True)
    sfm = capture.record['sfm']
    summary = dict(
        registered=f'{sfm["registered"]}/{sfm["photos"]}',
        points=sfm['points'],
        mean_reprojection_error=sfm['mean_reprojection_error'],
        warnings=capture.record['ingest']['warnings'],
    )
    if capture.o.mode == 'object':
        frames = []
        for part in ('train', 'test'):
            meta = json.loads((capture.scene / f'transforms_{part}.json').read_text())
            frames += [(part, f) for f in meta['frames']]
        centres = np.array([np.array(f['transform_matrix'])[:3, 3] for _, f in frames])
        test = np.array([part == 'test' for part, _ in frames])
        points = np.load(capture.work / 'object_points.npy')
        figure, axes = plt.subplots(1, 2, figsize=(12, 6))
        for ax, (i, j, label) in zip(axes, ((0, 1, 'top (x, y)'), (0, 2, 'side (x, z)'))):
            ax.scatter(points[:, i], points[:, j], s=1, c='0.4', label='object points')
            ax.scatter(centres[~test, i], centres[~test, j], s=12, c='tab:blue', label='train cameras')
            ax.scatter(centres[test, i], centres[test, j], s=12, c='tab:orange', label='test cameras')
            ax.add_patch(plt.Rectangle((-1.5, -1.5), 3, 3, fill=False, ec='tab:red', label='grid box'))
            ground = capture.record['convert'].get('ground')
            if ground:
                c = np.array(ground['square_corners'])[[0, 1, 2, 3, 0]]
                ax.plot(c[:, i], c[:, j], c='tab:green', label='floor square')
            ax.set_aspect('equal')
            ax.set_title(label)
        axes[0].legend(loc='upper right', fontsize=8)
        figure.savefig(folder / 'cameras.png', dpi=100, bbox_inches='tight')
        plt.close(figure)
        stems = [Path(f['file_path']).name for _, f in frames]
        tiles = []
        for stem in [stems[i] for i in np.linspace(0, len(stems) - 1, min(12, len(stems))).astype(int)]:
            rgba = np.asarray(Image.open(capture.scene / 'images' / f'{stem}.png'), np.float32) / 255.0
            a = rgba[..., 3:]
            tint = rgba[..., :3] * 0.35 + np.array([0.5, 0, 0])
            tile = Image.fromarray((np.clip(rgba[..., :3] * a + tint * (1 - a), 0, 1) * 255).astype(np.uint8))
            tile.thumbnail((400, 400))
            tiles.append(np.asarray(tile))
        h, w = tiles[0].shape[:2]
        tiles = [np.asarray(Image.fromarray(t).resize((w, h))) for t in tiles]
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        rows = [np.concatenate(tiles[i : i + 4], 1) for i in range(0, len(tiles), 4)]
        Image.fromarray(np.concatenate(rows, 0)).save(folder / 'masks.jpg', quality=90)
        summary.update(capture.record['convert'], rotation=None)
        if summary.get('ground'):
            coverage = list(summary['ground']['square_coverage'].values())
            summary['ground'] = dict(summary['ground'], square_coverage=[min(coverage), float(np.median(coverage))])
    else:
        rows = np.load(capture.scene / 'poses_bounds.npy')
        centres = rows[:, :15].reshape(-1, 3, 5)[:, :, 3]
        figure, axes = plt.subplots(1, 2, figsize=(12, 5))
        centred = centres - centres.mean(0)
        basis = np.linalg.svd(centred)[2]
        flat = centred @ basis.T
        axes[0].scatter(flat[:, 0], flat[:, 1], c=np.arange(len(flat)) % 8 == 0, cmap='coolwarm', s=20)
        axes[0].set_title('camera centres, principal plane (red: test)')
        axes[0].set_aspect('equal')
        axes[1].plot(rows[:, -2], label='near')
        axes[1].plot(rows[:, -1], label='far')
        axes[1].set_title('depth bounds per view')
        axes[1].legend()
        figure.savefig(folder / 'cameras.png', dpi=100, bbox_inches='tight')
        plt.close(figure)
        summary.update(
            near=float(rows[:, -2].min()),
            far=float(rows[:, -1].max()),
            views=len(rows),
            camera_spread=[float(v) for v in np.ptp(flat, 0)],
        )
    print(json.dumps(summary, indent=1), flush=True)
    return summary


if __name__ == '__main__':
    main()
