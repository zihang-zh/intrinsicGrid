"""Training pipelines, one call = one scene and seed (train.py). Object scenes (NeRF-Synthetic, Synthetic4Relight,
own object captures): prefix (resolution 128 -> 256 -> 512 with the local priors) -> fit (RGB loss only) -> material
labels and alignment -> residual refinement with frozen R, S and density -> brightness calibration -> outputs and test
metrics. Forward-facing scenes (LLFF, own forward-facing captures): the same stages on an NDC grid, with total
variation, density-threshold pruning at upsampling and a random training background. Ground-truth alpha and albedo
are read only by the evaluation."""

import gc
import json
import time
from pathlib import Path
import math
import numpy as np

from igrid.config import buffer_rule, describe, training_args
from igrid.config import check_output, compile_extensions, log
from igrid.config import RUN_IMAGES, update_record, write
from igrid.paths import LLFF_ROOT, NERF_SYNTHETIC_ROOT as NERF_ROOT, ROOT
from igrid.paths import S4R_ROOT


# --- object scenes (NeRF-Synthetic, Synthetic4Relight, own object captures) ---

NERF_SCENES = ('chair', 'drums', 'ficus', 'hotdog', 'lego', 'materials', 'mic', 'ship')
NERF_OUTPUT = ROOT / 'outputs/nerf_synthetic'
REAL_OBJECT_OUTPUT = ROOT / 'outputs/real_object'
S4R_SCENES = ('air_baloons', 'chair', 'hotdog', 'jugs')
S4R_OUTPUT = ROOT / 'outputs/s4r'
S4R_CONFIG = ROOT / 'configs/s4r.conf'
REAL_OBJECT_OVERRIDES = ('ALPHA_MASK=on',)  # own captures use the predicted alpha by default
NERF_CONFIG = ROOT / 'configs/nerf_synthetic.conf'


# object dataset -> (scenes, data root, configuration, output root); own object captures use the NeRF-Synthetic one
OBJECT_DATASETS = dict(
    nerf_synthetic=(NERF_SCENES, NERF_ROOT, NERF_CONFIG, NERF_OUTPUT),
    s4r=(S4R_SCENES, S4R_ROOT, S4R_CONFIG, S4R_OUTPUT),
)


def data_root(cfg, default):
    """DATA_ROOT of the configuration (~ expanded) or, when empty, the default root of igrid/paths.py."""
    return Path(cfg['DATA_ROOT']).expanduser() if cfg['DATA_ROOT'] else default


def read_object_config(path=NERF_CONFIG, seed=None, overrides=()):
    """The configuration of an object dataset (igrid.config.read_config, scene type object)."""
    from igrid.config import read_config

    return read_config(path, 'object', overrides, seed)


def alpha_mask(cfg, data):
    """ALPHA_MASK: on (default) uses the training-view alpha only to composite the random-background
    RGB target (BACKGROUND_TRAIN=gt_random, igrid/train/trainer.py); it switches itself off when some training view has no
    alpha. Off: the fixed white background (BACKGROUND_TRAIN=fixed; never a random background without alpha on
    synthetic data). Sets cfg['BACKGROUND_TRAIN'] and returns the record for the log and metrics.json."""
    from igrid.data import alpha_available

    if cfg['ALPHA_MASK'] not in ('on', 'off'):
        raise ValueError('ALPHA_MASK must be on or off')
    if cfg['ALPHA_MASK'] == 'off':
        record = dict(requested='off', enabled=False, source=None, reason='ALPHA_MASK=off')
    else:
        available, detail = alpha_available(data)
        record = dict(
            requested='on',
            enabled=available,
            source=detail if available else None,
            reason='alpha found in every training view' if available else f'auto-off: {detail}',
        )
    cfg['BACKGROUND_TRAIN'] = 'gt_random' if record['enabled'] else 'fixed'
    record['background_train'] = cfg['BACKGROUND_TRAIN']
    return record


def plan_object(dataset, scene, seed, out=None, overrides=(), data=None):
    """Configuration, data folder, schedule, image shape and output of an object scene."""
    data_given = data is not None
    if dataset == 'real_object':  # own capture: the real-capture defaults first, then --set
        data = Path(data).resolve()
        cfg = read_object_config(NERF_CONFIG, seed, REAL_OBJECT_OVERRIDES + tuple(overrides))
        output = REAL_OBJECT_OUTPUT
    else:
        scenes, root, config, output = OBJECT_DATASETS[dataset]
        if scene not in scenes:
            raise ValueError(f'Unknown {dataset} scene {scene}; expected one of {scenes}')
        cfg = read_object_config(config, seed, overrides)
        data = data_root(cfg, root) / (f'{scene}_city' if dataset == 'nerf_synthetic' else scene)
    cfg['ALPHA_MASK_RECORD'] = alpha_mask(cfg, data)
    schedule, shape = describe(cfg, data, capture=data_given)
    return cfg, data, schedule, shape, Path(out) if out else output / scene / f'seed{cfg["SEED"]}'


def run_object(dataset, scene, seed=None, out=None, dry_run=False, smoke=None, overrides=(), data=None, diagnose=False):
    """One object scene: plan, then the training pipeline."""
    from igrid.train import materials as align

    real = dataset == 'real_object'
    cfg, data, schedule, shape, out = plan_object(dataset, scene, seed, out, overrides, data)
    if smoke:  # bounded local check: short stages, every step of the pipeline
        schedule, shape = describe(cfg, data, smoke=True, capture=real)
        out = Path(smoke).resolve()
    check_output(out)
    result = dict(
        status='running',
        dataset=f'real_{scene}' if real else f'{scene}_city' if dataset == 'nerf_synthetic' else f's4r_{scene}',
        seed=int(cfg['SEED']),
        overrides=list(REAL_OBJECT_OVERRIDES + tuple(overrides) if real else overrides),
        configuration_file=str(S4R_CONFIG if dataset == 's4r' else NERF_CONFIG),
        configuration=cfg,
        data_path=str(data),
        data_root=str(data.parent),
        schedule=schedule.record(),
        images=shape,
        alpha_mask=cfg.pop('ALPHA_MASK_RECORD'),
        alignment=dict(
            align.SPEC,
            level=float(cfg['ALIGN_BANDWIDTH']),
            epochs=cfg['ALIGN_EPOCHS'],
            teacher_opacity=align.TEACHER_OPACITY,
        ),
        suffix=dict(start=schedule.end, steps=int(cfg['RESIDUAL_STEPS']), frozen_base=True),
    )
    if dry_run:
        print(json.dumps(result | dict(output=str(out)), indent=2, default=str))
        return
    pipeline_object(cfg, data, schedule, out, result, smoke, diagnose)


def pipeline_object(cfg, data, schedule, out, result, smoke=None, diagnose=False):
    """Prefix -> materials.run (fit, alignment, residual refinement, calibration, outputs), writing out/metrics.json.
    diagnose: also the prefix weights (prefix.npz), the stage overviews and events.jsonl."""
    from igrid.train import materials as align

    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    from igrid.config import PROGRESS, run_log
    from igrid.train.materials import progress_plan

    with run_log(out, events=diagnose):
        try:
            result['compilation'] = compile_extensions()
            import torch
            from igrid.data import cached_alpha, cached_rgb
            from igrid.data import Inputs
            from igrid.train.priors import Buffer
            from igrid.train.trainer import Clustering, Diagnostics, decompose

            PROGRESS.begin(**progress_plan(cfg, schedule, bool(smoke)))
            log('configuration', result)
            log('alpha_mask', result['alpha_mask'])
            # ALPHA_MASK: the training alpha only composites the random-background target (gt_random).
            inputs = Inputs(
                cached_rgb(data, cfg['SCALE']),
                alpha_folder=cached_alpha(data, cfg['SCALE']) if cfg['BACKGROUND_TRAIN'] == 'gt_random' else None,
            )
            diagnostics = Diagnostics(out, data, cfg, log)
            clustering = Clustering(cfg, schedule, inputs, log, diagnostics=diagnostics)  # stops before any clustering
            prior = Buffer(buffer_rule(cfg), log)
            args = training_args(cfg)
            torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
            grid, stages = decompose(args, schedule, inputs, clustering, log, prior, stop_before_cluster=True)
            result['prefix_peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
            result['prefix_seconds'] = time.perf_counter() - tick - diagnostics.seconds
            result['prefix_training_seconds'] = result['prefix_seconds'] - stages['loading_seconds']
            if diagnose:  # the prefix model for evaluate.py --prefix, and its overview
                grid.save(str(out / 'prefix.npz'))
                diagnostics.precluster(grid, schedule.first)
            result['prefix'] = dict(stages=stages)
            handoff = grid  # the fit continues from the prefix grid in memory
            del grid, clustering, diagnostics, prior, inputs
            gc.collect()
            torch.cuda.empty_cache()
            align.run(cfg, data, schedule, handoff, out, result, smoke=bool(smoke), diagnose=diagnose)
            del handoff
            result['status'] = 'complete'
        except Exception as error:
            result.update(status='failed', error=f'{type(error).__name__}: {error}')
            import traceback

            traceback.print_exc()
            raise
        finally:
            result['total_pipeline_seconds'] = time.perf_counter() - started
            write(out, result)
            log('pipeline_finished', dict(status=result['status']))


# --- forward-facing scenes (LLFF, own forward-facing captures) ---

LLFF_SCENES = ('fern', 'flower', 'fortress', 'horns', 'leaves', 'orchids', 'room', 'trex')
LLFF_OUTPUT = ROOT / 'outputs/llff'
LLFF_CONFIG = ROOT / 'configs/llff.conf'


def read_llff_config(overrides=(), seed=None):
    """The LLFF configuration (igrid.config.read_config, scene type forward)."""
    from igrid.config import read_config as read

    return read(LLFF_CONFIG, 'forward', overrides, seed)


def llff_train_shape(data_path, scale):
    """(training images, height, width) of the LLFF training split (poses and image sizes only)."""
    from igrid.data import SfMData

    sfm = SfMData(str(data_path), scale=scale, hold_every=8)
    train = [i for i in sfm.imgs if i % 8 > 0]
    return len(train), int(sfm.ref_cam['height']), int(sfm.ref_cam['width'])


def plan_llff(scene, seed=None, out=None, overrides=(), data=None):
    data_given = data is not None
    from igrid.config import Schedule, capture_scale, step_budget

    if data is None and scene not in LLFF_SCENES:
        raise ValueError(f'Unknown LLFF scene {scene}; expected one of {LLFF_SCENES} (or --data)')
    cfg = read_llff_config(tuple(overrides), seed)
    output = LLFF_OUTPUT if data is None else ROOT / 'outputs/real_llff'
    data = data_root(cfg, LLFF_ROOT) / scene if data is None else Path(data).resolve()
    if not (data / 'poses_bounds.npy').is_file() or not (data / 'images').is_dir():
        raise FileNotFoundError(
            f'{data}: no LLFF dataset (poses_bounds.npy, images/); for an own capture run the '
            'preprocessing first (capture.py --mode llff, stages frames,convert)'
        )
    n, h, w = llff_train_shape(data, float(cfg['SCALE']))
    epoch = math.ceil(n * h * w / int(cfg['BATCH_SIZE']))
    cfg = step_budget(cfg, epoch, capture_scale(cfg, n) if data_given else 1.0)
    schedule = Schedule(cfg, epoch)
    shape = dict(views=n, height=h, width=w, rays=n * h * w, steps_per_epoch=epoch)
    return cfg, data, schedule, shape, Path(out) if out else output / scene / f'seed{cfg["SEED"]}'


# --- finished runs (rendering, editing, scoring) ---

# released weights (final.npz, labels.npz, cameras.npz without metrics.json): dataset -> (scenes, data root,
# configuration, scene type)
RELEASED = dict(
    nerf_synthetic=(NERF_SCENES, NERF_ROOT, NERF_CONFIG, 'object'),
    s4r=(S4R_SCENES, S4R_ROOT, S4R_CONFIG, 'object'),
    llff=(LLFF_SCENES, LLFF_ROOT, LLFF_CONFIG, 'forward'),
)


def run_settings(run, data=None):
    """What rendering, editing and scoring need of a finished run: dict(dataset, scene, cfg, data_path, K, details).
    From <run>/metrics.json when it holds the training record (details); otherwise (released weights: final.npz,
    labels.npz and cameras.npz only) the dataset and scene from the folder names <dataset>/<scene>[/seed<seed>], the
    configuration of configs/<dataset>.conf with the code defaults (equal to the saved one in every key used after
    training; they differ only in the training schedule), the data folder of igrid/paths.py, K = 1 (the material
    brightness calibration is in final.npz) and details = {}. data: dataset scene folder replacing that data folder."""
    from igrid.config import read_config

    run = Path(run).resolve()
    record = run / 'metrics.json'
    document = json.loads(record.read_text()) if record.is_file() else {}
    details = document.get('details')  # a metrics.json written only by evaluate.py has the protocol section only
    if details:
        from igrid.evaluate import dataset_of

        dataset, scene = dataset_of(document)
        cfg, data_path = details['configuration'], Path(details['data_path'])
        K = details.get('calibration', {}).get('K', 1.0)
    else:
        folder = run.parent if run.name.startswith('seed') else run
        dataset, scene = folder.parent.name, folder.name
        if dataset not in RELEASED or scene not in RELEASED[dataset][0]:
            raise FileNotFoundError(
                f'{run}: no metrics.json with the training record, and the folder is not '
                f'<dataset>/<scene>[/seed<seed>] of a released dataset ({", ".join(RELEASED)})'
            )
        _, root, config, kind = RELEASED[dataset]
        cfg = read_config(config, kind)
        data_path = data_root(cfg, root) / (f'{scene}_city' if dataset == 'nerf_synthetic' else scene)
        K, details = 1.0, {}
    K = float(K)
    if not math.isfinite(K) or K <= 0:
        raise ValueError(f'{run}: invalid calibration K {K}')
    return dict(
        dataset=dataset,
        scene=scene,
        cfg=cfg,
        data_path=Path(data) if data else data_path,
        K=K,
        details=details,
    )


def panels(values, target, background=1.0):
    """RGB | GT | R | S/(1+S) | |residual| | opacity (uint8 row); R and S on the background of the RGB."""
    from igrid.render import on_background

    rgb, r, s, re, a = values
    tiles = [
        np.clip(rgb, 0, 1),
        target,
        on_background(r, a, background),
        on_background(np.repeat(s / (1 + s), 3, -1), a, background),
        np.clip(np.abs(re), 0, 1),
        np.repeat(a, 3, -1),
    ]
    return (np.concatenate(tiles, 1) * 255 + 0.5).astype(np.uint8)


def overview_png(grid, test, out, tag, panel_views=None):
    """RUN_IMAGES[tag]: panels RGB | GT | R | S/(1+S) | |residual| | opacity of the test views (no metrics; protocol
    v2 scores the final and prefix models after training)."""
    import torch
    from PIL import Image
    from igrid.render import components
    from igrid.data import camera

    rows = []
    with torch.no_grad():
        for i in range(len(test.c2w)) if panel_views is None else panel_views:
            values = components(grid, camera(test, i))
            rows.append(
                panels([v.cpu().numpy() for v in values], test.gt[i].float().numpy(), grid.opt.background_brightness)
            )
    Image.fromarray(np.concatenate(rows, 0)).save(out / RUN_IMAGES[tag])


def pipeline_llff(cfg, data, schedule, out, result, log, smoke=False, diagnose=False):
    from igrid.config import compile_extensions
    from igrid.config import training_args
    from igrid.data import LLFFInputs

    result['compilation'] = compile_extensions()
    inputs = LLFFInputs(data, cfg['SCALE'])
    args = training_args(cfg)
    test = inputs.test_views()
    from igrid.render import write_cameras

    write_cameras(out, test, llff=True)  # cameras.npz: the editor opens the run without the dataset
    handoff = train_llff_prefix(cfg, data, schedule, out, result, log, args, inputs, test, diagnose)
    train_llff_fit(cfg, schedule, out, result, log, smoke, args, inputs, test, handoff, diagnose)


def train_llff_prefix(cfg, data, schedule, out, result, log, args, inputs, test, diagnose=False):
    """Prefix (reconstruction with the local priors) to the fit start; returns the prefix grid."""
    import torch
    from igrid.train.trainer import decompose
    from igrid.train.trainer import Clustering
    from igrid.train.priors import Buffer
    from igrid.config import buffer_rule

    clustering = Clustering(cfg, schedule, inputs, log)
    prior = Buffer(buffer_rule(cfg), log)
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    grid, stages = decompose(args, schedule, inputs, clustering, log, prior, stop_before_cluster=True)
    torch.cuda.synchronize()
    result['prefix_peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
    result['prefix_training_seconds'] = time.perf_counter() - tick - stages['loading_seconds']
    if diagnose:  # the prefix model for evaluate.py --prefix, and its overview
        grid.save(str(out / 'prefix.npz'))
        overview_png(grid, test, out, 'precluster', panel_views=(0, 1))
    result['prefix'] = dict(stages=stages)
    del clustering, prior
    gc.collect()
    torch.cuda.empty_cache()
    return grid


def train_llff_fit(cfg, schedule, out, result, log, smoke, args, inputs, test, handoff, diagnose=False):
    """Fit -> alignment -> residual refinement -> calibration -> outputs."""
    import torch
    from igrid.train.trainer import decompose
    from igrid.train import materials as align
    from igrid.train import materials as el

    fit_prior = align.AlignPrior(cfg, schedule, inputs, log, smoke_steps=200 if smoke else None, spec=align.SPEC)
    if diagnose:
        fit_prior.overview_hook = lambda grid, name: overview_png(grid, test, out, name)  # fit / aligned
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    grid, stages = decompose(
        args,
        schedule,
        inputs,
        fit_prior,
        log,
        buffer_prior=None,
        cluster_checkpoint=handoff,
        joint_suffix=True,
    )
    del handoff
    torch.cuda.synchronize()
    result['post_prefix_training_seconds'] = time.perf_counter() - tick - stages['loading_seconds']
    result['training_seconds'] = result['prefix_training_seconds'] + result['post_prefix_training_seconds']
    result['training_peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
    result['decomposition'] = stages | dict(events=fit_prior.events, refreshes=fit_prior.refreshes)
    result['alignment_record'] = fit_prior.alignment
    result['stage_timing'] = dict(getattr(fit_prior, 'timing', {}))
    lab, level = fit_prior.lab, fit_prior.level
    el.summarize(lab, result.setdefault('labels', {}))
    from igrid.train.materials import calibrate

    result['material_gauge'] = calibrate(grid, lab['rows'].cpu().numpy(), np.asarray(lab['material'][level]), log)
    for key in ('post_prefix_training_seconds', 'training_seconds'):  # calibration counts as training
        result[key] += result['material_gauge']['seconds']
    el.stage_records(result, stages, lab, grid)
    el.save_labels(lab, out / 'labels.npz', grid)
    grid.save(str(out / 'final.npz'))
    fit_prior.release()
    # overview of the in-memory final model (after the calibration)
    tick = time.perf_counter()
    grid.requires_grad_(False)
    el.eval_mode(grid)
    # eval_mode sets the white background of the synthetic datasets; LLFF renders empty rays with its own grey (0.5).
    grid.opt.background_brightness = float(cfg['BACKGROUND_BRIGHTNESS'])
    overview_png(grid, test, out, 'final')
    if diagnose:
        el.labels_output(grid, test, lab, out)
    result['model'] = dict(resolution=list(grid.links.shape), voxels=int(grid.capacity))
    result['evaluation_seconds'] = time.perf_counter() - tick
    log('outputs', dict(seconds=result['evaluation_seconds']))


def run_llff(scene, seed=None, out=None, overrides=(), dry_run=False, smoke=None, data=None, diagnose=False):
    from igrid.config import check_output

    cfg, data, schedule, shape, out = plan_llff(scene, seed, out, overrides, data)
    if smoke:
        # bounded local path check: short phases, short fit/alignment/suffix, quarter grid
        cfg.update(
            START_256='300',
            START_512='600',
            START_FIT='1000',
            START_ALIGN='1500',
            START_RESIDUAL='1550',
            TOTAL_STEPS='1600',
            CACHE_STEPS='400',
            CLUSTER_FIT_FRACTIONS='0,1/10,2/10,3/10,4/10',
            GRID_SHAPES='64,64,32;128,128,32;352,289,32',
        )
        from igrid.config import Schedule, step_budget

        cfg = step_budget(cfg, shape['steps_per_epoch'])
        schedule = Schedule(cfg, shape['steps_per_epoch'])
        out = Path(smoke).resolve()
    result = dict(
        status='running',
        dataset=f'llff_{scene}',
        seed=int(cfg['SEED']),
        configuration=cfg,
        overrides=list(overrides),
        data_path=str(data),
        images=shape,
        schedule=schedule.record(),
    )
    if dry_run:
        print(json.dumps(result | dict(output=str(out)), indent=2, default=str))
        return
    check_output(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    from igrid.config import PROGRESS, run_log
    from igrid.train.materials import progress_plan

    with run_log(out, events=diagnose):
        from igrid.config import log

        try:
            PROGRESS.begin(**progress_plan(cfg, schedule, bool(smoke)))
            log('configuration', result)
            pipeline_llff(cfg, data, schedule, out, result, log, smoke=bool(smoke), diagnose=diagnose)
            result['status'] = 'completed'
        except Exception as error:
            result.update(status='failed', error=f'{type(error).__name__}: {error}')
            import traceback

            traceback.print_exc()
            raise
        finally:
            result['total_pipeline_seconds'] = time.perf_counter() - started
            metrics = dict(status=result['status'])
            if 'model' in result:
                metrics |= dict(
                    training_seconds=result['training_seconds'],
                    voxels=result['model']['voxels'],
                    training_peak_gpu_gib=result['training_peak_gpu_allocated_bytes'] / 2**30,
                )
            update_record(out, metrics=metrics, details=result)
            log('pipeline_finished', dict(status=result['status']))


DATASETS = ('nerf_synthetic', 's4r', 'llff', 'real_object', 'real_llff')


def run(dataset, scene, seed=None, out=None, dry_run=False, smoke=None, overrides=(), data=None, diagnose=False):
    """Train one scene of a dataset (train.py)."""
    if dataset in ('real_object', 'real_llff') and data is None:
        raise ValueError(f'--dataset {dataset} needs --data <folder written by capture.py>')
    common = dict(seed=seed, out=out, dry_run=dry_run, smoke=smoke, overrides=overrides, data=data, diagnose=diagnose)
    if dataset in ('nerf_synthetic', 's4r', 'real_object'):
        return run_object(dataset, scene, **common)
    if dataset in ('llff', 'real_llff'):
        return run_llff(scene, **common)
    raise ValueError(f'Unknown dataset {dataset}; expected one of {DATASETS}')
