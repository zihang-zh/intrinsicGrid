"""Configuration and run bookkeeping of the training pipelines: the defaults of the method and of the scene types, the
dataset configuration files and --set overrides, ablations, the training schedule (stage lengths, learning-rate and
loss clocks), the metrics.json record, and the training log (train.log, events.jsonl, progress)."""

from __future__ import annotations

import contextlib
import json
import math
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from igrid.data import image_path

# --- configuration ---

DEFAULTS = {
    'BLACK_NEUTRAL_RANGE': '0.04',
    'CHROMA_WHITE_MIN': '0.80',
    'CHROMA_WHITE_TARGET': '0.95',
    'CHROMA_BLACK_MAX': '0.15',
    'CHROMA_BLACK_TARGET': '0.05',
    'CHROMA_WHITE_ENABLED': '0',  # no white chroma protection; black protection kept.
    'BLACK_PROTECTION': '1',  # dark-neutral prior in the prefix (0 on forward-facing scenes)
    'SCALE': '1',
    'WHITE_BKGD': '1',
    'SEED': '20261013',
    'INTERP_TYPE': 'trilinear',
    'ALBEDO_INTERP_TYPE': 'trilinear',
    'REGION_INTERP_TYPE': 'nearest',
    'INITIAL_ALBEDO': '0.5',
    'INITIAL_SHADING': '1.0',
    'INIT_SIGMA': '0.1',
    'INIT_SIGMA_LR': '30',
    'BATCH_SIZE': '10240',
    'W_MSE': '1.0',
    'DENSITY_SPARSITY': '0.01',
    'DENSITY_SPARSITY_LATE': '0.001',
    'OPACITY_BETA': '1e-3',
    'BETA_EPS': '1e-3',
    'BETA_RAY_BATCH_SIZE': '256',
    'OBSERVED_CHROMA_BATCH_SIZE': '262144',
    'OBSERVED_CHROMA_MIN_SAMPLE_WEIGHT': '1e-4',
    'OBSERVED_VALID_BASIS_MASS_MIN': '0.5',
    'OBSERVED_INTENSITY_RELIABILITY_STRENGTH': '0.8',
    'OBSERVED_Q_SCALE_SIGMA_THRESH': '0.1',
    'SURFACE_SIGMA_THRESH': '0.1',
    'SURFACE_Q_MIN': '1e-2',
    'SURFACE_Q_SCALE_EPS': '1e-8',
    'LIV_CHROMA_ALPHA': '15.0',
    'LIV_REFLECTANCE_P': '0.8',
    'LIV_REFLECTANCE_EPS': '1e-3',
    'LIV_PRIOR_DENOM_EPS': '1e-8',
    'LIV_VOXEL_SAMPLE_FRACTION': '0.01',
    'PRIOR_REFLECTANCE_SMOOTH': '0.15',
    'PRIOR_SHADING_SMOOTH': '0.05',
    'PRIOR_CHROMA': '0.50',
    'WEIGHT_DECAY': '0.00019375',
    'DENSITY_WEIGHT_DECAY': '0.00019375',
    'ALBEDO_WEIGHT_DECAY': '0.0',
    'SHADING_WEIGHT_DECAY': '0.0',
    'RESIDUAL_WEIGHT_DECAY': '0.0',
    'ADAM_BETA1': '0.9',
    'ADAM_BETA2': '0.999',
    'ADAM_EPS': '1e-8',
    'LR_DENSITY_FINAL': '5e-2',
    'LR_FIELD_INITIAL': '1e-2',  # field LR at the start of the 128 phase (decays to LR_FIELD_FINAL)
    'LR_FIELD_FINAL': '1e-3',
    'GRID_RESOLUTIONS': '128,256,512',  # voxel resolution of the three phases (labels stay 128/256/512)
    'LR_DENSITY_DELAY_MULT': '1e-2',
    'DISTORTION_WEIGHT': '0',
    # spread estimate of the KDE bandwidth (labels): mad = 1.4826 x weighted median absolute deviation; scott.
    'MATERIAL_BANDWIDTH': 'mad',
    # valley merge: two level-1 KDE modes inside one level-2 group stay apart when the valley between them is deeper
    # than tau x the smaller peak.
    'MATERIAL_VALLEY_TAU': '0.7',
    # alignment level: bandwidth multiple of the coarsest label level, where alignment and calibration run.
    'ALIGN_BANDWIDTH': '2',
    'CLUSTER_FIT_FRACTIONS': '0,1/10,2/10,3/10,4/10',
    'BETA_256_FRACTION': '1/5',
    'LR_DENSITY_DECAY_EPOCHS': '250000/1563',
    'LR_DENSITY_DELAY_EPOCHS': '2000/1563',
    'PREFIX_FIELD_END_EPOCHS': '36',
    'RESIDUAL_L2': '0.1',
    'RESIDUAL_STEPS': '6000',
    'RESIDUAL_LR_INITIAL': '0.0001',
    'RESIDUAL_LR_FINAL': '0.001',
    'RESIDUAL_L2_START': '1.0',  # residual L2 at 128/256, then linear to RESIDUAL_L2 over the 512 prefix
    'ADAM_STATE_DTYPE': 'fp32',  # bf16: half the memory of the Adam moments
    'TV_REFLECTANCE': '0',  # sparse TV on log R, log S and the residual (0: off)
    'TV_SHADING': '0',
    'TV_RESIDUAL': '0',
    # folder holding the dataset's scene folders (~ expanded); empty: igrid/paths.py. Own captures use --data.
    'DATA_ROOT': '',
}

# Defaults of the scene type: object (NeRF-Synthetic layout, white background: NeRF-Synthetic, Synthetic4Relight, own
# object captures) and forward (forward-facing NDC scenes: LLFF, own forward-facing captures).
TYPE_DEFAULTS = dict(
    object=dict(
        MAX_GRID_ELEMENTS='44000000',
        CACHE_STEPS='15625',
        ALPHA_MASK='off',
    ),
    forward=dict(
        MAX_GRID_ELEMENTS='70000000',
        CACHE_STEPS='7815',
        WHITE_BKGD='0',
        BACKGROUND_TRAIN='random',
        BATCH_SIZE='5000',
        STEP_SIZE='0.5',
        SIGMA_THRESH='1e-8',
        STOP_THRESH='1e-7',
        RESAMPLE_MODE='sigma',
        RESAMPLE_DENSITY_THRESH='5',
        INIT_SIGMA_LR='5',
        LR_DENSITY_FINAL='8.333e-3',
        TV_DENSITY='1e-3',
        TV_SPARSITY='0.01',
        BLACK_PROTECTION='0',
    ),
)
# Training length of a dataset configuration: the step at which each stage starts and the total; the stages are
# resolution 128 (from step 0), 256, 512 (prefix with the local priors), fit, R alignment and the residual stage.
STAGE_KEYS = ('START_256', 'START_512', 'START_FIT', 'START_ALIGN', 'START_RESIDUAL', 'TOTAL_STEPS')


def read_file(path):
    """KEY=value lines of a configuration file."""
    import shlex

    values = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        words = shlex.split(line, comments=True)
        if not words:
            continue
        key, sep, value = words[0].partition('=')
        if len(words) != 1 or not sep or key in values:
            raise ValueError(f'{path}:{number}: expected one unique KEY=value')
        values[key] = value
    return values


def read_config(path, kind, overrides=(), seed=None, extra=None, required=STAGE_KEYS):
    """DEFAULTS, the scene type's TYPE_DEFAULTS, the dataset file at path, extra, --set overrides and --seed."""
    values = read_file(path)
    missing = [k for k in required if k not in values]
    if missing:
        raise ValueError(f'{path}: missing {missing}')
    cfg = DEFAULTS | TYPE_DEFAULTS[kind] | values | dict(extra or {})
    for item in overrides:
        key, _, value = item.partition('=')
        if key not in cfg and key not in STAGE_KEYS:
            raise ValueError(f'--set {item}: unknown key {key}')
        cfg[key] = value
    if seed is not None:
        cfg['SEED'] = str(int(seed))
    cfg['SCENE_TYPE'] = kind
    return cfg


def buffer_rule(cfg):
    """Black/white (dark-neutral) supervision rule of the scene configuration."""
    rule = {
        name: float(cfg.get(key, DEFAULTS[key]))
        for name, key in [
            ('chroma_range_max', 'BLACK_NEUTRAL_RANGE'),
            ('white_min', 'CHROMA_WHITE_MIN'),
            ('white_target', 'CHROMA_WHITE_TARGET'),
            ('black_max', 'CHROMA_BLACK_MAX'),
            ('black_target', 'CHROMA_BLACK_TARGET'),
        ]
    }
    for key in ('chroma_range_max', 'white_min', 'white_target', 'black_max', 'black_target'):
        if not isinstance(rule.get(key), (int, float)) or not math.isfinite(rule[key]):
            raise ValueError(f'Invalid buffer parameter: {key}')
    if not (
        0 <= rule['chroma_range_max'] <= 1
        and 0 < rule['black_target'] < rule['black_max'] < rule['white_min'] < rule['white_target'] <= 1
    ):
        raise ValueError('Invalid black/white buffer thresholds')
    white = cfg.get('CHROMA_WHITE_ENABLED', DEFAULTS['CHROMA_WHITE_ENABLED'])
    if white not in ('0', '1'):
        raise ValueError('CHROMA_WHITE_ENABLED must be 0 or 1')
    if white == '0':
        rule['white_enabled'] = False  # no white tags; black tags unchanged
    black = cfg.get('BLACK_PROTECTION', '1')
    if black not in ('0', '1'):
        raise ValueError('BLACK_PROTECTION must be 0 or 1')
    if black == '0':
        rule['black_enabled'] = False  # forward-facing scenes: no black tags
    return rule


# --smoke of the object datasets: 1 + 1 epochs, a 512 phase ending on an epoch boundary, 1 residual step
SMOKE_LENGTH = dict(EPOCHS_128='1', EPOCHS_256='1', EPOCHS_512='2563/1563', RESIDUAL_STEPS='1')


def describe(cfg, folder, smoke=False, capture=False):
    """Schedule and image shape of an object dataset (NeRF-Synthetic layout); cfg gets the epoch fractions. capture:
    an own capture, whose training length scales with its number of training images (schedule.capture_scale)."""
    from igrid.data import image_size

    meta = json.loads((Path(folder) / 'transforms_train.json').read_text())
    if not meta['frames']:
        raise ValueError('No training views')
    shapes = set()
    for frame in meta['frames']:
        shapes.add(tuple(round(v * float(cfg['SCALE'])) for v in image_size(image_path(folder, frame))))
    if len(shapes) != 1:
        raise ValueError('Training views must have a common image size')
    width, height = shapes.pop()
    if min(width, height) <= 0:
        raise ValueError('Empty resized image')
    rays = len(meta['frames']) * width * height
    epoch = (rays + int(cfg['BATCH_SIZE']) - 1) // int(cfg['BATCH_SIZE'])
    step_budget(cfg, epoch, capture_scale(cfg, len(meta['frames'])) if capture else 1.0)
    if smoke:
        cfg.update(SMOKE_LENGTH)
    return Schedule(cfg, epoch), dict(views=len(meta['frames']), width=width, height=height, rays=rays)


# Settings of a training run read by the trainer, the data loaders and the renderer options (training_args):
# field -> (configuration key, type, value when the configuration has no such key). Fields without a key are fixed.
RUN_SETTINGS = dict(
    adam_beta1=('ADAM_BETA1', float, 0.9),
    adam_beta2=('ADAM_BETA2', float, 0.999),
    adam_eps=('ADAM_EPS', float, 1e-8),
    albedo_interp_type=('ALBEDO_INTERP_TYPE', str, 'trilinear'),
    albedo_weight_decay=('ALBEDO_WEIGHT_DECAY', float, 0.0),
    background_brightness=('BACKGROUND_BRIGHTNESS', float, 1.0),
    batch_size=('BATCH_SIZE', int, 10240),
    beta_eps=('BETA_EPS', float, 1e-3),
    beta_ray_batch_size=('BETA_RAY_BATCH_SIZE', int, 256),
    density_weight_decay=('DENSITY_WEIGHT_DECAY', float, 1.9375e-4),
    init_sigma=('INIT_SIGMA', float, 0.1),
    init_sigma_lr=('INIT_SIGMA_LR', float, 30.0),
    initial_albedo=('INITIAL_ALBEDO', float, 0.5),
    initial_shading=('INITIAL_SHADING', float, 1.0),
    interp_type=('INTERP_TYPE', str, 'trilinear'),
    liv_chroma_alpha=('LIV_CHROMA_ALPHA', float, 15.0),
    liv_lambda_chroma=('PRIOR_CHROMA', float, 0.5),
    liv_lambda_reflectance=('PRIOR_REFLECTANCE_SMOOTH', float, 0.15),
    liv_lambda_shading=('PRIOR_SHADING_SMOOTH', float, 0.05),
    liv_prior_denom_eps=('LIV_PRIOR_DENOM_EPS', float, 1e-8),
    liv_reflectance_eps=('LIV_REFLECTANCE_EPS', float, 1e-3),
    liv_reflectance_p=('LIV_REFLECTANCE_P', float, 0.8),
    liv_voxel_sample_fraction=('LIV_VOXEL_SAMPLE_FRACTION', float, 0.01),
    lr_density_delay_mult=('LR_DENSITY_DELAY_MULT', float, 1e-2),
    lr_density_final=('LR_DENSITY_FINAL', float, 5e-2),
    max_grid_elements=('MAX_GRID_ELEMENTS', int, 44_000_000),
    n_train=(None, int, None),
    near_clip=(None, float, 0.0),
    observed_chroma_batch_size=('OBSERVED_CHROMA_BATCH_SIZE', int, 262144),
    observed_chroma_min_sample_weight=('OBSERVED_CHROMA_MIN_SAMPLE_WEIGHT', float, 1e-4),
    observed_intensity_reliability_strength=('OBSERVED_INTENSITY_RELIABILITY_STRENGTH', float, 0.8),
    observed_q_scale_sigma_thresh=('OBSERVED_Q_SCALE_SIGMA_THRESH', float, 0.1),
    observed_valid_basis_mass_min=('OBSERVED_VALID_BASIS_MASS_MIN', float, 0.5),
    perm=(None, bool, False),
    region_interp_type=('REGION_INTERP_TYPE', str, 'nearest'),
    residual_weight_decay=('RESIDUAL_WEIGHT_DECAY', float, 0.0),
    rgb_color_space=(None, str, 'srgb'),
    scale=('SCALE', float, 1.0),
    scene_scale=(None, float, None),
    seed=('SEED', int, 20261013),
    sh_dim=(None, int, 9),
    shading_weight_decay=('SHADING_WEIGHT_DECAY', float, 0.0),
    sigma_thresh=('SIGMA_THRESH', float, 1e-8),
    step_size=('STEP_SIZE', float, 0.5),
    stop_thresh=('STOP_THRESH', float, 1e-7),
    surface_q_min=('SURFACE_Q_MIN', float, 1e-2),
    surface_q_scale_eps=('SURFACE_Q_SCALE_EPS', float, 1e-8),
    surface_sigma_thresh=('SURFACE_SIGMA_THRESH', float, 0.1),
    w_beta=('OPACITY_BETA', float, 1e-3),
    w_mse=('W_MSE', float, 1.0),
    w_sparsity=('DENSITY_SPARSITY', float, 0.01),
    w_sparsity_late=('DENSITY_SPARSITY_LATE', float, 0.001),
    weight_decay=('WEIGHT_DECAY', float, 1.9375e-4),
    weight_thresh=(None, float, 5e-4),
    white_bkgd=('WHITE_BKGD', lambda v: v == '1', True),
)


def training_args(cfg):
    """The settings of a training run (RUN_SETTINGS) from its configuration."""
    from types import SimpleNamespace

    return SimpleNamespace(
        **{
            name: kind(cfg[key]) if key and key in cfg else default
            for name, (key, kind, default) in RUN_SETTINGS.items()
        }
    )


# --- training schedule ---

# Own captures: the training length of the dataset of their scene type, scaled with the number of training images
# against the reference (NeRF-Synthetic: 100 views; LLFF: median 32 views), at least 1x and at most CAPTURE_MAX_SCALE x.
CAPTURE_REFERENCE_VIEWS = dict(object=100, forward=32)
CAPTURE_MAX_SCALE = 3


def capture_scale(cfg, views):
    """Training-length factor of an own capture with `views` training images."""
    return min(CAPTURE_MAX_SCALE, max(1.0, views / CAPTURE_REFERENCE_VIEWS[cfg['SCENE_TYPE']]))


def step_budget(cfg, epoch, scale=1.0):
    """Stage lengths from the stage starts of the configuration (START_256, START_512, START_FIT, START_ALIGN,
    START_RESIDUAL, TOTAL_STEPS; resolution 128 starts at step 0), multiplied by `scale` (own captures, capture_scale)
    and rounded to 500 steps. Writes the exact epoch fractions read by Schedule (EPOCHS_<phase>, FIT_START_FRACTION,
    CACHE_EPOCHS, ALIGN_EPOCHS) and RESIDUAL_STEPS."""

    starts = [0] + [int(cfg[k]) for k in STAGE_KEYS]
    if scale != 1.0:
        starts = [500 * round(s * scale / 500) for s in starts]
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError(f'{STAGE_KEYS}: the stage starts must increase ({starts})')
    s128, s256, prefix, fit, align, residual = (b - a for a, b in zip(starts, starts[1:]))
    s512 = prefix + fit
    epoch = int(epoch)
    cache = round(int(cfg['CACHE_STEPS']) * scale)
    cfg.update(
        EPOCHS_128=str(Fraction(s128, epoch)),
        EPOCHS_256=str(Fraction(s256, epoch)),
        EPOCHS_512=str(Fraction(s512, epoch)),
        FIT_START_FRACTION=str(Fraction(prefix, s512)),
        CACHE_EPOCHS=str(Fraction(cache, epoch)),
        ALIGN_EPOCHS=str(Fraction(align, epoch)),
        RESIDUAL_STEPS=str(residual),
        LENGTH_SCALE=str(scale),
    )
    return cfg


@dataclass(frozen=True)
class DecompositionLearningRates:
    density: float
    field: float
    albedo: float
    shading: float
    residual: float


def apply_decomposition_learning_rates(
    optimizer,
    learning_rates: DecompositionLearningRates,
) -> None:
    for group in optimizer.param_groups:
        name = group["name"]
        if "density" in name:
            group["lr"] = learning_rates.density
        elif "residual" in name:
            group["lr"] = learning_rates.residual
        elif "shading" in name:
            group["lr"] = learning_rates.shading
        elif "albedo" in name:
            group["lr"] = learning_rates.albedo
        else:
            group["lr"] = learning_rates.field


def apply_density_weight_decay(optimizer, density_weight_decay: float) -> None:
    for group in optimizer.param_groups:
        if group["name"] == "density_data":
            group["weight_decay"] = float(density_weight_decay)


def shape3(resolution):
    """Cubic phase resolution r -> [r, r, r]; anisotropic (x, y, z) -> [x, y, z]."""
    return list(resolution) if isinstance(resolution, (tuple, list)) else [int(resolution)] * 3


def rounded(value):
    value = Fraction(value)
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


class Schedule:
    def __init__(self, cfg, steps_per_epoch):
        self.cfg_residual_final = float(cfg.get('RESIDUAL_L2', 0.1))
        self.cfg_residual_initial = float(cfg.get('RESIDUAL_L2_START', self.cfg_residual_final))
        self.epoch = int(steps_per_epoch)
        # Phases keep their labels 128/256/512 (EPOCHS_<label>, LR clocks); GRID_RESOLUTIONS gives the actual voxel
        # resolution of each phase.
        grid = tuple(int(v) for v in str(cfg.get('GRID_RESOLUTIONS', '128,256,512')).split(','))
        self.grid = dict(zip((128, 256, 512), grid))
        # Forward-facing scenes: optional anisotropic shapes 'x,y,z;x,y,z;x,y,z' replace the cubic phases (labels unchanged).
        shapes = str(cfg.get('GRID_SHAPES', '')).strip()
        if shapes:
            shape = [tuple(int(v) for v in s.split(',')) for s in shapes.split(';')]
            self.grid = dict(zip((128, 256, 512), shape))
        self.initial = self.grid[128]
        self.field_initial = float(cfg.get('LR_FIELD_INITIAL', 1e-2))
        self.field_final = float(cfg.get('LR_FIELD_FINAL', 1e-3))
        self.budgets = {r: Fraction(cfg[f'EPOCHS_{r}']) for r in (128, 256, 512)}
        self.length = {r: rounded(v * self.epoch) for r, v in self.budgets.items()}
        self.phases = (128, 256, 512)
        self.resolutions = [self.grid[r] for r in self.phases]
        self.begin = {}
        cursor = 0
        for r in self.phases:
            self.begin[r] = cursor
            cursor += self.length[r]
        self.end = cursor
        self.start256 = self.begin[256]
        self.start512 = self.begin[512]
        self.distortion_initial = float(cfg.get('DISTORTION_WEIGHT', 0.0))
        self.transitions = [self.begin[r] for r in self.phases[1:]]
        # Positions are fractions of their own resolution phase, never global steps.
        self.first = self.start512 + rounded(self.length[512] * Fraction(cfg['FIT_START_FRACTION']))
        # the fit stops the local priors and starts the RGB-only fit (R Adam restart) at the configured fit start
        self.clock_first, self.clock_fit = self.first, self.end - self.first
        self.fit = self.end - self.first
        self.clusters = tuple(
            self.first + rounded(self.fit * Fraction(x)) for x in cfg['CLUSTER_FIT_FRACTIONS'].split(',')
        )
        self.beta = self.start256 + rounded(self.length[256] * Fraction(cfg['BETA_256_FRACTION']))
        self.cache = rounded(Fraction(cfg['CACHE_EPOCHS']) * self.epoch)
        # Observed-colour cache rebuilds: at step 0, after every upsampling, before the labels, and inside each
        # prefix stage (128, 256, 512 up to the fit start) n = ceil(L / cache) - 1 more at equal spacing (L = stage
        # length): no interval exceeds `cache` steps and no rebuild falls just before a stage start. None in the fit
        # (it reads no cache) or the residual stage.
        points = []
        for start, stop in zip([self.begin[r] for r in self.phases], [self.begin[256], self.begin[512], self.first]):
            count = -(-(stop - start) // self.cache) - 1 if stop > start else 0
            points += [start + rounded(Fraction((stop - start) * k, count + 1)) for k in range(1, count + 1)]
        self.cache_points = tuple(points)
        self.density_decay = Fraction(cfg['LR_DENSITY_DECAY_EPOCHS']) * self.epoch
        self.density_delay = Fraction(cfg['LR_DENSITY_DELAY_EPOCHS']) * self.epoch
        self.field_end = Fraction(cfg['PREFIX_FIELD_END_EPOCHS']) * self.epoch
        reference_epochs = {128: Fraction(8), 256: Fraction(10), 512: Fraction(28756, 1563)}
        self.clock_origin = {128: 0, 256: 8 * self.epoch, 512: 18 * self.epoch}
        self.clock_scale = {r: float(reference_epochs[r] * self.epoch / self.length[r]) for r in self.phases}

    def phase(self, step):
        return 512 if step >= self.start512 else 256 if step >= self.start256 else 128

    def resolution(self, step):
        return self.grid[self.phase(step)]

    def reference_step(self, step):
        # Preserve LR at matching resolution-phase fractions.
        r = self.phase(step)
        if r != 512:
            return self.clock_origin[r] + self.clock_scale[r] * (step - self.begin[r])
        if step < self.clock_first:
            return 18 * self.epoch + 10 * self.epoch * (step - self.start512) / (self.clock_first - self.start512)
        # Fit: the LR clock resumes at 30 reference epochs and advances 10000/1563 epochs over the fit.
        return 30 * self.epoch + (10000 / 1563) * self.epoch * (step - self.clock_first) / self.clock_fit

    def density_lr(self, step, initial=30.0, final=0.05, delay_mult=0.01):
        x = self.reference_step(step)
        delay = (
            delay_mult + (1 - delay_mult) * math.sin(0.5 * math.pi * min(max(x / float(self.density_delay), 0), 1))
            if self.density_delay
            else 1.0
        )
        t = min(max(x / float(self.density_decay), 0), 1)
        return delay * math.exp(math.log(initial) * (1 - t) + math.log(final) * t)

    def field_lr(self, step):
        if self.phase(step) != 128:
            return self.field_final
        t = min(max(self.reference_step(step) / float(self.field_end), 0), 1)
        return math.exp(math.log(self.field_initial) * (1 - t) + math.log(self.field_final) * t)

    def residual_l2_weight(self, step):
        final = float(self.cfg_residual_final)
        t = min(max((step - self.start512) / max(1, self.clock_first - 1 - self.start512), 0.0), 1.0)
        return final + (self.cfg_residual_initial - final) * (1.0 - t)

    def distortion_weight(self, step):
        """Constant distortion weight in the prefix and fit."""
        return 0.0 if step >= self.end else self.distortion_initial

    def record(self):
        return dict(
            distortion=dict(weight=self.distortion_initial, rays_per_step=1024),
            steps_per_epoch=self.epoch,
            epochs={str(k): str(v) for k, v in self.budgets.items()},
            initial_resolution=self.initial,
            resolution_starts=self.begin,
            grid_resolutions=self.grid,
            field_lr=dict(initial=self.field_initial, final=self.field_final),
            upsample_steps=self.transitions,
            first_cluster=self.first,
            lr_clock_first=self.clock_first,
            cluster_steps=self.clusters,
            end=self.end,
            beta_start=self.beta,
            density_wd_release=self.beta,
            sparsity_release=self.start256,
            density_optimizer_start=self.start256,
            cache_steps=self.cache,
            cache_points=list(self.cache_points),
            rounding='nearest integer, ties up',
            lr_clock='prefix and fit LR curves of the reference schedule',
        )


# --- run record and training log ---


def json_value(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def compact(result):
    """The summary 'metrics' of the training record: training time, memory peaks, model size and label counts (the
    test scores are in the 'protocol' section)."""
    metrics = {}
    for field in ('prefix_training_seconds', 'post_prefix_training_seconds'):  # the two training segments
        if field in result:
            metrics[field] = result[field]
    metrics.update(
        training_seconds=result.get('training_seconds'),
        total_pipeline_seconds=result.get('total_pipeline_seconds'),
        compile_load_seconds=result.get('compilation', {}).get('seconds'),
    )
    for field in (
        'training_peak_gpu_allocated_bytes',
        'peak_gpu_allocated_bytes',
        'peak_gpu_reserved_bytes',
        'peak_cpu_rss_bytes',
    ):
        value = result.get(field)
        metrics[field.removesuffix('_bytes') + '_gib'] = value / 2**30 if value is not None else None
    for field in ('voxels', 'parameters'):
        metrics[field] = result.get('model', {}).get(field)
    for field in ('materials', 'regions'):
        metrics[field] = result.get('labels', {}).get(field)
    return {key: round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def document(result):
    return dict(
        metrics=compact(result),
        status=result['status'],
        dataset=result['dataset'],
        seed=result['seed'],
        details={k: v for k, v in result.items() if k not in ('status', 'dataset', 'seed')},
    )


def read(path):
    record = json.loads(Path(path).read_text())
    return dict(record['details'], status=record['status'], dataset=record['dataset'], seed=record['seed'])


def write(run, result):
    """The training sections of <run>/metrics.json (document(result)); its other sections are kept (update_record)."""
    update_record(run, **json.loads(json.dumps(document(result), default=json_value, allow_nan=False)))


def duration(seconds):
    seconds = int(max(seconds, 0))
    return f'{seconds // 3600}h{seconds // 60 % 60:02d}m' if seconds >= 3600 else f'{seconds // 60}m{seconds % 60:02d}s'


class Progress:
    """Training progress over every step of a run (prefix, fit, alignment, residual stage): a tqdm bar on a terminal,
    otherwise (log files) one line every 1000 steps; both with the elapsed and the estimated remaining time."""

    def __init__(self):
        self.bar = self.console = None
        self.total = self.done = 0
        self.stage_steps = {}
        self.stage, self.info = '', {}

    def begin(self, total, initial=0, console=None, stage_steps=None):
        self.total, self.done, self.initial = int(total), int(initial), int(initial)
        self.started = self.last_line = self.stage_started = time.perf_counter()
        self.previous = None
        self.stage_steps = dict(stage_steps or {})
        console = console or _RUN.get('console')
        self.console = console
        if console is not None and console.isatty():
            from tqdm import tqdm

            self.bar = tqdm(
                total=self.total,
                initial=self.done,
                file=console,
                dynamic_ncols=True,
                disable=False,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}',
            )

    def update(self, stage=None, n=1):
        if not self.total:
            return
        self.done += n
        if stage is not None and stage != self.stage:
            self.stage = stage
            if self.bar is not None:
                self.bar.set_description(stage, refresh=False)
            if _RUN:
                self.stage_change(stage)
        if self.bar is not None:
            self.bar.update(n)

    def stage_change(self, stage):
        """Summary of the finished stage (time, training PSNR) and the start of the next one."""
        now = time.perf_counter()
        if self.previous is not None:
            number, name, _ = STAGES.get(self.previous, (0, self.previous, ''))
            psnr = self.info.get('psnr')
            emit(
                f'[{number}/{len(STAGES)}] {name} done in {duration(now - self.stage_started)}'
                + (f', train PSNR {psnr}' if psnr else '')
            )
            for key in STAGE_VALUES.get(self.previous, ()):
                self.info.pop(key, None)
        number, name, text = STAGES.get(stage, (0, stage, ''))
        steps = self.stage_steps.get(stage, '?')
        emit(f'[{number}/{len(STAGES)}] {name} from step {self.done - 1}: {text.format(steps=steps)}')
        self.previous, self.stage_started = stage, now

    def due(self, seconds=30.0):
        """A progress line is due (at most one per `seconds`, and at the end)."""
        now = time.perf_counter()
        if now - self.last_line >= seconds or self.done >= self.total:
            self.last_line = now
            return True
        return False

    def note(self, **info):
        """Values shown next to the bar (PSNR, resolution)."""
        self.info.update(info)
        if self.bar is not None:
            self.bar.set_postfix_str(' '.join(f'{k} {v}' for k, v in self.info.items()), refresh=False)

    def line(self):
        """step done/total (pct) stage k/6 name | values | elapsed, remaining."""
        elapsed = time.perf_counter() - self.started
        rate = (self.done - self.initial) / elapsed if elapsed > 0 else 0.0
        left = (self.total - self.done) / rate if rate > 0 else 0.0
        values = ' '.join(f'{k} {v}' for k, v in self.info.items())
        width = len(str(self.total))
        number, name, _ = STAGES.get(self.stage, (0, self.stage, ''))
        return (
            f'step {self.done:>{width}}/{self.total} ({100 * self.done / max(self.total, 1):3.0f}%) '
            f'stage {number}/{len(STAGES)} {name} | {values} | {duration(elapsed)} elapsed, ~{duration(left)} left'
        )

    def end(self):
        if self.bar is not None:
            self.bar.close()
        self.bar, self.total = None, 0


PROGRESS = Progress()
_RUN = {}  # open run log: events (events.jsonl), text (train.log), console


def resolution_text(value):
    if isinstance(value, (list, tuple)):
        return 'x'.join(str(v) for v in value)
    return f'{value}^3'


# Training stages of a run: progress name -> (number, name, description at its start).
STAGES = dict(
    res128=(1, 'resolution 128', 'density, log R, log S and the residual with the local priors'),
    res256=(2, 'resolution 256', 'upsampled grid, same losses'),
    res512=(3, 'resolution 512', 'last resolution, prefix with the local priors'),
    fit=(4, 'fit', 'RGB loss only, materials (KDE labels) at its events'),
    align=(5, 'alignment', 'R towards the material colours ({steps} steps)'),
    residual=(6, 'residual stage', 'R, S and density frozen, residual DC term added'),
)
STAGE_VALUES = dict(align=('teacher_coverage',))  # progress values shown only in their stage


def summary(event, detail):
    """One readable line for an event (None: the event is kept in events.jsonl only)."""
    d = detail if isinstance(detail, dict) else {}
    if event == 'configuration':
        return f"{d.get('dataset')} seed {d.get('seed')}: {PROGRESS.total} training steps"
    if event == 'training':
        info = dict(resolution=resolution_text(d.get('resolution')), psnr=f"{d.get('psnr', 0):.2f}")
        if 'residual_ray_rms' in d:
            info['residual_rms'] = f"{d['residual_ray_rms']:.4f}"
        if 'voxels' in d:
            info['voxels'] = f"{d['voxels'] / 1e6:.2f}M"
        PROGRESS.note(**info)
        return PROGRESS.line() if PROGRESS.due() else None
    if event == 'alignment':
        PROGRESS.note(psnr=f"{d.get('psnr', 0):.2f}", teacher_coverage=f"{d.get('coverage', 0):.2f}")
        return PROGRESS.line() if PROGRESS.due() else None
    if event == 'upsample':
        return (
            f"upsample to {resolution_text(d.get('target'))} at step {d.get('step')}: "
            f"{d.get('voxels', 0):,} voxels ({d.get('seconds', 0):.1f} s)"
        )
    if event == 'alignment_done':
        return f"alignment done: {d.get('materials')} materials, {d.get('regions')} regions"
    if event == 'material_gauge':
        return f"material brightness calibration: {d.get('materials')} materials, {d.get('pairs_used')} boundary pairs"
    if event == 'pipeline_finished':
        return f"finished: {d.get('status')}"
    if event in ('error', 'alpha_mask'):
        items = [f'{k}={v}' for k, v in d.items() if isinstance(v, (int, float, str, bool)) and len(str(v)) < 60]
        return f"{event}: {' '.join(items)}"[:200]
    return None


def emit(text):
    """A readable line in train.log and on the console (above the progress bar)."""
    line = f"{time.strftime('%H:%M:%S')} {text}"
    _RUN['text'].write(line + '\n')
    _RUN['text'].flush()
    if PROGRESS.bar is not None:
        PROGRESS.bar.write(line, file=_RUN['console'])
    else:
        print(line, file=_RUN['console'], flush=True)


def log(event, detail):
    """Record one event: the full record in events.jsonl, a readable line in train.log and on the console."""
    record = json.dumps(
        dict(event=event, detail=detail, time=round(time.time(), 3)), default=json_value, allow_nan=False
    )
    if not _RUN:  # outside a run (tools, tests): the record itself
        print('TRAIN ' + record, flush=True)
        return
    if _RUN['events'] is not None:
        _RUN['events'].write(record + '\n')
        _RUN['events'].flush()
    text = summary(event, detail)
    if text is not None:
        emit(text)


def note(out, text):
    """A timestamped line in out/train.log and on the console, inside or after the run log (e.g. the protocol-v2
    evaluation that follows the training)."""
    if _RUN:
        emit(text)
        return
    line = f"{time.strftime('%H:%M:%S')} {text}"
    print(line, flush=True)
    with (Path(out) / 'train.log').open('a') as stream:
        stream.write(line + '\n')


# Images of a training run (RGB | GT | R | S | residual | opacity panels): overview.png of the final model; with
# --diagnose also the prefix model, the fit end, the aligned model and the material labels per level.
RUN_IMAGES = dict(
    precluster='1_prefix_overview.png',
    fit='2_fit_overview.png',
    aligned='3_aligned_overview.png',
    labels='4_labels.png',
    final='overview.png',
)


def update_record(run, **sections):
    """Set top-level sections of <run>/metrics.json, the one record of a run, keeping the others (written atomically).
    The record holds: metrics and details (the training run), prefix_stage (the prefix model at the fit start),
    calibration, protocol (test scores: final and prefix, each {'metrics', 'details'}; merged per model)."""
    path = Path(run) / 'metrics.json'
    record = json.loads(path.read_text()) if path.is_file() else {}
    for key, value in sections.items():
        if key == 'protocol':
            record.setdefault('protocol', {}).update(value)
        else:
            record[key] = value
    temporary = path.with_name('metrics.json.tmp')
    temporary.write_text(
        json.dumps(record, indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)) + '\n'
    )
    temporary.replace(path)


@contextlib.contextmanager
def run_log(out, mode='x', events=False):
    """Logging of one training run into out/: train.log (readable lines plus the output of the libraries, warnings and
    tracebacks) and, with events, events.jsonl (every event as JSON); readable lines and the progress also go to the
    console."""
    console = sys.stdout
    with contextlib.ExitStack() as stack:
        text = stack.enter_context((Path(out) / 'train.log').open(mode))
        stream = stack.enter_context((Path(out) / 'events.jsonl').open(mode)) if events else None
        stack.enter_context(contextlib.redirect_stdout(text))
        stack.enter_context(contextlib.redirect_stderr(text))
        _RUN.update(text=text, events=stream, console=console)
        try:
            yield
        finally:
            PROGRESS.end()
            _RUN.clear()


WEIGHTS = ('final.npz', 'labels.npz', 'prefix.npz')


def check_output(folder):
    if folder.exists():
        existing = [p.name for p in folder.iterdir()]
        if existing and failed_run(folder):
            # the leftovers of a failed run (no weights) are kept aside, not deleted, and the run proceeds
            aside = folder.with_name(f'{folder.name}.failed-{time.strftime("%Y%m%d-%H%M%S")}')
            folder.rename(aside)
            print(f'previous run in {folder} had failed; its files were moved to {aside}', flush=True)
            return
        if existing:
            raise FileExistsError(
                f'Refusing to overwrite {folder}: {existing[:5]} (a run already wrote there; choose '
                'another output with --out, or delete that folder to rerun)'
            )


def failed_run(folder):
    """metrics.json of a run that failed (status failed) and left no weights."""
    try:
        record = json.loads((folder / 'metrics.json').read_text())
    except (OSError, ValueError):
        return False
    status = record.get('details', {}).get('status', record.get('status'))
    return status == 'failed' and not any((folder / name).exists() for name in WEIGHTS)


def compile_extensions(evaluation_only=False):
    """Load the CUDA extension (and initialise CUDA) before the run; returns the load times and the GPU record."""
    times = {}
    tick = time.perf_counter()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    times['torch_and_cuda_initialization'] = time.perf_counter() - tick
    tick = time.perf_counter()
    from igrid.model import cuda_ops  # noqa: F401  (loads, or builds, the CUDA extension)

    times['renderer'] = time.perf_counter() - tick
    from igrid.model.cuda_ops import configure

    return dict(
        parts=times,
        seconds=sum(times.values()),
        gpu=configure(),
        semantics='Combined initialization/build/load wall time; cached modules are loaded, not rebuilt',
    )
