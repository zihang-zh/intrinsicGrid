"""Repository and dataset locations. Each dataset root can be set with its own environment variable; otherwise it
lies under IGRID_DATASETS (default <repository>/data):
- IGRID_NERF_SYNTHETIC_ROOT <IGRID_DATASETS>/nerf_synthetic_city (<scene>_city folders)
- IGRID_S4R_ROOT <IGRID_DATASETS>/Synthetic4Relight
- IGRID_LLFF_ROOT <IGRID_DATASETS>/nerf_llff_data
- IGRID_REAL_ROOT <IGRID_DATASETS>/real (own captures)
--set DATA_ROOT=<folder> overrides the dataset root of one run. IGRID_COLMAP / IGRID_COLMAP_VOCAB_TREE /
IGRID_SAM2_PYTHON / IGRID_SAM2_CHECKPOINT / IGRID_SAM2_CONFIG select the capture tools; IGRID_DATA_CACHE overrides the
decoded-image cache (default <repository>/build/data_cache).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = Path(os.environ.get('IGRID_DATASETS') or ROOT / 'data')


def _dataset(variable, default):
    value = os.environ.get(variable)
    return Path(value) if value else DATASETS / default


NERF_SYNTHETIC_ROOT = _dataset('IGRID_NERF_SYNTHETIC_ROOT', 'nerf_synthetic_city')
S4R_ROOT = _dataset('IGRID_S4R_ROOT', 'Synthetic4Relight')
LLFF_ROOT = _dataset('IGRID_LLFF_ROOT', 'nerf_llff_data')
REAL_ROOT = _dataset('IGRID_REAL_ROOT', 'real')  # captures: <REAL_ROOT>/{object,llff}/<scene>
# capture tools (igrid/capture), each in its own conda environment named after the tool (docs/capture.md)


def _tool(name, program):
    """The program in the conda environment `name`, called directly: `conda run` from inside another activated
    environment can fail in that environment's deactivation scripts (e.g. compiler packages)."""
    conda = os.environ.get('CONDA_EXE')
    base = Path(conda).resolve().parents[1] if conda else Path.home() / 'miniconda3'
    path = base / 'envs' / name / 'bin' / program
    return str(path) if path.is_file() else f'conda run --no-capture-output -n {name} {program}'


COLMAP_COMMAND = os.environ.get('IGRID_COLMAP') or _tool('colmap', 'colmap')
# vocabulary tree of the sequential matcher's loop detection (COLMAP release file)
COLMAP_VOCAB_TREE = Path(
    os.environ.get('IGRID_COLMAP_VOCAB_TREE')
    or Path.home() / 'projects/colmap/vocab_tree_faiss_flickr100K_words256K.bin'
)
SAM2_PYTHON = os.environ.get('IGRID_SAM2_PYTHON') or _tool('sam2', 'python')
# SAM 2.1 Hiera Large
SAM2_CHECKPOINT = Path(
    os.environ.get('IGRID_SAM2_CHECKPOINT') or Path.home() / 'projects/sam2/checkpoints/sam2.1_hiera_large.pt'
)
SAM2_CONFIG = os.environ.get('IGRID_SAM2_CONFIG') or 'configs/sam2.1/sam2.1_hiera_l.yaml'
DATA_CACHE = Path(os.environ.get('IGRID_DATA_CACHE') or ROOT / 'build/data_cache')
