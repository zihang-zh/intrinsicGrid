"""Sources and compiler flags of the CUDA extension igrid._C, shared by setup.py and the JIT fallback."""

from pathlib import Path


VERSION = 8
CSRC = Path(__file__).resolve().parents[2] / 'csrc'
SOURCES = (
    'igrid_ops.cpp',
    'igrid_fwd.cu',
    'igrid_bwd.cu',
    'igrid_resample.cu',
    'igrid_loss.cu',
    'igrid_optimizer.cu',
    'chroma_buffer.cu',
    'sparse_tv.cu',
    'bindings.cpp',
)
INCLUDE = CSRC / 'include'
CXX_FLAGS = ['-O3']
NVCC_FLAGS = ['-O3']


def source_paths():
    return [str(CSRC / name) for name in SOURCES]
