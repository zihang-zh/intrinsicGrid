"""Install IntrinsicGrid and compile its CUDA extension igrid._C once: `pip install -e . --no-build-isolation`

The CUDA toolkit is taken from CUDA_HOME (the igrid conda environment provides nvcc). The kernels are built for the
GPU of this machine unless TORCH_CUDA_ARCH_LIST is set (e.g. "8.6;12.0").
"""

import runpy
from pathlib import Path

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

build = runpy.run_path(str(Path(__file__).resolve().parent / 'igrid/model/build.py'))

setup(
    name='igrid',
    version='1.0.0',
    description='IntrinsicGrid: fast material-aware 3D intrinsic decomposition and editing on sparse voxel grids',
    packages=find_packages(include=['igrid', 'igrid.*']),
    ext_modules=[
        CUDAExtension(
            name='igrid._C',
            sources=build['source_paths'](),
            include_dirs=[str(build['INCLUDE'])],
            extra_compile_args={'cxx': build['CXX_FLAGS'], 'nvcc': build['NVCC_FLAGS']},
        )
    ],
    cmdclass={'build_ext': BuildExtension},
)
