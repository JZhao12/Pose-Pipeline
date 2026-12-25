# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from setuptools import setup
import os, sys
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
from torch.utils.cpp_extension import load

code_dir = os.path.dirname(os.path.realpath(__file__))
torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), 'lib')


nvcc_flags = ['-Xcompiler', '-O3', '-std=c++17', '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__', '-U__CUDA_NO_HALF2_OPERATORS__']
c_flags = ['-O3', '-std=c++17']
link_flags = [f'-Wl,-rpath,{torch_lib_dir}']

conda_include = []
_env_prefix = os.environ.get('CONDA_PREFIX') or sys.prefix
if _env_prefix:
    _eigen_inc = os.path.join(_env_prefix, 'include', 'eigen3')
    if os.path.isdir(_eigen_inc):
        conda_include.append(_eigen_inc)

setup(
    name='common',
    ext_modules=[
        CUDAExtension('common', [
            'bindings.cpp',
            'common.cu',
        ], extra_compile_args={'cxx': c_flags, 'nvcc': nvcc_flags}, extra_link_args=link_flags),
        CUDAExtension('gridencoder', [
            f"{code_dir}/torch_ngp_grid_encoder/gridencoder.cu",
            f"{code_dir}/torch_ngp_grid_encoder/bindings.cpp",
        ], extra_compile_args={'cxx': c_flags, 'nvcc': nvcc_flags}, extra_link_args=link_flags),
    ],
    include_dirs=["/usr/local/include/eigen3", "/usr/include/eigen3"] + conda_include,
    cmdclass={
        'build_ext': BuildExtension
    })
