/*
 * Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * NVIDIA CORPORATION and its licensors retain all intellectual property
 * and proprietary rights in and to this software, related documentation
 * and any modifications thereto.  Any use, reproduction, disclosure or
 * distribution of this software and related documentation without an express
 * license agreement from NVIDIA CORPORATION is strictly prohibited.
 */



#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <bits/stdc++.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>
#include <stdint.h>
#include <cstdio>
#include <stdint.h>
#include <stdexcept>
#include <limits>
#include <set>
#include "common.h"
#include "Eigen/Dense"





/**
 * @brief
 *
 * @tparam scalar_t
 * @param z_sampled
 * @param z_in_out
 * @param z_vals
 * @return __global__
 */
template <typename scalar_t>
__global__ void sample_rays_uniform_occupied_voxels_kernel(const torch::PackedTensorAccessor32<scalar_t,2,torch::RestrictPtrTraits> z_sampled, const torch::PackedTensorAccessor32<scalar_t,3,torch::RestrictPtrTraits> z_in_out, torch::PackedTensorAccessor32<scalar_t,2,torch::RestrictPtrTraits> z_vals)
{
  const int i_ray = blockIdx.x * blockDim.x + threadIdx.x;
  const int i_sample = blockIdx.y * blockDim.y + threadIdx.y;
  if (i_ray>=z_sampled.size(0)) return;
  if (i_sample>=z_sampled.size(1)) return;

  int i_box = 0;
  float z_remain = z_sampled[i_ray][i_sample];
  auto z_in_out_cur_ray = z_in_out[i_ray];
  const float eps = 1e-4;
  const int max_n_box = z_in_out.size(1);

  if (max_n_box <= 0 || z_in_out_cur_ray[0][0]==0) return;

  while (1)
  {
    if (i_box>=max_n_box)
    {
      z_vals[i_ray][i_sample] = z_in_out_cur_ray[max_n_box-1][1];
      return;
    }

    if (z_in_out_cur_ray[i_box][0]==0)
    {
      if (i_box>=1)
      {
        z_vals[i_ray][i_sample] = z_in_out_cur_ray[i_box-1][1];
      }
      return;
    }

    float box_len = z_in_out_cur_ray[i_box][1]-z_in_out_cur_ray[i_box][0];
    if (z_remain<=box_len)
    {
      z_vals[i_ray][i_sample] = z_in_out_cur_ray[i_box][0] + z_remain;
      return;
    }
    z_remain -= box_len;
    i_box++;
  }
}

at::Tensor sampleRaysUniformOccupiedVoxels(const at::Tensor z_in_out,  const at::Tensor z_sampled, at::Tensor z_vals)
{
  CHECK_INPUT(z_in_out);
  CHECK_INPUT(z_sampled);
  CHECK_INPUT(z_vals);
  AT_ASSERTM(z_vals.sizes()==z_sampled.sizes(), "z_vals and z_sampled must have the same shape");

  const int N_rays = z_sampled.sizes()[0];
  const int N_samples = z_sampled.sizes()[1];
  if (N_rays == 0 || N_samples == 0 || z_in_out.sizes()[1] == 0) return z_vals;
  const int threadx = 16;
  const int thready = 16;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(z_in_out.scalar_type(), "sample_rays_uniform_occupied_voxels_kernel", ([&]
  {
    sample_rays_uniform_occupied_voxels_kernel<scalar_t><<<{static_cast<unsigned int>(divCeil(N_rays,threadx)),static_cast<unsigned int>(divCeil(N_samples,thready))}, {threadx,thready}, 0, stream>>>(z_sampled.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),z_in_out.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),z_vals.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>());
  }));

  return z_vals;
}

template<class scalar_t>
__global__ void postprocessOctreeRayTracingKernel(const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ray_index, const torch::PackedTensorAccessor32<scalar_t,2,torch::RestrictPtrTraits> depth_in_out, const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> unique_intersect_ray_ids, const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> start_poss, torch::PackedTensorAccessor32<scalar_t,3,torch::RestrictPtrTraits> depths_in_out_padded)
{
  const int unique_id_pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (unique_id_pos >= unique_intersect_ray_ids.size(0) || unique_id_pos >= start_poss.size(0)) return;
  const int i_ray = unique_intersect_ray_ids[unique_id_pos];
  if (i_ray < 0 || i_ray >= depths_in_out_padded.size(0)) return;

  int i_intersect = 0;
  const int max_intersections = depths_in_out_padded.size(1);
  auto cur_depths_in_out_padded = depths_in_out_padded[i_ray];
  const long start_i = start_poss[unique_id_pos] < 0 ? 0 : start_poss[unique_id_pos];
  const long max_i = ray_index.size(0) < depth_in_out.size(0) ? ray_index.size(0) : depth_in_out.size(0);
  for (long i = start_i; i < max_i; i++)
  {
    if (ray_index[i]!=i_ray) break;
    if (i_intersect>=max_intersections) break;
    if (depth_in_out[i][0]==0 || depth_in_out[i][1]==0) break;
    if (depth_in_out[i][0]>depth_in_out[i][1]) continue;
    if (abs(depth_in_out[i][1]-depth_in_out[i][0])<1e-4) continue;

    cur_depths_in_out_padded[i_intersect][0] = depth_in_out[i][0];
    cur_depths_in_out_padded[i_intersect][1] = depth_in_out[i][1];

    i_intersect++;

  }
}

at::Tensor postprocessOctreeRayTracing(const at::Tensor ray_index, const at::Tensor depth_in_out, const at::Tensor unique_intersect_ray_ids, const at::Tensor start_poss, const int max_intersections, const int N_rays)
{
  CHECK_INPUT(ray_index);
  CHECK_INPUT(depth_in_out);
  CHECK_INPUT(unique_intersect_ray_ids);
  CHECK_INPUT(start_poss);

  const int n_unique_ids = unique_intersect_ray_ids.sizes()[0];
  at::Tensor depths_in_out_padded = at::zeros({N_rays,max_intersections,2}, depth_in_out.options().requires_grad(false));
  if (n_unique_ids == 0 || N_rays == 0 || max_intersections == 0) return depths_in_out_padded;
  dim3 threads = {256};
  dim3 blocks = {static_cast<unsigned int>(divCeil(n_unique_ids,threads.x))};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(depth_in_out.scalar_type(), "postprocessOctreeRayTracingKernel", ([&]
  {
    postprocessOctreeRayTracingKernel<scalar_t><<<blocks,threads,0,stream>>>(ray_index.packed_accessor32<long,1,torch::RestrictPtrTraits>(), depth_in_out.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(), unique_intersect_ray_ids.packed_accessor32<long,1,torch::RestrictPtrTraits>(), start_poss.packed_accessor32<long,1,torch::RestrictPtrTraits>(), depths_in_out_padded.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>());
  }));

  return depths_in_out_padded;
}


at::Tensor calculateBarycentricCoordinate3D(const at::Tensor &triangle, const at::Tensor &p)
{
  auto vector_A = triangle[1]-triangle[2];
  auto vector_B = triangle[1]-triangle[0];
  auto normal = vector_A.cross(vector_B);
  at::Tensor ws = at::full({3}, 1.0f / 3.0f, triangle.options().dtype(torch::kFloat32));
  float norm_len = normal.norm().item<float>();
  if (!std::isfinite(norm_len) || norm_len < 1e-12f)
  {
    return ws;
  }
  auto unit_n = normal / norm_len;
  auto areaABC = (unit_n * at::cross(triangle[1]-triangle[0], triangle[2]-triangle[0])).sum();
  auto areaPBC = (unit_n * at::cross(triangle[1]-p, triangle[2]-p)).sum();
  auto areaPCA = (unit_n * at::cross(triangle[2]-p, triangle[0]-p)).sum();
  float denom = areaABC.item<float>();
  if (!std::isfinite(denom) || std::fabs(denom) < 1e-12f)
  {
    return ws;
  }
  ws[0] = areaPBC / areaABC;
  ws[1] = areaPCA / areaABC;
  ws[2] = 1-ws[0]-ws[1];
  return ws;
}


__device__ Eigen::Vector3f calculateBarycentricCoordinate3DKernel(const Eigen::Matrix<float,3,3> &triangle, const Eigen::Vector3f &p)
{
  Eigen::Vector3f vector_A = triangle.row(1)-triangle.row(2);
  Eigen::Vector3f vector_B = triangle.row(1)-triangle.row(0);
  Eigen::Vector3f normal = vector_A.cross(vector_B);
  float norm_sq = normal.squaredNorm();
  float norm_len = sqrtf(norm_sq);
  if (!isfinite(norm_len) || norm_len < 1e-12f)
  {
    return Eigen::Vector3f(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
  }
  Eigen::Vector3f unit_n = normal / norm_len;
  float areaABC = (unit_n.array() * (triangle.row(1)-triangle.row(0)).cross(triangle.row(2)-triangle.row(0)).transpose().array()).sum();
  if (!isfinite(areaABC) || fabsf(areaABC) < 1e-12f)
  {
    return Eigen::Vector3f(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
  }
  float areaPBC = (unit_n.array() * (triangle.row(1).transpose()-p).cross(triangle.row(2).transpose()-p).array()).sum();
  float areaPCA = (unit_n.array() * (triangle.row(2).transpose()-p).cross(triangle.row(0).transpose()-p).array()).sum();
  Eigen::Vector3f w;
  w[0] = areaPBC / areaABC;
  w[1] = areaPCA / areaABC;
  w[2] = 1.0f - w[0] - w[1];
  if (!isfinite(w[0]) || !isfinite(w[1]) || !isfinite(w[2]))
  {
    return Eigen::Vector3f(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
  }
  return w;

}


__device__ void calculateBarycentricCoordinate2DKernel(const Eigen::Matrix<float,3,2> &triangle, const Eigen::Vector2f &p, Eigen::Vector3f &w)
{
  Eigen::Vector2f CA = triangle.row(0)-triangle.row(2);
  Eigen::Vector2f AC = -CA;
  Eigen::Vector2f CP = p-triangle.row(2).transpose();
  Eigen::Vector2f AB = triangle.row(1)-triangle.row(0);
  Eigen::Vector2f AP = p-triangle.row(0).transpose();
  Eigen::Matrix2f numerator, denominator;
  denominator << AB, AC;
  float det = denominator.determinant();
  if (!isfinite(det) || fabsf(det) < 1e-12f)
  {
    w = Eigen::Vector3f(-1.0f, -1.0f, -1.0f);
    return;
  }
  numerator << CA, CP;
  w(1) = numerator.determinant() / det;
  numerator << AB, AP;
  w(2) = numerator.determinant() / det;
  w(0) = 1.0f - w(1) - w(2);
}



template<class scalar_t>
__global__ void rayColorToTextureImageKernel(const torch::PackedTensorAccessor32<long,2,torch::RestrictPtrTraits> F, const torch::PackedTensorAccessor32<scalar_t,2,torch::RestrictPtrTraits> V, const torch::PackedTensorAccessor32<scalar_t,2,torch::RestrictPtrTraits> hit_locations, const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> hit_face_ids, const torch::PackedTensorAccessor32<scalar_t,2,torch::RestrictPtrTraits> uvs_tex, torch::PackedTensorAccessor32<scalar_t,2,torch::RestrictPtrTraits> uvs)
{
  const int i_hit = blockIdx.x*blockDim.x + threadIdx.x;
  if (i_hit >= hit_locations.size(0) || i_hit >= hit_face_ids.size(0) || i_hit >= uvs.size(0)) return;

  const long fid = hit_face_ids[i_hit];
  if (fid < 0 || fid >= F.size(0)) return;

  auto face = F[fid];
  Eigen::Matrix3f tri_v = Eigen::Matrix3f::Zero();
  for (int r=0;r<3;r++)
  {
    const long vid = face[r];
    if (vid < 0 || vid >= V.size(0) || vid >= uvs_tex.size(0)) return;
    for (int c=0;c<3;c++)
    {
      tri_v(r,c) = V[vid][c];
    }
  }
  auto location = hit_locations[i_hit];
  Eigen::Vector3f p(location[0], location[1], location[2]);
  auto w = calculateBarycentricCoordinate3DKernel(tri_v, p);

  Eigen::Matrix<float,3,2> tri_uvs;
  for (int i=0;i<3;i++)
  {
    const long vid = face[i];
    for (int j=0;j<2;j++)
    {
      tri_uvs(i,j) = uvs_tex[vid][j];
    }
  }

  Eigen::Vector2f cur_uv = tri_uvs.transpose() * w;
  uvs[i_hit][0] = cur_uv(0);
  uvs[i_hit][1] = cur_uv(1);
}



void rayColorToTextureImageCUDA(const at::Tensor &F, const at::Tensor &V, const at::Tensor &hit_locations, const at::Tensor &hit_face_ids, const at::Tensor &uvs_tex, at::Tensor &uvs)
{
  CHECK_INPUT(F);
  CHECK_INPUT(V);
  CHECK_INPUT(hit_locations);
  CHECK_INPUT(hit_face_ids);
  CHECK_INPUT(uvs_tex);
  CHECK_INPUT(uvs);

  const int n_hits = static_cast<int>(hit_locations.sizes()[0]);
  if (n_hits == 0) return;

  dim3 threads = {256};
  dim3 blocks = {static_cast<unsigned int>(divCeil(n_hits, threads.x))};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(V.scalar_type(), "rayColorToTextureImageKernel", ([&]
  {
    rayColorToTextureImageKernel<scalar_t><<<blocks,threads,0,stream>>>(F.packed_accessor32<long,2,torch::RestrictPtrTraits>(), V.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(), hit_locations.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(), hit_face_ids.packed_accessor32<long,1,torch::RestrictPtrTraits>(), uvs_tex.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(), uvs.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>());
  }));
}



__device__ bool isLineIntersectLine(Eigen::Vector2f l1p1, Eigen::Vector2f l1p2, Eigen::Vector2f l2p1, Eigen::Vector2f l2p2)
{
  float q = (l1p1(1) - l2p1(1)) * (l2p2(0) - l2p1(0)) - (l1p1(0) - l2p1(0)) * (l2p2(1) - l2p1(1));
  float d = (l1p2(0) - l1p1(0)) * (l2p2(1) - l2p1(1)) - (l1p2(1) - l1p1(1)) * (l2p2(0) - l2p1(0));

  if ( d == 0 )
  {
    return false;
  }

  float r = q / d;

  q = (l1p1(1) - l2p1(1)) * (l1p2(0) - l1p1(0)) - (l1p1(0) - l2p1(0)) * (l1p2(1) - l1p1(1));
  float s = q / d;

  if( r < 0 || r > 1 || s < 0 || s > 1 )
  {
    return false;
  }

  return true;
}

__device__ bool isLineIntersectSquare(const Eigen::Vector2f &la, const Eigen::Vector2f &lb, const Eigen::Vector2f &p0, const Eigen::Vector2f &p1, const Eigen::Vector2f &p2, const Eigen::Vector2f &p3)
{
  return isLineIntersectLine(la, lb, p0, p1) || isLineIntersectLine(la, lb, p1, p2) || isLineIntersectLine(la, lb, p2, p3) || isLineIntersectLine(la, lb, p3, p0);
}


__device__ bool isPixelInsideTriangle(const Eigen::Matrix<float,3,2> &triangle, Eigen::Vector2f p, Eigen::Vector3f &w)
{
  calculateBarycentricCoordinate2DKernel(triangle, p, w);
  for (int j=0;j<3;j++)
  {
    if (!isfinite(w(j)) || w(j) < 0.0f) return false;
  }
  return true;
}
