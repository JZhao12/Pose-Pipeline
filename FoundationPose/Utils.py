# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import os, sys, time,torch,pickle,trimesh,itertools,pdb,zipfile,datetime,imageio,gzip,logging,joblib,importlib,uuid,signal,multiprocessing,psutil,subprocess,tarfile,scipy,argparse
from pytorch3d.transforms import so3_log_map,so3_exp_map,se3_exp_map,se3_log_map,matrix_to_axis_angle,matrix_to_euler_angles,euler_angles_to_matrix, rotation_6d_to_matrix
from pytorch3d.renderer import FoVPerspectiveCameras, PerspectiveCameras, look_at_view_transform, look_at_rotation, RasterizationSettings, MeshRenderer, MeshRasterizer, BlendParams, SoftSilhouetteShader, HardPhongShader, PointLights, TexturesVertex
from pytorch3d.renderer.mesh.rasterize_meshes import barycentric_coordinates
from pytorch3d.renderer.mesh.shader import SoftDepthShader, HardFlatShader
from pytorch3d.renderer.mesh.textures import Textures
from pytorch3d.structures import Meshes
from scipy.interpolate import griddata
import nvdiffrast.torch as dr
import torch.nn.functional as F
import torchvision
import torch.nn as nn
from functools import partial
import pandas as pd
import open3d as o3d
from uuid import uuid4
import cv2
from PIL import Image
import numpy as np
from collections import defaultdict
import multiprocessing as mp
import matplotlib.pyplot as plt
import math,glob,re,copy
from transformations import *
from scipy.spatial import cKDTree
from collections import OrderedDict
import ruamel.yaml
yaml = ruamel.yaml.YAML()
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(code_dir)
# sys.path.append(f"{code_dir}/mycpp/build")
try:
  import kornia
except:
  kornia = None
try:
  import mycpp.build.mycpp as mycpp
except:
  mycpp = None
try:
  from bundlesdf.mycuda import common
except:
  common = None
try:
  import warp as wp
  wp.init()
except:
  wp = None
enable_timer = 0

def NestDict():
  return defaultdict(NestDict)

to8b = lambda x : (255*np.clip(x,0,1)).astype(np.uint8)

BAD_DEPTH = 99
BAD_COLOR = 0

glcam_in_cvcam = np.array([[1,0,0,0],
                          [0,-1,0,0],
                          [0,0,-1,0],
                          [0,0,0,1]]).astype(float)

COLOR_MAP=np.array([[0, 0, 0], #Ignore
                    [128,0,0], #Background
                    [0,128,0], #Wall
                    [128,128,0], #Floor
                    [0,0,128], #Ceiling
                    [128,0,128], #Table
                    [0,128,128], #Chair
                    [128,128,128], #Window
                    [64,0,0], #Door
                    [192,0,0], #Monitor
                    [64, 128, 0],     # 11th
                    [192, 0, 128],
                    [64, 128, 128],
                    [192, 128, 128],
                    [0, 64, 0],
                    [128, 64, 0],
                    [0, 192, 0],
                    [128, 192, 0],
                    ])


def set_logging_format(level=logging.INFO):
  FORMAT = '[%(funcName)s()] %(message)s'
  logging.basicConfig(level=level, format=FORMAT)




_GLCAM_IN_CVCAM_CACHE = {}
_LIGHT_DIR_CACHE = {}
_DEPTH2XYZ_GRID_CACHE = {}
_PROJ_MAT_CACHE = {}


def _get_glcam_in_cvcam_tensor(device):
  t = _GLCAM_IN_CVCAM_CACHE.get(device)
  if t is None:
    t = torch.tensor(glcam_in_cvcam, device=device, dtype=torch.float)
    _GLCAM_IN_CVCAM_CACHE[device] = t
  return t


def _get_projection_matrix_tensor(K, height, width, znear, zfar, device):
  if torch.is_tensor(K):
    k_np = K.detach().cpu().numpy().astype(np.float64, copy=False).reshape(3, 3)
  else:
    k_np = np.asarray(K, dtype=np.float64).reshape(3, 3)
  key = (k_np.tobytes(), int(height), int(width), float(znear), float(zfar), str(device))
  t = _PROJ_MAT_CACHE.get(key)
  if t is None:
    proj = projection_matrix_from_intrinsics(k_np, height=height, width=width, znear=znear, zfar=zfar)
    t = torch.as_tensor(proj.reshape(1, 4, 4), device=device, dtype=torch.float)
    if len(_PROJ_MAT_CACHE) > 64:
      _PROJ_MAT_CACHE.clear()
    _PROJ_MAT_CACHE[key] = t
  return t


def make_crop_grid_batch(tf_to_crops, src_hw, out_hw):
  '''Build exact kornia-equivalent F.grid_sample sampling grid for axis-aligned scale+translate crops.
  @tf_to_crops: (B, 3, 3) float tensor mapping src pixel -> dst crop pixel
  @src_hw: (H_src, W_src)
  @out_hw: (H_out, W_out)
  '''
  B = tf_to_crops.shape[0]
  H_s, W_s = int(src_hw[0]), int(src_hw[1])
  H_o, W_o = int(out_hw[0]), int(out_hw[1])
  sx = tf_to_crops[:, 0, 0]
  sy = tf_to_crops[:, 1, 1]
  tx = tf_to_crops[:, 0, 2]
  ty = tf_to_crops[:, 1, 2]
  denom_x = float(max(W_s - 1, 1)) * sx
  denom_y = float(max(H_s - 1, 1)) * sy
  theta = torch.zeros((B, 2, 3), device=tf_to_crops.device, dtype=tf_to_crops.dtype)
  theta[:, 0, 0] = float(W_o - 1) / denom_x
  theta[:, 1, 1] = float(H_o - 1) / denom_y
  theta[:, 0, 2] = (float(W_o - 1) - 2.0 * tx) / denom_x - 1.0
  theta[:, 1, 2] = (float(H_o - 1) - 2.0 * ty) / denom_y - 1.0
  return F.affine_grid(theta, (B, 1, H_o, W_o), align_corners=True)


def bbox2d_from_crop_tf(tf_to_crops, out_hw):
  '''Analytically invert axis-aligned tf_to_crops on corners (0,0)-(out_w-1, out_h-1) -> (B, 4) [umin,vmin,umax,vmax].'''
  sx = tf_to_crops[:, 0, 0]
  sy = tf_to_crops[:, 1, 1]
  tx = tf_to_crops[:, 0, 2]
  ty = tf_to_crops[:, 1, 2]
  out_h, out_w = float(out_hw[0] - 1), float(out_hw[1] - 1)
  umin = -tx / sx
  vmin = -ty / sy
  umax = (out_w - tx) / sx
  vmax = (out_h - ty) / sy
  return torch.stack([umin, vmin, umax, vmax], dim=-1)


def make_mesh_tensors(mesh, device='cuda', max_tex_size=None):
  mesh_tensors = {}
  if isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals):
    img = np.array(mesh.visual.material.image.convert('RGB'))
    img = img[...,:3]
    if max_tex_size is not None:
      max_size = max(img.shape[0], img.shape[1])
      if max_size>max_tex_size:
        scale = 1/max_size * max_tex_size
        img = cv2.resize(img, fx=scale, fy=scale, dsize=None)
    mesh_tensors['tex'] = torch.as_tensor(img, device=device, dtype=torch.float)[None]/255.0
    mesh_tensors['uv_idx']  = torch.as_tensor(mesh.faces, device=device, dtype=torch.int)
    uv = torch.as_tensor(mesh.visual.uv, device=device, dtype=torch.float).clone()
    uv[:,1] = 1 - uv[:,1]
    mesh_tensors['uv']  = uv
  else:
    if mesh.visual.vertex_colors is None:
      logging.info(f"WARN: mesh doesn't have vertex_colors, assigning a pure color")
      vertex_colors = np.tile(np.array([128,128,128]).reshape(1,3), (len(mesh.vertices), 1))
    else:
      vertex_colors = mesh.visual.vertex_colors
    mesh_tensors['vertex_color'] = torch.as_tensor(vertex_colors[...,:3], device=device, dtype=torch.float)/255.0

  pos = torch.tensor(mesh.vertices, device=device, dtype=torch.float)
  pos_homo = torch.cat([pos, torch.ones((pos.shape[0], 1), dtype=torch.float, device=device)], dim=-1)
  mesh_tensors.update({
    'pos': pos,
    'pos_homo': pos_homo,
    'faces': torch.tensor(mesh.faces, device=device, dtype=torch.int),
    'vnormals': torch.tensor(mesh.vertex_normals, device=device, dtype=torch.float),
  })
  return mesh_tensors


def nvdiffrast_render(K=None, H=None, W=None, ob_in_cams=None, glctx=None, context='cuda', get_normal=False, mesh_tensors=None, mesh=None, projection_mat=None, bbox2d=None, output_size=None, use_light=False, light_color=None, light_dir=np.array([0,0,1]), light_pos=np.array([0,0,0]), w_ambient=0.8, w_diffuse=0.5, extra=None, get_color=True):
  '''Just plain rendering, not support any gradient
  @K: (3,3) np array
  @ob_in_cams: (N,4,4) torch tensor, openCV camera
  @projection_mat: np array (4,4)
  @output_size: (height, width)
  @bbox2d: (N,4) (umin,vmin,umax,vmax) if only roi need to render.
  @light_dir: in cam space
  @light_pos: in cam space
  @get_color: if False, skip color/texture interpolation and lighting (return color=None).
  '''
  if extra is None:
    extra = {}
  if glctx is None:
    if context == 'gl':
      glctx = dr.RasterizeGLContext()
    elif context=='cuda':
      glctx = dr.RasterizeCudaContext()
    else:
      raise NotImplementedError
    logging.info("created context")

  device = ob_in_cams.device if torch.is_tensor(ob_in_cams) else torch.device('cuda')
  if mesh_tensors is None:
    mesh_tensors = make_mesh_tensors(mesh, device=device)
  pos = mesh_tensors['pos']
  vnormals = mesh_tensors['vnormals']
  pos_idx = mesh_tensors['faces']
  has_tex = 'tex' in mesh_tensors

  glcam_t = _get_glcam_in_cvcam_tensor(device)
  ob_in_glcams = glcam_t[None]@ob_in_cams
  if projection_mat is None:
    projection_mat = _get_projection_matrix_tensor(K, height=H, width=W, znear=0.001, zfar=100, device=device)
  else:
    projection_mat = torch.as_tensor(projection_mat.reshape(-1,4,4), device=device, dtype=torch.float)
  mtx = projection_mat@ob_in_glcams

  if output_size is None:
    out_res = [int(H), int(W)]
  else:
    out_res = [int(output_size[0]), int(output_size[1])]

  pts_cam = transform_pts(pos, ob_in_cams)
  pos_homo = mesh_tensors.get('pos_homo')
  if pos_homo is None or pos_homo.device != device:
    pos_homo = to_homo_torch(pos)
  # (B, 4, 4) x (N, 4)^T -> (B, N, 4) contiguous
  pos_clip = torch.matmul(pos_homo[None], mtx.transpose(-1, -2))
  if bbox2d is not None:
    l = bbox2d[:, 0:1]
    t = H - bbox2d[:, 1:2]
    r = bbox2d[:, 2:3]
    b = H - bbox2d[:, 3:4]
    inv_rl = 1.0 / (r - l)
    inv_tb = 1.0 / (t - b)
    w_clip = pos_clip[..., 3]
    pos_clip[..., 0] = pos_clip[..., 0] * (W * inv_rl) + w_clip * ((W - r - l) * inv_rl)
    pos_clip[..., 1] = pos_clip[..., 1] * (H * inv_tb) + w_clip * ((H - t - b) * inv_tb)
  pos_clip = pos_clip.contiguous()
  rast_out, _ = dr.rasterize(glctx, pos_clip, pos_idx, resolution=out_res)
  xyz_map, _ = dr.interpolate(pts_cam, rast_out, pos_idx)
  depth = xyz_map[...,2]

  if get_color:
    if has_tex:
      texc, _ = dr.interpolate(mesh_tensors['uv'], rast_out, mesh_tensors['uv_idx'])
      color = dr.texture(mesh_tensors['tex'], texc, filter_mode='linear')
    else:
      color, _ = dr.interpolate(mesh_tensors['vertex_color'], rast_out, pos_idx)
  else:
    color = None

  need_vnormals = get_normal or (get_color and use_light)
  if need_vnormals:
    vnormals_cam = transform_dirs(vnormals, ob_in_cams)
  if get_normal:
    normal_map, _ = dr.interpolate(vnormals_cam, rast_out, pos_idx)
    normal_map = F.normalize(normal_map, dim=-1)
    normal_map = torch.flip(normal_map, dims=[1])
  else:
    normal_map = None

  if get_color and use_light:
    if light_dir is not None:
      if isinstance(light_dir, np.ndarray) and light_dir.shape == (3,) and light_dir[0] == 0 and light_dir[1] == 0 and light_dir[2] == 1:
        light_dir_neg = _LIGHT_DIR_CACHE.get(device)
        if light_dir_neg is None:
          light_dir_neg = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float, device=device)
          _LIGHT_DIR_CACHE[device] = light_dir_neg
      else:
        light_dir_neg = F.normalize(-torch.as_tensor(light_dir, dtype=torch.float, device=device), dim=-1)
    else:
      light_dir_neg = F.normalize(torch.as_tensor(light_pos, dtype=torch.float, device=device).reshape(1,1,3) - pts_cam, dim=-1)
    diffuse_intensity = (F.normalize(vnormals_cam, dim=-1) * light_dir_neg).sum(dim=-1).clip(0, 1)[...,None]
    diffuse_intensity_map, _ = dr.interpolate(diffuse_intensity, rast_out, pos_idx)  # (N_pose, H, W, 1)
    if light_color is None:
      color = color * (w_ambient + diffuse_intensity_map * w_diffuse)
    else:
      light_color_t = torch.as_tensor(light_color, device=device, dtype=torch.float)
      color = color*w_ambient + diffuse_intensity_map*light_color_t*w_diffuse

  if get_color:
    color = color.clip(0,1)
    color = color * torch.clamp(rast_out[..., -1:], 0, 1) # Mask out background using alpha
    color = torch.flip(color, dims=[1])   # Flip Y coordinates
  depth = torch.flip(depth, dims=[1])
  extra['xyz_map'] = torch.flip(xyz_map, dims=[1])
  return color, depth, normal_map


def _cublas_deterministic_supported():
  if not torch.cuda.is_available() or not torch.cuda.is_initialized():
    return True
  if not hasattr(torch, "use_deterministic_algorithms"):
    return True
  prev_det = torch.are_deterministic_algorithms_enabled()
  prev_warn = (
    torch.is_deterministic_algorithms_warn_only_enabled()
    if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
    else False
  )
  try:
    try:
      torch.use_deterministic_algorithms(True, warn_only=False)
    except TypeError:
      torch.use_deterministic_algorithms(True)
    a = torch.zeros((1, 3, 3), device="cuda", dtype=torch.float32)
    b = torch.zeros((1, 3, 3), device="cuda", dtype=torch.float32)
    _ = torch.bmm(a, b)
    m = torch.zeros((4, 4), device="cuda", dtype=torch.float32)
    _ = m @ m
    return True
  except RuntimeError:
    return False
  finally:
    try:
      torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
    except TypeError:
      torch.use_deterministic_algorithms(prev_det)


def set_seed(random_seed, deterministic=True):
  import torch,random
  random_seed = int(random_seed)
  np.random.seed(random_seed)
  random.seed(random_seed)
  torch.manual_seed(random_seed)
  torch.cuda.manual_seed_all(random_seed)
  if not deterministic:
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda, "matmul"):
      torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, "allow_tf32"):
      torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "use_deterministic_algorithms"):
      torch.use_deterministic_algorithms(False)
    return
  cuda_initialized = torch.cuda.is_available() and torch.cuda.is_initialized()
  if not cuda_initialized:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False
  if hasattr(torch.backends.cuda, "matmul"):
    torch.backends.cuda.matmul.allow_tf32 = False
  if hasattr(torch.backends.cudnn, "allow_tf32"):
    torch.backends.cudnn.allow_tf32 = False
  if hasattr(torch, "use_deterministic_algorithms"):
    if not cuda_initialized or _cublas_deterministic_supported():
      torch.use_deterministic_algorithms(True)
    else:
      logging.warning(
        "CUDA/cuBLAS was already initialized without CUBLAS_WORKSPACE_CONFIG; "
        "falling back to torch.use_deterministic_algorithms(True, warn_only=True)."
      )
      try:
        torch.use_deterministic_algorithms(True, warn_only=True)
      except TypeError:
        pass


def add_err(pred,gt,model_pts,symetry_tfs=np.eye(4)[None]):
  """
  Average Distance of Model Points for objects with no indistinguishable views
  - by Hinterstoisser et al. (ACCV 2012).
  """
  pred_pts = transform_pts(model_pts, pred)
  gt_pts = transform_pts(model_pts, gt)
  e = np.linalg.norm(pred_pts - gt_pts, axis=-1).mean()
  return e

def adds_err(pred,gt,model_pts):
  """
  @pred: 4x4 mat
  @gt:
  @model: (N,3)
  """
  pred_pts = transform_pts(model_pts, pred)
  gt_pts = transform_pts(model_pts, gt)
  nn_index = cKDTree(pred_pts)
  nn_dists, _ = nn_index.query(gt_pts, k=1, workers=-1)
  e = nn_dists.mean()
  return e

def compute_auc_sklearn(errs, max_val=0.1, step=0.001):
  from sklearn import metrics
  errs = np.sort(np.array(errs))
  X = np.arange(0, max_val+step, step)
  Y = np.ones(len(X))
  for i,x in enumerate(X):
    y = (errs<=x).sum()/len(errs)
    Y[i] = y
    if y>=1:
      break
  auc = metrics.auc(X, Y) / (max_val*1)
  return auc



def normalizeRotation(pose):
  '''Assume no shear case
  '''
  new_pose = pose.copy()
  scales = np.linalg.norm(pose[:3,:3],axis=0)
  new_pose[:3,:3] /= scales.reshape(1,3)
  return new_pose



def toOpen3dCloud(points,colors=None,normals=None):
  cloud = o3d.geometry.PointCloud()
  cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
  if colors is not None:
    if colors.max()>1:
      colors = colors/255.0
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
  if normals is not None:
    cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
  return cloud



def make_grid_image(imgs, nrow, padding=5, pad_value=255):
  '''
  @imgs: (B,H,W,C) np array
  @nrow: num of images per row
  '''
  grid = torchvision.utils.make_grid(torch.as_tensor(np.asarray(imgs)).permute(0,3,1,2), nrow=nrow, padding=padding, pad_value=pad_value)
  grid = grid.permute(1,2,0).contiguous().data.cpu().numpy().astype(np.uint8)
  return grid


if wp is not None:
  @wp.kernel(enable_backward=False)
  def bilateral_filter_depth_kernel(depth:wp.array(dtype=float, ndim=2), out:wp.array(dtype=float, ndim=2), radius:int, zfar:float, sigmaD:float, sigmaR:float):
    h,w = wp.tid()
    H = depth.shape[0]
    W = depth.shape[1]
    if w>=W or h>=H:
      return
    out[h,w] = 0.0
    mean_depth = float(0.0)
    num_valid = int(0)
    for u in range(w-radius, w+radius+1):
      if u<0 or u>=W:
        continue
      for v in range(h-radius, h+radius+1):
        if v<0 or v>=H:
          continue
        cur_depth = depth[v,u]
        if cur_depth>=0.001 and cur_depth<zfar:
          num_valid += 1
          mean_depth += cur_depth
    if num_valid==0:
      return
    mean_depth /= float(num_valid)

    depthCenter = depth[h,w]
    sum_weight = float(0.0)
    sum = float(0.0)
    for u in range(w-radius, w+radius+1):
      if u<0 or u>=W:
        continue
      for v in range(h-radius, h+radius+1):
        if v<0 or v>=H:
          continue
        cur_depth = depth[v,u]
        if cur_depth>=0.001 and cur_depth<zfar and abs(cur_depth-mean_depth)<0.01:
          weight = wp.exp( -float((u-w)*(u-w) + (h-v)*(h-v)) / (2.0*sigmaD*sigmaD) - (depthCenter-cur_depth)*(depthCenter-cur_depth)/(2.0*sigmaR*sigmaR) )
          sum_weight += weight
          sum += weight*cur_depth
    if sum_weight>0 and num_valid>0:
      out[h,w] = sum/sum_weight

  def bilateral_filter_depth(depth, radius=2, zfar=10.0, sigmaD=2, sigmaR=100000, device='cuda'):
    if isinstance(depth, np.ndarray):
      depth_t = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32)).to(device=device, non_blocking=True)
    else:
      depth_t = depth.to(device=device, dtype=torch.float32).contiguous()
    depth_wp = wp.from_torch(depth_t)
    depth_out = torch.empty(depth_t.shape, dtype=torch.float32, device=device)
    out_wp = wp.from_torch(depth_out)
    wp.launch(kernel=bilateral_filter_depth_kernel, device=device, dim=[depth_t.shape[0], depth_t.shape[1]], inputs=[depth_wp, out_wp, radius, zfar, sigmaD, sigmaR])

    if isinstance(depth, np.ndarray):
      return depth_out.data.cpu().numpy()
    return depth_out


  @wp.kernel(enable_backward=False)
  def erode_depth_kernel(depth:wp.array(dtype=float, ndim=2), out:wp.array(dtype=float, ndim=2), radius:int, depth_diff_thres:float, ratio_thres:float, zfar:float):
    h,w = wp.tid()
    H = depth.shape[0]
    W = depth.shape[1]
    if w>=W or h>=H:
      return
    d_ori = depth[h,w]
    if d_ori<0.001 or d_ori>=zfar:
      out[h,w] = 0.0
      return
    bad_cnt = float(0)
    total = float(0)
    for u in range(w-radius, w+radius+1):
      if u<0 or u>=W:
        continue
      for v in range(h-radius, h+radius+1):
        if v<0 or v>=H:
          continue
        cur_depth = depth[v,u]
        total += 1.0
        if cur_depth<0.001 or cur_depth>=zfar or abs(cur_depth-d_ori)>depth_diff_thres:
          bad_cnt += 1.0
    if bad_cnt/total>ratio_thres:
      out[h,w] = 0.0
    else:
      out[h,w] = d_ori


  def erode_depth(depth, radius=2, depth_diff_thres=0.001, ratio_thres=0.8, zfar=10.0, device='cuda'):
    if isinstance(depth, np.ndarray):
      depth_t = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32)).to(device=device, non_blocking=True)
    else:
      depth_t = depth.to(device=device, dtype=torch.float32).contiguous()
    depth_wp = wp.from_torch(depth_t)
    depth_out = torch.empty(depth_t.shape, dtype=torch.float32, device=device)
    out_wp = wp.from_torch(depth_out)
    wp.launch(kernel=erode_depth_kernel, device=device, dim=[depth_t.shape[0], depth_t.shape[1]], inputs=[depth_wp, out_wp, radius, depth_diff_thres, ratio_thres, zfar],)

    if isinstance(depth, np.ndarray):
      return depth_out.data.cpu().numpy()
    return depth_out
else:
  def bilateral_filter_depth(*args, **kwargs):
    raise ImportError("warp-lang 未安装，无法调用 bilateral_filter_depth")

  def erode_depth(*args, **kwargs):
    raise ImportError("warp-lang 未安装，无法调用 erode_depth")



def depth2xyzmap(depth, K, uvs=None):
  invalid_mask = (depth<0.001)
  H,W = depth.shape[:2]
  if uvs is None:
    vs,us = np.meshgrid(np.arange(0,H),np.arange(0,W), sparse=False, indexing='ij')
    vs = vs.reshape(-1)
    us = us.reshape(-1)
  else:
    uvs = uvs.round().astype(int)
    us = uvs[:,0]
    vs = uvs[:,1]
  zs = depth[vs,us]
  xs = (us-K[0,2])*zs/K[0,0]
  ys = (vs-K[1,2])*zs/K[1,1]
  pts = np.stack((xs.reshape(-1),ys.reshape(-1),zs.reshape(-1)), 1)  #(N,3)
  xyz_map = np.zeros((H,W,3), dtype=np.float32)
  xyz_map[vs,us] = pts
  xyz_map[invalid_mask] = 0
  return xyz_map


def depth2xyzmap_batch(depths, Ks, zfar):
  '''
  @depths: torch tensor (B,H,W)
  @Ks: torch tensor (B,3,3) or (1,3,3)
  '''
  H,W = depths.shape[-2:]
  key = (H, W, depths.device)
  cached = _DEPTH2XYZ_GRID_CACHE.get(key)
  if cached is None:
    vs,us = torch.meshgrid(
      torch.arange(0, H, device=depths.device, dtype=torch.float32),
      torch.arange(0, W, device=depths.device, dtype=torch.float32),
      indexing='ij',
    )
    if len(_DEPTH2XYZ_GRID_CACHE) > 16:
      _DEPTH2XYZ_GRID_CACHE.clear()
    _DEPTH2XYZ_GRID_CACHE[key] = (vs, us)
  else:
    vs, us = cached

  zs = depths
  fx_inv = (1.0 / Ks[:, 0, 0]).view(-1, 1, 1)
  fy_inv = (1.0 / Ks[:, 1, 1]).view(-1, 1, 1)
  cx = Ks[:, 0, 2].view(-1, 1, 1)
  cy = Ks[:, 1, 2].view(-1, 1, 1)
  xs = (us[None] - cx) * zs * fx_inv
  ys = (vs[None] - cy) * zs * fy_inv
  xyz_maps = torch.stack([xs, ys, zs], dim=-1)
  if zfar == np.inf or zfar == float('inf'):
    invalid_mask = (~torch.isfinite(zs)) | (zs < 0.001)
  else:
    invalid_mask = (~torch.isfinite(zs)) | (zs < 0.001) | (zs > zfar)
  xyz_maps.masked_fill_(invalid_mask.unsqueeze(-1), 0.0)
  return xyz_maps



def rle_to_mask(rle: dict) -> np.ndarray:
  """Compute a binary mask from an uncompressed RLE."""
  h, w = rle["size"]
  mask = np.empty(h * w, dtype=bool)
  idx = 0
  parity = False
  for count in rle["counts"]:
      mask[idx : idx + count] = parity
      idx += count
      parity ^= True
  mask = mask.reshape(w, h)
  return mask.transpose()  # Put in C order


def depth_to_vis(depth, zmin=None, zmax=None, mode='rgb', inverse=True):
  if zmin is None:
    zmin = depth.min()
  if zmax is None:
    zmax = depth.max()

  if inverse:
    invalid = depth<0.001
    vis = zmin/(depth+1e-8)
    vis[invalid] = 0
  else:
    depth = depth.clip(zmin, zmax)
    invalid = (depth==zmin) | (depth==zmax)
    vis = (depth-zmin)/(zmax-zmin)
    vis[invalid] = 1

  if mode=='gray':
    vis = (vis*255).clip(0, 255).astype(np.uint8)
  elif mode=='rgb':
    vis = cv2.applyColorMap((vis*255).astype(np.uint8), cv2.COLORMAP_JET)[...,::-1]
  else:
    raise RuntimeError

  return vis



def sample_views_icosphere(n_views, subdivisions=None, radius=1):
  if subdivisions is not None:
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
  else:
    subdivision = 1
    while 1:
      mesh = trimesh.creation.icosphere(subdivisions=subdivision, radius=radius)
      if mesh.vertices.shape[0]>=n_views:
        break
      subdivision += 1
  cam_in_obs = np.tile(np.eye(4)[None], (len(mesh.vertices),1,1))
  cam_in_obs[:,:3,3] = mesh.vertices
  up = np.array([0,0,1])
  z_axis = -cam_in_obs[:,:3,3]  #(N,3)
  z_axis /= np.linalg.norm(z_axis, axis=-1).reshape(-1,1)
  x_axis = np.cross(up.reshape(1,3), z_axis)
  invalid = (x_axis==0).all(axis=-1)
  x_axis[invalid] = [1,0,0]
  x_axis /= np.linalg.norm(x_axis, axis=-1).reshape(-1,1)
  y_axis = np.cross(z_axis, x_axis)
  y_axis /= np.linalg.norm(y_axis, axis=-1).reshape(-1,1)
  cam_in_obs[:,:3,0] = x_axis
  cam_in_obs[:,:3,1] = y_axis
  cam_in_obs[:,:3,2] = z_axis
  return cam_in_obs



def to_homo(pts):
  '''
  @pts: (N,3 or 2) will homogeneliaze the last dimension
  '''
  assert len(pts.shape)==2, f'pts.shape: {pts.shape}'
  homo = np.concatenate((pts, np.ones((pts.shape[0],1))),axis=-1)
  return homo


def to_homo_torch(pts):
  '''
  @pts: shape can be (...,N,3 or 2) or (N,3) will homogeneliaze the last dimension
  '''
  ones = torch.ones((*pts.shape[:-1],1), dtype=torch.float, device=pts.device)
  homo = torch.cat((pts, ones),dim=-1)
  return homo


def transform_pts(pts,tf):
  """Transform 2d or 3d points
  @pts: (...,N_pts,3)
  @tf: (...,4,4)
  """
  if len(tf.shape)>=3 and tf.shape[-3]!=pts.shape[-2]:
    tf = tf[...,None,:,:]
  return (tf[...,:-1,:-1]@pts[...,None] + tf[...,:-1,-1:])[...,0]


def transform_dirs(dirs,tf):
  """
  @dirs: (...,3)
  @tf: (...,4,4)
  """
  if len(tf.shape)>=3 and tf.shape[-3]!=dirs.shape[-2]:
    tf = tf[...,None,:,:]
  return (tf[...,:3,:3]@dirs[...,None])[...,0]



def random_direction():
  '''https://stackoverflow.com/questions/33976911/generate-a-random-sample-of-points-distributed-on-the-surface-of-a-unit-sphere
  '''
  vec = np.random.randn(3).reshape(3)
  vec /= np.linalg.norm(vec)
  return vec



def compute_mesh_diameter(model_pts=None, mesh=None, n_sample=1000, seed=0):
  if mesh is not None:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    centered = verts - verts.mean(axis=0, keepdims=True)
    _, _, vh = scipy.linalg.svd(centered, full_matrices=False)
    pts = centered @ vh.T
    diameter = np.linalg.norm(pts.max(axis=0)-pts.min(axis=0))
    return float(diameter)

  if model_pts is None:
    raise ValueError("compute_mesh_diameter requires either model_pts or mesh")
  pts_arr = np.asarray(model_pts, dtype=np.float64)
  if len(pts_arr) == 0:
    raise ValueError("compute_mesh_diameter received empty model_pts")
  if len(pts_arr) == 1:
    return 0.0

  # 有限点集的最大欧氏直径必在 3D 凸包顶点上取得：将 O(N^2) 3.2GB 内存降至 <1MB 且求得精确直径
  pts = None
  if pts_arr.ndim == 2 and pts_arr.shape[1] == 3 and len(pts_arr) > 256:
    try:
      from scipy.spatial import ConvexHull
      hull = ConvexHull(pts_arr)
      pts = pts_arr[hull.vertices]
    except Exception:
      pts = None

  if pts is None:
    max_pair = 1500 if (n_sample is None) else min(int(n_sample), 1500)
    if max_pair <= 0:
      raise ValueError(f"compute_mesh_diameter requires positive n_sample, got {n_sample}")
    if len(pts_arr) <= max_pair:
      pts = pts_arr
    else:
      rng = np.random.default_rng(seed)
      ids = rng.choice(len(pts_arr), size=max_pair, replace=False)
      pts = pts_arr[ids]
  elif len(pts) > 2000:
    rng = np.random.default_rng(seed)
    pts = pts[rng.choice(len(pts), size=2000, replace=False)]

  dists = scipy.spatial.distance.pdist(pts)
  diameter = float(dists.max()) if dists.size > 0 else 0.0
  return diameter


_UNIT_BOX3D_OFFSETS_CACHE = {}


def compute_crop_window_tf_batch(pts=None, H=None, W=None, poses=None, K=None, crop_ratio=1.2, out_size=None, rgb=None, uvs=None, method='min_box', mesh_diameter=None):
  '''Project the points and find the cropping transform
  @pts: (N,3)
  @poses: (B,4,4) tensor
  @min_box: min_box/min_circle
  @scale: scale to apply to the tightly enclosing roi
  '''
  def compute_tf_batch(left, right, top, bottom):
    B = len(left)
    left = left.round()
    right = right.round()
    top = top.round()
    bottom = bottom.round()
    width = (right - left).clamp(min=1.0)
    height = (bottom - top).clamp(min=1.0)
    sx = float(out_size[0]) / width
    sy = float(out_size[1]) / height

    tf = torch.zeros((B, 3, 3), device=left.device, dtype=torch.float32)
    tf[:, 0, 0] = sx
    tf[:, 1, 1] = sy
    tf[:, 0, 2] = -left * sx
    tf[:, 1, 2] = -top * sy
    tf[:, 2, 2] = 1.0
    return tf

  device = poses.device if torch.is_tensor(poses) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  poses = torch.as_tensor(poses, device=device, dtype=torch.float32)
  B = len(poses)
  if method=='box_3d':
    radius_3d = float(mesh_diameter * crop_ratio * 0.5)
    unit_off = _UNIT_BOX3D_OFFSETS_CACHE.get(device)
    if unit_off is None:
      unit_off = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
        device=device,
        dtype=torch.float32,
      )
      _UNIT_BOX3D_OFFSETS_CACHE[device] = unit_off
    pts_5 = poses[:, :3, 3].unsqueeze(1) + unit_off.unsqueeze(0) * radius_3d
    K_t = K if (torch.is_tensor(K) and K.device == device and K.dtype == torch.float32) else torch.as_tensor(K, device=device, dtype=torch.float32)
    projected = torch.matmul(pts_5.reshape(-1, 3), K_t.T)
    z = projected[:, 2:3]
    z_safe = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
    uvs = (projected[:, :2] / z_safe).reshape(B, 5, 2)
    center = uvs[:, 0]
    rad_px = torch.abs(uvs[:, 1:] - center.unsqueeze(1)).reshape(B, -1).max(dim=-1)[0]
    left = center[:, 0] - rad_px
    right = center[:, 0] + rad_px
    top = center[:, 1] - rad_px
    bottom = center[:, 1] + rad_px
    return compute_tf_batch(left, right, top, bottom)

  else:
    raise RuntimeError(f"Unsupported method: {method}")



def cv_draw_text(img,text,uv_top_left,color=(255, 255, 255),fontScale=0.5,thickness=1,fontFace=cv2.FONT_HERSHEY_SIMPLEX,outline_color=None,line_spacing=1.5):
  H,W = img.shape[:2]
  uv_top_left = np.array(uv_top_left, dtype=float)
  assert uv_top_left.shape == (2,)

  for line in text.splitlines():
    (w, h), _ = cv2.getTextSize(text=line,fontFace=fontFace,fontScale=fontScale,thickness=thickness,)
    uv_bottom_left_i = uv_top_left + [0, h]

    ############# Ensure inside image
    while uv_bottom_left_i[0]<0:
      uv_bottom_left_i[0] += 1
    while uv_bottom_left_i[0]+w>=W:
      uv_bottom_left_i[0] -= 1
    while uv_bottom_left_i[1]>=H:
      uv_bottom_left_i[1] -= 1
    while uv_bottom_left_i[1]-h<0:
      uv_bottom_left_i[1] += 1

    org = tuple(uv_bottom_left_i.astype(int))

    if outline_color is not None:
      cv2.putText(img,text=line,org=org,fontFace=fontFace,fontScale=fontScale,color=outline_color,thickness=thickness,lineType=cv2.LINE_AA,)
    cv2.putText(img,text=line,org=org,fontFace=fontFace,fontScale=fontScale,color=color,thickness=thickness,lineType=cv2.LINE_AA,)
    uv_top_left[1] =  uv_bottom_left_i[1]-h+h*line_spacing
  return img


def trimesh_add_pure_colored_texture(mesh, color=np.array([255,255,255]), resolution=5):
  tex_img = np.tile(color.reshape(1,1,3), (resolution, resolution, 1)).astype(np.uint8)
  mesh = mesh.unwrap()
  mesh.visual = trimesh.visual.texture.TextureVisuals(uv=mesh.visual.uv,image=Image.fromarray(tex_img))
  return mesh




def project_3d_to_2d(pt,K,ob_in_cam):
  pt = pt.reshape(4,1)
  projected = K @ ((ob_in_cam@pt)[:3,:])
  projected = projected.reshape(-1)
  projected = projected/projected[2]
  return projected.reshape(-1)[:2].round().astype(int)


def draw_xyz_axis(color, ob_in_cam, scale=0.1, K=np.eye(3), thickness=3, transparency=0, is_input_rgb=False, in_place=False):
  '''
  @color: BGR (or RGB if is_input_rgb=True)
  '''
  xx = np.array([scale,0,0,1], dtype=float)
  yy = np.array([0,scale,0,1], dtype=float)
  zz = np.array([0,0,scale,1], dtype=float)
  origin = tuple(project_3d_to_2d(np.array([0,0,0,1], dtype=float), K, ob_in_cam))
  xx = tuple(project_3d_to_2d(xx, K, ob_in_cam))
  yy = tuple(project_3d_to_2d(yy, K, ob_in_cam))
  zz = tuple(project_3d_to_2d(zz, K, ob_in_cam))
  line_type = cv2.LINE_AA
  arrow_len = 0
  if is_input_rgb:
    axes = ((xx, (255, 0, 0)), (yy, (0, 255, 0)), (zz, (0, 0, 255)))
  else:
    axes = ((xx, (0, 0, 255)), (yy, (0, 255, 0)), (zz, (255, 0, 0)))

  if in_place and isinstance(color, np.ndarray) and color.flags["C_CONTIGUOUS"] and color.flags["WRITEABLE"]:
    tmp = color
  else:
    tmp = np.ascontiguousarray(color).copy()
  if transparency <= 0:
    for pt, col in axes:
      cv2.arrowedLine(tmp, origin, pt, color=col, thickness=thickness, line_type=line_type, tipLength=arrow_len)
    return tmp

  # ROI-only alpha blend for transparency > 0 (avoids 3x full-frame float64 np.linalg.norm)
  H, W = tmp.shape[:2]
  pad = max(4, int(thickness) * 2 + 2)
  alpha_new = float(1.0 - transparency)
  alpha_old = float(transparency)
  for pt, col in axes:
    x0 = max(0, min(origin[0], pt[0]) - pad)
    y0 = max(0, min(origin[1], pt[1]) - pad)
    x1 = min(W, max(origin[0], pt[0]) + pad + 1)
    y1 = min(H, max(origin[1], pt[1]) + pad + 1)
    if x1 <= x0 or y1 <= y0:
      continue
    roi = tmp[y0:y1, x0:x1]
    roi_drawn = roi.copy()
    cv2.arrowedLine(
      roi_drawn,
      (origin[0] - x0, origin[1] - y0),
      (pt[0] - x0, pt[1] - y0),
      color=col,
      thickness=thickness,
      line_type=line_type,
      tipLength=arrow_len,
    )
    changed = np.any(roi_drawn != roi, axis=-1)
    if np.any(changed):
      roi[changed] = (roi[changed] * alpha_old + roi_drawn[changed] * alpha_new).astype(np.uint8)
  return tmp


def draw_posed_3d_box(K, img, ob_in_cam, bbox, line_color=(0,255,0), linewidth=2):
  '''Revised from 6pack dataset/inference_dataset_nocs.py::projection
  @bbox: (2,3) min/max
  @line_color: RGB
  '''
  min_xyz = bbox.min(axis=0)
  xmin, ymin, zmin = min_xyz
  max_xyz = bbox.max(axis=0)
  xmax, ymax, zmax = max_xyz

  def draw_line3d(start,end,img):
    pts = np.stack((start,end),axis=0).reshape(-1,3)
    pts = (ob_in_cam@to_homo(pts).T).T[:,:3]   #(2,3)
    projected = (K@pts.T).T
    uv = np.round(projected[:,:2]/projected[:,2].reshape(-1,1)).astype(int)   #(2,2)
    img = cv2.line(img, uv[0].tolist(), uv[1].tolist(), color=line_color, thickness=linewidth, lineType=cv2.LINE_AA)
    return img

  for y in [ymin,ymax]:
    for z in [zmin,zmax]:
      start = np.array([xmin,y,z])
      end = start+np.array([xmax-xmin,0,0])
      img = draw_line3d(start,end,img)

  for x in [xmin,xmax]:
    for z in [zmin,zmax]:
      start = np.array([x,ymin,z])
      end = start+np.array([0,ymax-ymin,0])
      img = draw_line3d(start,end,img)

  for x in [xmin,xmax]:
    for y in [ymin,ymax]:
      start = np.array([x,y,zmin])
      end = start+np.array([0,0,zmax-zmin])
      img = draw_line3d(start,end,img)

  return img


def projection_matrix_from_intrinsics(K, height, width, znear, zfar, window_coords='y_down'):
  """Conversion of Hartley-Zisserman intrinsic matrix to OpenGL proj. matrix.

  Ref:
  1) https://strawlab.org/2011/11/05/augmented-reality-with-OpenGL
  2) https://github.com/strawlab/opengl-hz/blob/master/src/calib_test_utils.py

  :param K: 3x3 ndarray with the intrinsic camera matrix.
  :param x0 The X coordinate of the camera image origin (typically 0).
  :param y0: The Y coordinate of the camera image origin (typically 0).
  :param w: Image width.
  :param h: Image height.
  :param nc: Near clipping plane.
  :param fc: Far clipping plane.
  :param window_coords: 'y_up' or 'y_down'.
  :return: 4x4 ndarray with the OpenGL projection matrix.
  """
  x0 = 0
  y0 = 0
  w = width
  h = height
  nc = znear
  fc = zfar

  depth = float(fc - nc)
  q = -(fc + nc) / depth
  qn = -2 * (fc * nc) / depth

  # Draw our images upside down, so that all the pixel-based coordinate
  # systems are the same.
  if window_coords == 'y_up':
    proj = np.array([
      [2 * K[0, 0] / w, -2 * K[0, 1] / w, (-2 * K[0, 2] + w + 2 * x0) / w, 0],
      [0, -2 * K[1, 1] / h, (-2 * K[1, 2] + h + 2 * y0) / h, 0],
      [0, 0, q, qn],  # Sets near and far planes (glPerspective).
      [0, 0, -1, 0]
      ])

  # Draw the images upright and modify the projection matrix so that OpenGL
  # will generate window coords that compensate for the flipped image coords.
  elif window_coords == 'y_down':
    proj = np.array([
      [2 * K[0, 0] / w, -2 * K[0, 1] / w, (-2 * K[0, 2] + w + 2 * x0) / w, 0],
      [0, 2 * K[1, 1] / h, (2 * K[1, 2] - h + 2 * y0) / h, 0],
      [0, 0, q, qn],  # Sets near and far planes (glPerspective).
      [0, 0, -1, 0]
      ])
  else:
    raise NotImplementedError

  return proj



def symmetry_tfs_from_info(info, rot_angle_discrete=5):
  from scipy.spatial.transform import Rotation
  symmetry_tfs = [np.eye(4)]
  if info and 'symmetries_discrete' in info:
    tfs = np.array(info['symmetries_discrete'], dtype=np.float64).reshape(-1,4,4).copy()
    tfs[...,:3,3] *= 0.001
    symmetry_tfs += list(tfs)
  if info and 'symmetries_continuous' in info:
    sym = info['symmetries_continuous'][0]
    axis = np.array(sym['axis'], dtype=np.float64).reshape(3)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-12:
      raise ValueError("symmetries_continuous axis must be non-zero")
    axis = axis / axis_norm
    offset = np.array(sym.get('offset', [0, 0, 0]), dtype=np.float64).reshape(3) * 0.001
    for ang in np.arange(0.0, 360.0, float(rot_angle_discrete)):
      tf = np.eye(4)
      R_sym = Rotation.from_rotvec(axis * np.deg2rad(ang)).as_matrix()
      tf[:3,:3] = R_sym
      tf[:3,3] = (np.eye(3) - R_sym) @ offset
      symmetry_tfs.append(tf)
  if len(symmetry_tfs)==0:
    symmetry_tfs = [np.eye(4)]
  symmetry_tfs = np.array(symmetry_tfs)
  return symmetry_tfs



def pose_to_egocentric_delta_pose(A_in_cam, B_in_cam):
  '''Used for Pose Refinement. Given the object's two poses in camera, convert them to relative poses in camera's egocentric view
  @A_in_cam: (B,4,4) torch tensor
  '''
  trans_delta = B_in_cam[:,:3,3] - A_in_cam[:,:3,3]
  rot_mat_delta = B_in_cam[:,:3,:3]@A_in_cam[:,:3,:3].permute(0,2,1)
  return trans_delta, rot_mat_delta



def egocentric_delta_pose_to_pose(A_in_cam, trans_delta, rot_mat_delta):
  '''Used for Pose Refinement. Given the object's two poses in camera, convert them to relative poses in camera's egocentric view
  @A_in_cam: (B,4,4) torch tensor
  '''
  B_in_cam = torch.eye(4, dtype=torch.float, device=A_in_cam.device)[None].expand(len(A_in_cam),-1,-1).contiguous()
  B_in_cam[:,:3,3] = A_in_cam[:,:3,3]+trans_delta
  B_in_cam[:,:3,:3] = rot_mat_delta@A_in_cam[:,:3,:3]
  return B_in_cam


def sdg_load_bounding_box(file_path: str):
  """Load bounding boxes.
  Args:
      file_path: Path of the bounding box.

  Returns:
      A dictionary of the bounding boxes.
  """
  bbox_dict = {}
  bbox_array = np.load(file_path)
  for id, x_min, y_min, x_max, y_max, occlusion_ratio in zip(
      bbox_array["semanticId"],
      bbox_array["x_min"],
      bbox_array["y_min"],
      bbox_array["x_max"],
      bbox_array["y_max"],
      bbox_array["occlusionRatio"],
  ):
      bbox_dict[id] = {
          "x_min": x_min,
          "y_min": y_min,
          "x_max": x_max,
          "y_max": y_max,
          "occlusion_ratio": occlusion_ratio,
      }
  return bbox_dict


def texture_map_interpolation(tex_image_numpy):
  all_channels = []
  mask = np.all(tex_image_numpy == 0, axis=2)
  x = np.arange(0, tex_image_numpy.shape[1])
  y = np.arange(0, tex_image_numpy.shape[0])
  xx, yy = np.meshgrid(x, y)
  for each_channel in range(tex_image_numpy.shape[2]):
      curr_channel = tex_image_numpy[:,:,each_channel]
      x1 = xx[~mask]
      y1 = yy[~mask]
      newarr = curr_channel[~mask]
      GD1 = griddata((x1, y1), newarr.ravel(), (xx, yy), method='nearest')
      all_channels.append(GD1[:,:,np.newaxis].round().astype(np.uint8))
  final_image = np.concatenate(all_channels, axis =-1)
  return final_image



class OctreeManager:
  def __init__(self,pts=None,max_level=None,octree=None):
    import kaolin
    if octree is None:
      pts_quantized = kaolin.ops.spc.quantize_points(pts.contiguous(), level=max_level)
      self.octree = kaolin.ops.spc.unbatched_points_to_octree(pts_quantized, max_level, sorted=False)
    else:
      self.octree = octree
    lengths = torch.tensor([len(self.octree)], dtype=torch.int32).cpu()
    self.max_level, self.pyramids, self.exsum = kaolin.ops.spc.scan_octrees(self.octree,lengths)
    self.finest_vox_size = 2.0/(2**self.max_level)
    self.n_level = self.max_level+1
    self.vox_point_all_levels = kaolin.ops.spc.generate_points(self.octree, self.pyramids, self.exsum)
    self.point_hierarchy_dual, self.pyramid_dual = kaolin.ops.spc.unbatched_make_dual(self.vox_point_all_levels, self.pyramids[0])
    self.trinkets, self.pointers_to_parent = kaolin.ops.spc.unbatched_make_trinkets(self.vox_point_all_levels, self.pyramids[0], self.point_hierarchy_dual, self.pyramid_dual)
    self.n_vox = len(self.vox_point_all_levels)
    self.n_corners = len(self.point_hierarchy_dual)

    for level in range(self.n_level):
      vox_pts = self.get_level_quantized_points(level)
      corner_pts = self.get_level_corner_quantized_points(level)
      logging.info(f'level:{level}, vox_pts:{vox_pts.shape}, corner_pts:{corner_pts.shape}')

  def get_level_corner_quantized_points(self,level):
    start = self.pyramid_dual[...,1,level]
    num = self.pyramid_dual[...,0,level]
    return self.point_hierarchy_dual[start:start+num]

  def get_level_quantized_points(self,level):
    start = self.pyramids[...,1,level]
    num = self.pyramids[...,0,level]
    return self.vox_point_all_levels[start:start+num]


  def get_center_ids(self,x,level):
    '''Get ids with 0 starting from current level's first point
    '''
    import kaolin
    pidx = kaolin.ops.spc.unbatched_query(self.octree, self.exsum, x.float(), level, with_parents=False)
    return pidx


  def get_vox_size_at_level(self, level):
    return 2.0/(2**level)


  def draw(self,level, method='point'):
    import kaolin
    logging.info(f"level:{level}")
    vox_size = self.get_vox_size_at_level(level)

    if method=='point':
      corner_coords = self.get_level_corner_quantized_points(level)
      pts = corner_coords*vox_size - 1
      mesh = trimesh.points.PointCloud(pts.data.cpu().numpy().reshape(-1,3))
      return mesh


  def ray_trace(self,rays_o,rays_d,level,debug=False):
    """Octree is in normalized [-1,1] world coordinate frame
    'rays_o': ray origin in normalized world coordinate system
    'rays_d': (N,3) unit length ray direction in normalized world coordinate system
    'octree': spc
    @voxel_size: in the scale of [-1,1] space
    Return:
        ray_depths_in_out: traveling times, NOT the Z value; invalid will be zeros
    """
    from bundlesdf.mycuda import common
    import kaolin

    ray_index, rays_pid, depth_in_out = kaolin.render.spc.unbatched_raytrace(self.octree,self.vox_point_all_levels,self.pyramids[0],self.exsum,rays_o,rays_d,level=level,return_depth=True,with_exit=True)
    if ray_index.size()[0] == 0:
      logging.warning("[OctreeManager.ray_trace] batch has 0 intersections")
      ray_depths_in_out = torch.zeros((rays_o.shape[0],1,2), device=rays_o.device, dtype=rays_o.dtype)
      rays_pid = -torch.ones_like(rays_o[:, :1])
      rays_near = torch.zeros_like(rays_o[:, :1])
      rays_far = torch.zeros_like(rays_o[:, :1])
      return rays_near, rays_far, rays_pid, ray_depths_in_out

    intersected_ray_ids,counts = torch.unique_consecutive(ray_index,return_counts=True)
    max_intersections = counts.max().item()
    start_poss = torch.cat([torch.tensor([0], device=counts.device),torch.cumsum(counts[:-1],dim=0)],dim=0)

    ray_depths_in_out = common.postprocessOctreeRayTracing(ray_index.long().contiguous(),depth_in_out.contiguous(),intersected_ray_ids.long().contiguous(),start_poss.long().contiguous(), max_intersections, rays_o.shape[0])

    rays_far = ray_depths_in_out[:,:,1].max(dim=-1)[0].reshape(-1,1)
    rays_near = ray_depths_in_out[:,0,0].reshape(-1,1)

    return rays_near, rays_far, rays_pid, ray_depths_in_out


def make_yaml_dumpable(D):
  if isinstance(D, np.ndarray):
    return D.tolist()
  for d in D:
    if isinstance(D[d], dict) or isinstance(D[d], OrderedDict) or isinstance(D[d], defaultdict):
      D[d] = dict(D[d])
      D[d] = make_yaml_dumpable(D[d])
      continue
    if isinstance(D[d], np.ndarray):
      D[d] = D[d].tolist()
      continue
    if np.issubdtype(type(D[d]), int):
      D[d] = int(D[d])
      continue
    if np.issubdtype(type(D[d]), float):
      D[d] = float(D[d])
      continue
    if np.issubdtype(type(D[d]), str):
      D[d] = str(D[d])
      continue
    if isinstance(D[d], list):
      for i in range(len(D[d])):
        D[d][i] = make_yaml_dumpable(D[d][i])
      continue
  return dict(D)
