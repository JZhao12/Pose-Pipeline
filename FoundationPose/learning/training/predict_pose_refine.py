# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import functools
import os,sys,kornia
import threading
import time
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../../')
import numpy as np
import torch
from omegaconf import OmegaConf
from learning.models.refine_network import RefineNet
from learning.datasets.h5_dataset import *
from Utils import *
from datareader import *



@torch.inference_mode()
def make_crop_data_batch(render_size, ob_in_cams, mesh, rgb, depth, K, crop_ratio, xyz_map, normal_map=None, mesh_diameter=None, cfg=None, glctx=None, mesh_tensors=None, dataset:PoseRefinePairH5Dataset=None, rgb_chw=None, xyz_chw=None, K_tensor=None):
  H,W = depth.shape[:2]
  render_hw = (int(render_size[0]), int(render_size[1]))
  input_resize = tuple(cfg['input_resize'])
  use_normal = bool(cfg['use_normal'])
  method = 'box_3d'
  device = ob_in_cams.device if torch.is_tensor(ob_in_cams) else torch.device('cuda')
  poseA = ob_in_cams if (torch.is_tensor(ob_in_cams) and ob_in_cams.device == device and ob_in_cams.dtype == torch.float32) else torch.as_tensor(ob_in_cams, dtype=torch.float32, device=device)
  K_t = K_tensor if K_tensor is not None else torch.as_tensor(K, device=device, dtype=torch.float32)

  tf_to_crops = compute_crop_window_tf_batch(pts=None, H=H, W=W, poses=poseA, K=K_t, crop_ratio=crop_ratio, out_size=(render_hw[1], render_hw[0]), method=method, mesh_diameter=mesh_diameter)

  B = len(poseA)
  bs = 512
  bbox2d_ori = bbox2d_from_crop_tf(tf_to_crops, input_resize)

  if B <= bs:
    extra = {}
    rgb_r, depth_r, normal_r = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=poseA, context='cuda', get_normal=use_normal, glctx=glctx, mesh_tensors=mesh_tensors, output_size=input_resize, bbox2d=bbox2d_ori, use_light=True, extra=extra)
    rgb_rs = rgb_r.permute(0,3,1,2) * 255.0
    xyz_map_rs = extra['xyz_map'].permute(0,3,1,2)
    normal_rs = normal_r.permute(0,3,1,2) if use_normal else None
  else:
    rgb_rs_l = []
    normal_rs_l = []
    xyz_map_rs_l = []
    for b in range(0, B, bs):
      extra = {}
      rgb_r, depth_r, normal_r = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=poseA[b:b+bs], context='cuda', get_normal=use_normal, glctx=glctx, mesh_tensors=mesh_tensors, output_size=input_resize, bbox2d=bbox2d_ori[b:b+bs], use_light=True, extra=extra)
      rgb_rs_l.append(rgb_r)
      if use_normal:
        normal_rs_l.append(normal_r)
      xyz_map_rs_l.append(extra['xyz_map'])
    rgb_rs = torch.cat(rgb_rs_l, dim=0).permute(0,3,1,2) * 255.0
    xyz_map_rs = torch.cat(xyz_map_rs_l, dim=0).permute(0,3,1,2)
    normal_rs = torch.cat(normal_rs_l, dim=0).permute(0,3,1,2) if use_normal else None

  Ks = K_t.reshape(1, 3, 3).expand(B, 3, 3)

  if rgb_chw is None:
    rgb_chw = torch.as_tensor(rgb, dtype=torch.float32, device=device).permute(2,0,1).unsqueeze(0).contiguous()
  if xyz_chw is None:
    xyz_chw = torch.as_tensor(xyz_map, device=device, dtype=torch.float32).permute(2,0,1).unsqueeze(0).contiguous()

  crop_grid = make_crop_grid_batch(tf_to_crops, (H, W), render_hw)
  rgbBs = F.grid_sample(rgb_chw.expand(B, -1, -1, -1), crop_grid, mode='bilinear', padding_mode='zeros', align_corners=False)
  xyz_mapBs = F.grid_sample(xyz_chw.expand(B, -1, -1, -1), crop_grid, mode='nearest', padding_mode='zeros', align_corners=False)

  if tuple(rgb_rs.shape[-2:]) != input_resize:
    rgbAs = F.grid_sample(rgb_rs, crop_grid, mode='bilinear', padding_mode='zeros', align_corners=False)
  else:
    rgbAs = rgb_rs
  if tuple(xyz_map_rs.shape[-2:]) != input_resize:
    xyz_mapAs = F.grid_sample(xyz_map_rs, crop_grid, mode='nearest', padding_mode='zeros', align_corners=False)
  else:
    xyz_mapAs = xyz_map_rs

  if use_normal:
    normalAs = F.grid_sample(normal_rs, crop_grid, mode='nearest', padding_mode='zeros', align_corners=False)
    normalBs = F.grid_sample(torch.as_tensor(normal_map, dtype=torch.float32, device=device).permute(2,0,1)[None].expand(B,-1,-1,-1), crop_grid, mode='nearest', padding_mode='zeros', align_corners=False)
  else:
    normalAs = None
    normalBs = None

  mesh_diameters = torch.full((B,), float(mesh_diameter), dtype=torch.float32, device=device)
  pose_data = BatchPoseData(rgbAs=rgbAs, rgbBs=rgbBs, depthAs=None, depthBs=None, normalAs=normalAs, normalBs=normalBs, poseA=poseA, poseB=None, xyz_mapAs=xyz_mapAs, xyz_mapBs=xyz_mapBs, tf_to_crops=tf_to_crops, Ks=Ks, mesh_diameters=mesh_diameters)
  pose_data = dataset.transform_batch(batch=pose_data, H_ori=H, W_ori=W, bound=1)

  return pose_data



def _fast_so3_exp_map(log_rot: torch.Tensor) -> torch.Tensor:
  '''Fast vectorized Rodrigues map (B, 3) -> (B, 3, 3), equivalent to pytorch3d.transforms.so3_exp_map (<2e-7 diff).'''
  theta2 = (log_rot * log_rot).sum(dim=-1, keepdim=True)
  theta = torch.sqrt(theta2.clamp(min=1e-12))
  small = theta2 < 1e-6
  a_c = torch.where(small, 1.0 - theta2 * (1.0 / 6.0), torch.sin(theta) / theta)
  b_c = torch.where(small, 0.5 - theta2 * (1.0 / 24.0), (1.0 - torch.cos(theta)) / theta2.clamp(min=1e-12))
  wx, wy, wz = log_rot[:, 0], log_rot[:, 1], log_rot[:, 2]
  z = torch.zeros_like(wx)
  K = torch.stack([
    torch.stack([z, -wz, wy], dim=-1),
    torch.stack([wz, z, -wx], dim=-1),
    torch.stack([-wy, wx, z], dim=-1),
  ], dim=-2)
  eye3 = torch.eye(3, device=log_rot.device, dtype=log_rot.dtype).unsqueeze(0)
  return eye3 + a_c.unsqueeze(-1) * K + b_c.unsqueeze(-1) * torch.bmm(K, K)


class PoseRefinePredictor:
  def __init__(self,):
    logging.info("welcome")
    self.amp = True
    self.run_name = "2023-10-28-18-33-37"
    model_name = 'model_best.pth'
    code_dir = os.path.dirname(os.path.realpath(__file__))
    ckpt_dir = f'{code_dir}/../../weights/{self.run_name}/{model_name}'

    self.cfg = OmegaConf.load(f'{code_dir}/../../weights/{self.run_name}/config.yml')

    self.cfg['ckpt_dir'] = ckpt_dir
    self.cfg['enable_amp'] = True

    ########## Defaults, to be backward compatible
    if 'use_normal' not in self.cfg:
      self.cfg['use_normal'] = False
    if 'use_mask' not in self.cfg:
      self.cfg['use_mask'] = False
    if 'use_BN' not in self.cfg:
      self.cfg['use_BN'] = False
    if 'c_in' not in self.cfg:
      self.cfg['c_in'] = 4
    if 'crop_ratio' not in self.cfg or self.cfg['crop_ratio'] is None:
      self.cfg['crop_ratio'] = 1.2
    if 'n_view' not in self.cfg:
      self.cfg['n_view'] = 1
    if 'trans_rep' not in self.cfg:
      self.cfg['trans_rep'] = 'tracknet'
    if 'rot_rep' not in self.cfg:
      self.cfg['rot_rep'] = 'axis_angle'
    if 'zfar' not in self.cfg:
      self.cfg['zfar'] = 3
    if 'normalize_xyz' not in self.cfg:
      self.cfg['normalize_xyz'] = False
    if isinstance(self.cfg['zfar'], str) and 'inf' in self.cfg['zfar'].lower():
      self.cfg['zfar'] = np.inf
    if 'normal_uint8' not in self.cfg:
      self.cfg['normal_uint8'] = False
    logging.info(f"self.cfg: \n {OmegaConf.to_yaml(self.cfg)}")

    self.dataset = PoseRefinePairH5Dataset(cfg=self.cfg, h5_file='', mode='test')
    self.model = RefineNet(cfg=self.cfg, c_in=self.cfg['c_in']).cuda()

    logging.info(f"Using pretrained model from {ckpt_dir}")
    ckpt = torch.load(ckpt_dir)
    if 'model' in ckpt:
      ckpt = ckpt['model']
    self.model.load_state_dict(ckpt)

    self.model.cuda().eval()
    # Cache plain Python dict config to eliminate per-frame OmegaConf lookup/comparison overhead (~2.3 ms/frame)
    self._cfg_dict = OmegaConf.to_container(self.cfg, resolve=True)
    self._cfg_dict['input_resize'] = tuple(int(v) for v in self._cfg_dict['input_resize'])
    self._input_resize = self._cfg_dict['input_resize']
    self._use_normal = bool(self._cfg_dict['use_normal'])
    self._crop_ratio = float(self._cfg_dict['crop_ratio'])
    self._trans_rep = self._cfg_dict['trans_rep']
    self._rot_rep = self._cfg_dict['rot_rep']
    self._normalize_xyz = bool(self._cfg_dict['normalize_xyz'])
    self._rot_normalizer = float(self._cfg_dict['rot_normalizer'])
    tn = self._cfg_dict['trans_normalizer']
    self._trans_normalizer = float(tn) if isinstance(tn, (int, float)) else torch.as_tensor(list(tn), device='cuda', dtype=torch.float32).reshape(1, 3)
    self.dataset.cfg = self._cfg_dict
    logging.info("init done")
    self.last_trans_update = None
    self.last_rot_update = None
    self._b1_graph_cache = {}
    self._b1_graph_lock = threading.Lock()
    self._compiled_model = None
    self._compile_attempted = False

  def _get_large_batch_model(self):
    det_on = bool(
      hasattr(torch, 'are_deterministic_algorithms_enabled')
      and torch.are_deterministic_algorithms_enabled()
    )
    if det_on or getattr(self.model, 'training', False) or not torch.cuda.is_available():
      return self.model
    compiled = getattr(self, '_compiled_model', None)
    if compiled is not None:
      return compiled
    if getattr(self, '_compile_attempted', False):
      return self.model
    self._compile_attempted = True
    try:
      try:
        from src.config import ensure_writable_compile_cache, is_torch_compile_enabled
      except ImportError:
        from config import ensure_writable_compile_cache, is_torch_compile_enabled
      if is_torch_compile_enabled(deterministic=det_on) and hasattr(torch, 'compile'):
        ensure_writable_compile_cache()
        self._compiled_model = torch.compile(self.model, mode='default')
        return self._compiled_model
    except Exception as exc:
      logging.debug(f"PoseRefinePredictor torch.compile 跳过：{exc}")
    return self.model

  def _model_device(self) -> torch.device:
    try:
      return next(self.model.parameters()).device
    except StopIteration:
      return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

  def clear_runtime_caches(self) -> None:
    lock = getattr(self, '_b1_graph_lock', None)
    cache = getattr(self, '_b1_graph_cache', None)
    if cache is not None:
      if lock is not None:
        with lock:
          for ent in cache.values():
            if isinstance(ent, list) and len(ent) >= 6 and ent[5] is not None:
              try:
                ent[5].synchronize()
              except Exception:
                pass
          cache.clear()
      else:
        cache.clear()
    self._compiled_model = None
    self._compile_attempted = False
    self._graph_pool = None

  @staticmethod
  def _model_storage_fingerprint(model) -> tuple:
    first_ptr = 0
    last_ptr = 0
    try:
      for p in model.parameters():
        ptr = int(p.data_ptr())
        if first_ptr == 0:
          first_ptr = ptr
        last_ptr = ptr
      if first_ptr == 0:
        for b in model.buffers():
          ptr = int(b.data_ptr())
          if first_ptr == 0:
            first_ptr = ptr
          last_ptr = ptr
    except Exception:
      pass
    return (first_ptr, last_ptr)

  @staticmethod
  def _apply_occ_roi(depth_in, xyz_in, occ_roi, device):
    """将遮挡 ROI 掩码安全应用于 depth 与 xyz_map（兼容 NumPy/Tensor 输入与任意非 bool 掩码类型）。"""
    if occ_roi is None:
      return depth_in, xyz_in, None
    y0, y1, x0, x1, occ_raw = occ_roi
    if torch.is_tensor(depth_in):
      d_t = depth_in.to(device=device, dtype=torch.float32).clone()
    else:
      d_t = torch.from_numpy(np.ascontiguousarray(depth_in)).to(device=device, dtype=torch.float32).clone()
    if torch.is_tensor(xyz_in):
      xyz_t = xyz_in.to(device=device, dtype=torch.float32).clone()
    else:
      xyz_t = torch.from_numpy(np.ascontiguousarray(xyz_in)).to(device=device, dtype=torch.float32).clone()
    occ_t = torch.as_tensor(occ_raw, device=device) > 0
    occ_t = occ_t.to(dtype=torch.bool)
    d_t[y0:y1, x0:x1][occ_t] = 0.0
    xyz_t[y0:y1, x0:x1][occ_t] = 0.0
    return d_t, xyz_t, occ_t

  def _forward_model(self, A: torch.Tensor, B: torch.Tensor):
    '''Run RefineNet forward, replaying a captured CUDA Graph for fixed small batch sizes (1..16) to eliminate Python launch overhead.'''
    det_flag = bool(torch.are_deterministic_algorithms_enabled()) if hasattr(torch, 'are_deterministic_algorithms_enabled') else False
    if (
      1 <= A.shape[0] <= 16
      and A.is_cuda
      and not det_flag
      and not torch.cuda.is_current_stream_capturing()
    ):
      cudnn_det = bool(torch.backends.cudnn.deterministic)
      cudnn_bench = bool(torch.backends.cudnn.benchmark)
      cudnn_tf32 = bool(getattr(torch.backends.cudnn, 'allow_tf32', False))
      matmul_tf32 = bool(getattr(getattr(torch.backends.cuda, 'matmul', None), 'allow_tf32', False))
      model_training = bool(getattr(self.model, 'training', False))
      storage_fp = self._model_storage_fingerprint(self.model)
      key = (
        id(self.model),
        storage_fp,
        model_training,
        tuple(A.shape),
        tuple(B.shape),
        A.dtype,
        B.dtype,
        A.device,
        B.device,
        bool(self.amp),
        det_flag,
        cudnn_det,
        cudnn_bench,
        cudnn_tf32,
        matmul_tf32,
      )
      lock = getattr(self, '_b1_graph_lock', None)
      if lock is None:
        lock = threading.Lock()
        self._b1_graph_lock = lock
      cache = getattr(self, '_b1_graph_cache', None)
      if cache is None:
        cache = {}
        self._b1_graph_cache = cache
      with lock:
        entry = cache.get(key)
        if entry is None:
          try:
            static_A = A.contiguous().clone()
            static_B = B.contiguous().clone()
            warmup_stream = torch.cuda.Stream(device=A.device)
            warmup_stream.wait_stream(torch.cuda.current_stream(device=A.device))
            with torch.cuda.stream(warmup_stream):
              for _ in range(3):
                with torch.amp.autocast('cuda', enabled=self.amp):
                  _ = self.model(static_A, static_B)
            torch.cuda.current_stream(device=A.device).wait_stream(warmup_stream)
            if len(cache) >= 8:
              for ent in cache.values():
                if isinstance(ent, list) and len(ent) >= 6 and ent[5] is not None:
                  try:
                    ent[5].synchronize()
                  except Exception:
                    pass
              cache.clear()
            pool = getattr(self, '_graph_pool', None)
            if pool is None:
              pool = torch.cuda.graph_pool_handle()
              self._graph_pool = pool
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
              with torch.amp.autocast('cuda', enabled=self.amp):
                static_out = self.model(static_A, static_B)
            replay_event = torch.cuda.Event()
            entry = [graph, static_A, static_B, static_out, None, replay_event]
            cache[key] = entry
          except torch.cuda.OutOfMemoryError as exc_oom:
            logging.warning(f"RefineNet CUDA Graph 捕获 OOM，清空图缓存并降级普通前向（不永久拉黑）：{exc_oom}")
            for ent in cache.values():
              if isinstance(ent, list) and len(ent) >= 6 and ent[5] is not None:
                try:
                  ent[5].synchronize()
                except Exception:
                  pass
            cache.clear()
            self._graph_pool = None
            try:
              torch.cuda.synchronize()
            except Exception:
              pass
            torch.cuda.empty_cache()
            entry = False
          except Exception as exc_g:
            logging.warning(f"RefineNet CUDA Graph 捕获失败，该形状降级普通前向：{exc_g}")
            entry = False
            cache[key] = entry
        if entry:
          graph, static_A, static_B, static_out, last_stream, replay_event = entry
          cur_stream = torch.cuda.current_stream(device=A.device)
          if last_stream is not None and last_stream != cur_stream:
            cur_stream.wait_event(replay_event)
          static_A.copy_(A)
          static_B.copy_(B)
          graph.replay()
          out = {k: v.float().clone() for k, v in static_out.items()}
          replay_event.record(cur_stream)
          entry[4] = cur_stream
          return out

    model_fn = self._get_large_batch_model() if A.is_cuda and A.shape[0] > 16 else self.model
    with torch.amp.autocast('cuda', enabled=self.amp):
      output = model_fn(A, B)
    return {k: v.float() for k, v in output.items()}

  @torch.inference_mode()
  def predict_multi(self, rgb, depth, K, xyz_map, items, glctx=None, iteration=2):
    '''多物体批量精修：整帧 RGB/depth/xyz 只上传一次，跨物体合并 RefineNet 单次前向（支持小 batch CUDA Graph）。

    @items: list of dict with keys: mesh, mesh_tensors, ob_in_cam (1,4,4 or 4,4), mesh_diameter
    Returns: list of (1,4,4) CUDA tensors in the same order as items.
    '''
    if iteration < 1:
      raise ValueError(f"PoseRefinePredictor.predict_multi requires iteration >= 1, got {iteration}")
    if not items:
      return []
    if len(items) == 1:
      it = items[0]
      d_single = depth
      xyz_single = xyz_map
      occ_roi = it.get("occ_roi")
      if occ_roi is not None:
        device = self._model_device()
        d_single, xyz_single, _ = self._apply_occ_roi(depth, xyz_map, occ_roi, device)
      pose_out, _ = self.predict(
        rgb=rgb, depth=d_single, K=K, ob_in_cams=it["ob_in_cam"], xyz_map=xyz_single,
        normal_map=None, get_vis=False, mesh=it["mesh"], mesh_tensors=it["mesh_tensors"],
        glctx=glctx, mesh_diameter=it["mesh_diameter"], iteration=iteration,
      )
      return [pose_out.reshape(1, 4, 4)]

    device = self._model_device()
    crop_ratio = self._crop_ratio
    if torch.is_tensor(rgb):
      rgb_tensor = rgb.to(device=device, dtype=torch.float32)
    else:
      rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb)).to(device=device, non_blocking=True).float()
    if torch.is_tensor(depth):
      depth_tensor = depth.to(device=device, dtype=torch.float32)
    else:
      depth_tensor = torch.from_numpy(np.ascontiguousarray(depth)).to(device=device, non_blocking=True).float()
    if torch.is_tensor(xyz_map):
      xyz_map_tensor = xyz_map.to(device=device, dtype=torch.float32)
    else:
      xyz_map_tensor = torch.from_numpy(np.ascontiguousarray(xyz_map)).to(device=device, non_blocking=True).float()
    rgb_chw = rgb_tensor.permute(2, 0, 1).unsqueeze(0).contiguous()
    xyz_chw = xyz_map_tensor.permute(2, 0, 1).unsqueeze(0).contiguous()
    K_t = K if (torch.is_tensor(K) and K.device == device and K.dtype == torch.float32) else torch.as_tensor(K, device=device, dtype=torch.float32)
    trans_normalizer = (
      self._trans_normalizer.to(device=device)
      if torch.is_tensor(self._trans_normalizer) and self._trans_normalizer.device != device
      else self._trans_normalizer
    )

    cur_poses = [
      (
        it["ob_in_cam"].to(device=device, dtype=torch.float32)
        if torch.is_tensor(it["ob_in_cam"])
        else torch.as_tensor(it["ob_in_cam"], device=device, dtype=torch.float32)
      ).reshape(1, 4, 4)
      for it in items
    ]
    diam_scales = torch.tensor(
      [float(it["mesh_diameter"]) * 0.5 for it in items],
      device=device, dtype=torch.float32,
    ).reshape(-1, 1)

    item_depth_views = []
    for it in items:
      occ_roi = it.get("occ_roi")
      if occ_roi is not None:
        y0, y1, x0, x1, _ = occ_roi
        d_i, xyz_i, occ_t = self._apply_occ_roi(depth_tensor, xyz_map_tensor, occ_roi, device)
        xyz_chw_i = xyz_chw.clone()
        xyz_chw_i[0, :, y0:y1, x0:x1][:, occ_t] = 0.0
        item_depth_views.append((d_i, xyz_i, xyz_chw_i))
      else:
        item_depth_views.append((depth_tensor, xyz_map_tensor, xyz_chw))

    for _ in range(iteration):
      As, Bs, poseAs, Ks_list, tfs_list = [], [], [], [], []
      for idx, it in enumerate(items):
        d_use, xyz_use, xyz_chw_use = item_depth_views[idx]
        pd = make_crop_data_batch(
          self._input_resize, cur_poses[idx], it["mesh"], rgb_tensor, d_use, K,
          crop_ratio=crop_ratio, normal_map=None, xyz_map=xyz_use,
          cfg=self._cfg_dict, glctx=glctx, mesh_tensors=it["mesh_tensors"],
          dataset=self.dataset, mesh_diameter=it["mesh_diameter"],
          rgb_chw=rgb_chw, xyz_chw=xyz_chw_use, K_tensor=K_t,
        )
        As.append(torch.cat([pd.rgbAs, pd.xyz_mapAs], dim=1))
        Bs.append(torch.cat([pd.rgbBs, pd.xyz_mapBs], dim=1))
        poseAs.append(pd.poseA)
        Ks_list.append(pd.Ks)
        tfs_list.append(pd.tf_to_crops)

      A_cat = torch.cat(As, dim=0)
      B_cat = torch.cat(Bs, dim=0)
      poseA_cat = torch.cat(poseAs, dim=0)
      output = self._forward_model(A_cat, B_cat)

      if self._trans_rep == 'tracknet':
        if not self._normalize_xyz:
          trans_delta = torch.tanh(output["trans"]) * trans_normalizer
        else:
          trans_delta = output["trans"]
      elif self._trans_rep == 'deepim':
        Ks_cat = torch.cat(Ks_list, dim=0)
        tfs_cat = torch.cat(tfs_list, dim=0)
        centers = poseA_cat[..., :3, 3]
        uvs = (Ks_cat @ centers.reshape(-1, 3, 1)).reshape(-1, 3)
        uvs = uvs / uvs[:, 2:3]
        uvA_crop = (tfs_cat @ uvs.reshape(-1, 3, 1)).reshape(-1, 3)[:, :2]
        z_pred = output['trans'][:, 2] * poseA_cat[..., 2, 3]
        uv_pred_crop = uvA_crop + output['trans'][:, :2] * self._input_resize[0]
        uv_pred = transform_pts(uv_pred_crop, tfs_cat.inverse())
        center_pred = torch.cat([uv_pred, torch.ones((len(items), 1), dtype=torch.float32, device=device)], dim=-1)
        center_pred = (Ks_cat.inverse() @ center_pred.reshape(len(items), 3, 1)).reshape(len(items), 3) * z_pred.reshape(len(items), 1)
        trans_delta = center_pred - poseA_cat[..., :3, 3]
      else:
        trans_delta = output["trans"]

      if self._rot_rep == 'axis_angle':
        rot_mat_delta = torch.tanh(output["rot"]) * self._rot_normalizer
        rot_mat_delta = _fast_so3_exp_map(rot_mat_delta).permute(0, 2, 1)
      elif self._rot_rep == '6d':
        rot_mat_delta = rotation_6d_to_matrix(output['rot']).permute(0, 2, 1)
      else:
        raise RuntimeError(f"Unsupported rot_rep: {self._rot_rep}")

      if self._normalize_xyz:
        trans_delta = trans_delta * diam_scales

      updated = egocentric_delta_pose_to_pose(poseA_cat, trans_delta=trans_delta, rot_mat_delta=rot_mat_delta)
      cur_poses = [updated[i:i+1] for i in range(len(items))]

    return cur_poses


  @torch.inference_mode()
  def predict(self, rgb, depth, K, ob_in_cams, xyz_map, normal_map=None, get_vis=False, mesh=None, mesh_tensors=None, glctx=None, mesh_diameter=None, iteration=5):
    '''
    @rgb: np array (H,W,3)
    @ob_in_cams: np array or torch tensor (N,4,4)
    '''
    if iteration < 1:
      raise ValueError(f"PoseRefinePredictor.predict requires iteration >= 1, got {iteration}")
    ob_centered_in_cams = ob_in_cams
    mesh_centered = mesh

    if not self._use_normal:
      normal_map = None

    crop_ratio = self._crop_ratio
    bs = 1024

    device = self._model_device()
    B_in_cams = ob_centered_in_cams if (torch.is_tensor(ob_centered_in_cams) and ob_centered_in_cams.device == device and ob_centered_in_cams.dtype == torch.float32) else torch.as_tensor(ob_centered_in_cams, device=device, dtype=torch.float32)
    N_poses = len(B_in_cams)
    if N_poses == 0:
      return torch.zeros((0, 4, 4), dtype=torch.float32, device=device), None

    if mesh_tensors is None:
      mesh_tensors = make_mesh_tensors(mesh_centered, device=device)

    if torch.is_tensor(rgb):
      rgb_tensor = rgb.to(device=device, dtype=torch.float32)
    else:
      rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb)).to(device=device, non_blocking=True).float()
    if torch.is_tensor(depth):
      depth_tensor = depth.to(device=device, dtype=torch.float32)
    else:
      depth_tensor = torch.from_numpy(np.ascontiguousarray(depth)).to(device=device, non_blocking=True).float()
    if torch.is_tensor(xyz_map):
      xyz_map_tensor = xyz_map.to(device=device, dtype=torch.float32)
    else:
      xyz_map_tensor = torch.from_numpy(np.ascontiguousarray(xyz_map)).to(device=device, non_blocking=True).float()
    rgb_chw = rgb_tensor.permute(2, 0, 1).unsqueeze(0).contiguous()
    xyz_chw = xyz_map_tensor.permute(2, 0, 1).unsqueeze(0).contiguous()
    K_t = K if (torch.is_tensor(K) and K.device == device and K.dtype == torch.float32) else torch.as_tensor(K, device=device, dtype=torch.float32)
    trans_normalizer = (
      self._trans_normalizer.to(device=device)
      if torch.is_tensor(self._trans_normalizer) and self._trans_normalizer.device != device
      else self._trans_normalizer
    )

    trans_delta = None
    rot_mat_delta = None
    for _ in range(iteration):
      pose_data = make_crop_data_batch(self._input_resize, B_in_cams, mesh_centered, rgb_tensor, depth_tensor, K, crop_ratio=crop_ratio, normal_map=normal_map, xyz_map=xyz_map_tensor, cfg=self._cfg_dict, glctx=glctx, mesh_tensors=mesh_tensors, dataset=self.dataset, mesh_diameter=mesh_diameter, rgb_chw=rgb_chw, xyz_chw=xyz_chw, K_tensor=K_t)
      B_in_cams_list = []
      for b in range(0, pose_data.rgbAs.shape[0], bs):
        A = torch.cat([pose_data.rgbAs[b:b+bs], pose_data.xyz_mapAs[b:b+bs]], dim=1)
        B = torch.cat([pose_data.rgbBs[b:b+bs], pose_data.xyz_mapBs[b:b+bs]], dim=1)
        output = self._forward_model(A, B)
        if self._trans_rep == 'tracknet':
          if not self._normalize_xyz:
            trans_delta = torch.tanh(output["trans"]) * trans_normalizer
          else:
            trans_delta = output["trans"]

        elif self._trans_rep == 'deepim':
          def project_and_transform_to_crop(centers):
            uvs = (pose_data.Ks[b:b+bs]@centers.reshape(-1,3,1)).reshape(-1,3)
            uvs = uvs/uvs[:,2:3]
            uvs = (pose_data.tf_to_crops[b:b+bs]@uvs.reshape(-1,3,1)).reshape(-1,3)
            return uvs[:,:2]

          rot_delta = output["rot"]
          z_pred = output['trans'][:,2]*pose_data.poseA[b:b+bs][...,2,3]
          uvA_crop = project_and_transform_to_crop(pose_data.poseA[b:b+bs][...,:3,3])
          uv_pred_crop = uvA_crop + output['trans'][:,:2]*self._input_resize[0]
          uv_pred = transform_pts(uv_pred_crop, pose_data.tf_to_crops[b:b+bs].inverse())
          center_pred = torch.cat([uv_pred, torch.ones((len(rot_delta),1), dtype=torch.float, device=device)], dim=-1)
          center_pred = (pose_data.Ks[b:b+bs].inverse()@center_pred.reshape(len(rot_delta),3,1)).reshape(len(rot_delta),3) * z_pred.reshape(len(rot_delta),1)
          trans_delta = center_pred-pose_data.poseA[b:b+bs][...,:3,3]

        else:
          trans_delta = output["trans"]

        if self._rot_rep == 'axis_angle':
          rot_mat_delta = torch.tanh(output["rot"]) * self._rot_normalizer
          rot_mat_delta = _fast_so3_exp_map(rot_mat_delta).permute(0,2,1)
        elif self._rot_rep == '6d':
          rot_mat_delta = rotation_6d_to_matrix(output['rot']).permute(0,2,1)
        else:
          raise RuntimeError

        if self._normalize_xyz:
          trans_delta *= (mesh_diameter * 0.5)

        B_in_cam = egocentric_delta_pose_to_pose(pose_data.poseA[b:b+bs], trans_delta=trans_delta, rot_mat_delta=rot_mat_delta)
        B_in_cams_list.append(B_in_cam)

      B_in_cams = B_in_cams_list[0] if len(B_in_cams_list) == 1 else torch.cat(B_in_cams_list, dim=0)
      B_in_cams = B_in_cams.reshape(N_poses, 4, 4)

    B_in_cams_out = B_in_cams
    self.last_trans_update = trans_delta
    self.last_rot_update = rot_mat_delta

    if get_vis:
      logging.info("get_vis...")
      canvas = []
      padding = 2
      pose_data = make_crop_data_batch(self.cfg.input_resize, torch.as_tensor(ob_centered_in_cams, device='cuda', dtype=torch.float), mesh_centered, rgb, depth, K, crop_ratio=crop_ratio, normal_map=normal_map, xyz_map=xyz_map_tensor, cfg=self.cfg, glctx=glctx, mesh_tensors=mesh_tensors, dataset=self.dataset, mesh_diameter=mesh_diameter)
      for id in range(0, len(B_in_cams)):
        rgbA_vis = (pose_data.rgbAs[id]*255).permute(1,2,0).data.cpu().numpy()
        rgbB_vis = (pose_data.rgbBs[id]*255).permute(1,2,0).data.cpu().numpy()
        row = [rgbA_vis, rgbB_vis]
        H,W = rgbA_vis.shape[:2]
        if pose_data.depthAs is not None:
          depthA = pose_data.depthAs[id].data.cpu().numpy().reshape(H,W)
          depthB = pose_data.depthBs[id].data.cpu().numpy().reshape(H,W)
        elif pose_data.xyz_mapAs is not None:
          depthA = pose_data.xyz_mapAs[id][2].data.cpu().numpy().reshape(H,W)
          depthB = pose_data.xyz_mapBs[id][2].data.cpu().numpy().reshape(H,W)
        zmin = min(depthA.min(), depthB.min())
        zmax = max(depthA.max(), depthB.max())
        depthA_vis = depth_to_vis(depthA, zmin=zmin, zmax=zmax, inverse=False)
        depthB_vis = depth_to_vis(depthB, zmin=zmin, zmax=zmax, inverse=False)
        row += [depthA_vis, depthB_vis]
        if pose_data.normalAs is not None:
          pass
        row = make_grid_image(row, nrow=len(row), padding=padding, pad_value=255)
        row = cv_draw_text(row, text=f'id:{id}', uv_top_left=(10,10), color=(0,255,0), fontScale=0.5)
        canvas.append(row)
      canvas = make_grid_image(canvas, nrow=1, padding=padding, pad_value=255)

      pose_data = make_crop_data_batch(self.cfg.input_resize, B_in_cams, mesh_centered, rgb, depth, K, crop_ratio=crop_ratio, normal_map=normal_map, xyz_map=xyz_map_tensor, cfg=self.cfg, glctx=glctx, mesh_tensors=mesh_tensors, dataset=self.dataset, mesh_diameter=mesh_diameter)
      canvas_refined = []
      for id in range(0, len(B_in_cams)):
        rgbA_vis = (pose_data.rgbAs[id]*255).permute(1,2,0).data.cpu().numpy()
        rgbB_vis = (pose_data.rgbBs[id]*255).permute(1,2,0).data.cpu().numpy()
        row = [rgbA_vis, rgbB_vis]
        H,W = rgbA_vis.shape[:2]
        if pose_data.depthAs is not None:
          depthA = pose_data.depthAs[id].data.cpu().numpy().reshape(H,W)
          depthB = pose_data.depthBs[id].data.cpu().numpy().reshape(H,W)
        elif pose_data.xyz_mapAs is not None:
          depthA = pose_data.xyz_mapAs[id][2].data.cpu().numpy().reshape(H,W)
          depthB = pose_data.xyz_mapBs[id][2].data.cpu().numpy().reshape(H,W)
        zmin = min(depthA.min(), depthB.min())
        zmax = max(depthA.max(), depthB.max())
        depthA_vis = depth_to_vis(depthA, zmin=zmin, zmax=zmax, inverse=False)
        depthB_vis = depth_to_vis(depthB, zmin=zmin, zmax=zmax, inverse=False)
        row += [depthA_vis, depthB_vis]
        row = make_grid_image(row, nrow=len(row), padding=padding, pad_value=255)
        canvas_refined.append(row)

      canvas_refined = make_grid_image(canvas_refined, nrow=1, padding=padding, pad_value=255)
      canvas = make_grid_image([canvas, canvas_refined], nrow=2, padding=padding, pad_value=255)
      torch.cuda.empty_cache()
      return B_in_cams_out, canvas

    return B_in_cams_out, None

