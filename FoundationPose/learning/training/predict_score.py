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
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from tqdm import tqdm
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../../')
from learning.datasets.h5_dataset import *
from learning.models.score_network import *
from learning.datasets.pose_dataset import *
from Utils import *
from datareader import *


def vis_batch_data_scores(pose_data, ids, scores, pad_margin=5):
  assert len(scores)==len(ids)
  canvas = []
  for id in ids:
    rgbA_vis = (pose_data.rgbAs[id]*255).permute(1,2,0).data.cpu().numpy()
    rgbB_vis = (pose_data.rgbBs[id]*255).permute(1,2,0).data.cpu().numpy()
    H,W = rgbA_vis.shape[:2]
    zmin = pose_data.depthAs[id].data.cpu().numpy().reshape(H,W).min()
    zmax = pose_data.depthAs[id].data.cpu().numpy().reshape(H,W).max()
    depthA_vis = depth_to_vis(pose_data.depthAs[id].data.cpu().numpy().reshape(H,W), zmin=zmin, zmax=zmax, inverse=False)
    depthB_vis = depth_to_vis(pose_data.depthBs[id].data.cpu().numpy().reshape(H,W), zmin=zmin, zmax=zmax, inverse=False)
    if pose_data.normalAs is not None:
      pass
    pad = np.ones((rgbA_vis.shape[0],pad_margin,3))*255
    if pose_data.normalAs is not None:
      pass
    else:
      row = np.concatenate([rgbA_vis, pad, depthA_vis, pad, rgbB_vis, pad, depthB_vis], axis=1)
    s = 100/row.shape[0]
    row = cv2.resize(row, fx=s, fy=s, dsize=None)
    row = cv_draw_text(row, text=f'id:{id}, score:{scores[id]:.3f}', uv_top_left=(10,10), color=(0,255,0), fontScale=0.5)
    canvas.append(row)
    pad = np.ones((pad_margin, row.shape[1], 3))*255
    canvas.append(pad)
  canvas = np.concatenate(canvas, axis=0).astype(np.uint8)
  return canvas



@torch.inference_mode()
def make_crop_data_batch(render_size, ob_in_cams, mesh, rgb, depth, K, crop_ratio, normal_map=None, mesh_diameter=None, glctx=None, mesh_tensors=None, dataset:TripletH5Dataset=None, cfg=None, xyz_map=None):
  H,W = depth.shape[:2]
  render_hw = (int(render_size[0]), int(render_size[1]))
  input_resize = tuple(cfg['input_resize'])
  use_normal = bool(cfg['use_normal'])
  method = 'box_3d'
  device = ob_in_cams.device if torch.is_tensor(ob_in_cams) else torch.device('cuda')
  poseAs = ob_in_cams if (torch.is_tensor(ob_in_cams) and ob_in_cams.device == device and ob_in_cams.dtype == torch.float32) else torch.as_tensor(ob_in_cams, dtype=torch.float32, device=device)
  K_t = K if (torch.is_tensor(K) and K.device == device and K.dtype == torch.float32) else torch.as_tensor(K, dtype=torch.float32, device=device)

  tf_to_crops = compute_crop_window_tf_batch(pts=None, H=H, W=W, poses=poseAs, K=K_t, crop_ratio=crop_ratio, out_size=(render_hw[1], render_hw[0]), method=method, mesh_diameter=mesh_diameter)

  B = len(poseAs)
  bs = 512
  bbox2d_ori = bbox2d_from_crop_tf(tf_to_crops, input_resize)

  if B <= bs:
    extra = {}
    rgb_r, depth_r, normal_r = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=poseAs, context='cuda', get_normal=use_normal, glctx=glctx, mesh_tensors=mesh_tensors, output_size=input_resize, bbox2d=bbox2d_ori, use_light=True, extra=extra)
    rgb_rs = rgb_r.permute(0,3,1,2) * 255.0
    depth_rs = depth_r[...,None].permute(0,3,1,2)
    xyz_map_rs = extra['xyz_map'].permute(0,3,1,2)
  else:
    rgb_rs_l = []
    depth_rs_l = []
    xyz_map_rs_l = []
    for b in range(0, B, bs):
      extra = {}
      rgb_r, depth_r, normal_r = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=poseAs[b:b+bs], context='cuda', get_normal=use_normal, glctx=glctx, mesh_tensors=mesh_tensors, output_size=input_resize, bbox2d=bbox2d_ori[b:b+bs], use_light=True, extra=extra)
      rgb_rs_l.append(rgb_r)
      depth_rs_l.append(depth_r[...,None])
      xyz_map_rs_l.append(extra['xyz_map'])
    rgb_rs = torch.cat(rgb_rs_l, dim=0).permute(0,3,1,2) * 255.0
    depth_rs = torch.cat(depth_rs_l, dim=0).permute(0,3,1,2)
    xyz_map_rs = torch.cat(xyz_map_rs_l, dim=0).permute(0,3,1,2)

  rgb_t = rgb if (torch.is_tensor(rgb) and rgb.device == device and rgb.dtype == torch.float32) else torch.as_tensor(rgb, dtype=torch.float32, device=device)
  depth_t = depth if (torch.is_tensor(depth) and depth.device == device and depth.dtype == torch.float32) else torch.as_tensor(depth, dtype=torch.float32, device=device)

  # Compute full-frame xyz_map ONCE on GPU if caller didn't pass it, then crop directly
  # (avoids warping 252 crops back up to full (H,W) -> depth2xyzmap_batch -> back down to 160x160!)
  if xyz_map is None:
    xyz_map_t = depth2xyzmap_batch(depth_t.unsqueeze(0), K_t.unsqueeze(0), zfar=np.inf)[0]
  elif torch.is_tensor(xyz_map):
    xyz_map_t = xyz_map.to(device=device, dtype=torch.float32)
  else:
    xyz_map_t = torch.from_numpy(np.ascontiguousarray(xyz_map)).to(device=device, non_blocking=True).float()

  crop_grid = make_crop_grid_batch(tf_to_crops, (H, W), render_hw)
  rgbBs = F.grid_sample(rgb_t.permute(2,0,1).unsqueeze(0).expand(B,-1,-1,-1), crop_grid, mode='bilinear', padding_mode='zeros', align_corners=False)
  xyz_mapBs = F.grid_sample(xyz_map_t.permute(2,0,1).unsqueeze(0).expand(B,-1,-1,-1), crop_grid, mode='nearest', padding_mode='zeros', align_corners=False)
  depthBs = xyz_mapBs[:, 2:3]

  if tuple(rgb_rs.shape[-2:]) != input_resize:
    rgbAs = F.grid_sample(rgb_rs, crop_grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    depthAs = F.grid_sample(depth_rs, crop_grid, mode='nearest', padding_mode='zeros', align_corners=False)
  else:
    rgbAs = rgb_rs
    depthAs = depth_rs

  if tuple(xyz_map_rs.shape[-2:]) != input_resize:
    xyz_mapAs = F.grid_sample(xyz_map_rs, crop_grid, mode='nearest', padding_mode='zeros', align_corners=False)
  else:
    xyz_mapAs = xyz_map_rs

  normalAs = None
  normalBs = None

  Ks = K_t.reshape(1, 3, 3).expand(B, 3, 3)
  mesh_diameters = torch.full((B,), float(mesh_diameter), dtype=torch.float32, device=device)

  pose_data = BatchPoseData(rgbAs=rgbAs, rgbBs=rgbBs, depthAs=depthAs, depthBs=depthBs, normalAs=normalAs, normalBs=normalBs, poseA=poseAs, xyz_mapAs=xyz_mapAs, xyz_mapBs=xyz_mapBs, tf_to_crops=tf_to_crops, Ks=Ks, mesh_diameters=mesh_diameters)
  pose_data = dataset.transform_batch(pose_data, H_ori=H, W_ori=W, bound=1)

  return pose_data


class ScorePredictor:
  def __init__(self, amp=True):
    self.amp = amp
    self.run_name = "2024-01-11-20-02-45"

    model_name = 'model_best.pth'
    code_dir = os.path.dirname(os.path.realpath(__file__))
    ckpt_dir = f'{code_dir}/../../weights/{self.run_name}/{model_name}'

    self.cfg = OmegaConf.load(f'{code_dir}/../../weights/{self.run_name}/config.yml')

    self.cfg['ckpt_dir'] = ckpt_dir
    self.cfg['enable_amp'] = True

    ########## Defaults, to be backward compatible
    if 'use_normal' not in self.cfg:
      self.cfg['use_normal'] = False
    if 'use_BN' not in self.cfg:
      self.cfg['use_BN'] = False
    if 'zfar' not in self.cfg:
      self.cfg['zfar'] = np.inf
    elif isinstance(self.cfg['zfar'], str) and 'inf' in self.cfg['zfar'].lower():
      self.cfg['zfar'] = np.inf
    if 'c_in' not in self.cfg:
      self.cfg['c_in'] = 4
    if 'normalize_xyz' not in self.cfg:
      self.cfg['normalize_xyz'] = False
    if 'crop_ratio' not in self.cfg or self.cfg['crop_ratio'] is None:
      self.cfg['crop_ratio'] = 1.2

    logging.info(f"self.cfg: \n {OmegaConf.to_yaml(self.cfg)}")

    self.dataset = ScoreMultiPairH5Dataset(cfg=self.cfg, mode='test', h5_file=None, max_num_key=1)
    self.model = ScoreNetMultiPair(cfg=self.cfg, c_in=self.cfg['c_in']).cuda()

    logging.info(f"Using pretrained model from {ckpt_dir}")
    ckpt = torch.load(ckpt_dir)
    if 'model' in ckpt:
      ckpt = ckpt['model']
    self.model.load_state_dict(ckpt)

    self.model.cuda().eval()
    self._cfg_dict = OmegaConf.to_container(self.cfg, resolve=True)
    self._cfg_dict['input_resize'] = tuple(int(v) for v in self._cfg_dict['input_resize'])
    self._input_resize = self._cfg_dict['input_resize']
    self._use_normal = bool(self._cfg_dict['use_normal'])
    self._crop_ratio = float(self._cfg_dict['crop_ratio'])
    self.dataset.cfg = self._cfg_dict
    self._compiled_model = None
    self._compile_attempted = False
    self._score_graph_cache = {}
    self._score_graph_lock = threading.Lock()
    logging.info("init done")

  def _get_infer_model(self):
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
      logging.debug(f"ScorePredictor torch.compile 跳过：{exc}")
    return self.model


  def _model_device(self) -> torch.device:
    try:
      return next(self.model.parameters()).device
    except StopIteration:
      return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

  def clear_runtime_caches(self) -> None:
    with self._score_graph_lock:
      for ent in self._score_graph_cache.values():
        if isinstance(ent, list) and len(ent) >= 6 and ent[5] is not None:
          try:
            ent[5].synchronize()
          except Exception:
            pass
      self._score_graph_cache.clear()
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

  def _forward_score(self, A: torch.Tensor, B: torch.Tensor):
    '''ScoreNet forward with CUDA Graph replay for fixed small batches (2..16: Flip Watchdog / Tier-1 / Gate) and torch.compile for large batches.'''
    L = int(A.shape[0])
    det_flag = bool(torch.are_deterministic_algorithms_enabled()) if hasattr(torch, 'are_deterministic_algorithms_enabled') else False
    if 2 <= L <= 16 and A.is_cuda and not det_flag and not torch.cuda.is_current_stream_capturing():
      cudnn_tf32 = bool(getattr(torch.backends.cudnn, 'allow_tf32', False))
      matmul_tf32 = bool(getattr(getattr(torch.backends.cuda, 'matmul', None), 'allow_tf32', False))
      storage_fp = self._model_storage_fingerprint(self.model)
      key = (
        id(self.model), storage_fp, bool(getattr(self.model, 'training', False)),
        tuple(A.shape), tuple(B.shape), A.dtype, B.dtype, A.device, B.device, bool(self.amp), det_flag,
        bool(torch.backends.cudnn.deterministic), bool(torch.backends.cudnn.benchmark),
        cudnn_tf32, matmul_tf32,
      )
      with self._score_graph_lock:
        entry = self._score_graph_cache.get(key)
        if entry is None:
          try:
            sA = A.contiguous().clone()
            sB = B.contiguous().clone()
            ws = torch.cuda.Stream(device=A.device)
            ws.wait_stream(torch.cuda.current_stream(device=A.device))
            with torch.cuda.stream(ws):
              for _ in range(2):
                with torch.amp.autocast('cuda', enabled=self.amp):
                  _ = self.model(sA, sB, L=L)
            torch.cuda.current_stream(device=A.device).wait_stream(ws)
            if len(self._score_graph_cache) >= 8:
              for ent in self._score_graph_cache.values():
                if isinstance(ent, list) and len(ent) >= 6 and ent[5] is not None:
                  try:
                    ent[5].synchronize()
                  except Exception:
                    pass
              self._score_graph_cache.clear()
            pool = getattr(self, '_graph_pool', None)
            if pool is None:
              pool = torch.cuda.graph_pool_handle()
              self._graph_pool = pool
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
              with torch.amp.autocast('cuda', enabled=self.amp):
                s_out = self.model(sA, sB, L=L)
            ev = torch.cuda.Event()
            entry = [g, sA, sB, s_out, None, ev]
            self._score_graph_cache[key] = entry
          except torch.cuda.OutOfMemoryError as exc_oom:
            logging.warning(f"ScoreNet CUDA Graph 捕获 OOM，清空图缓存并降级普通前向（不永久拉黑）：{exc_oom}")
            for ent in self._score_graph_cache.values():
              if isinstance(ent, list) and len(ent) >= 6 and ent[5] is not None:
                try:
                  ent[5].synchronize()
                except Exception:
                  pass
            self._score_graph_cache.clear()
            self._graph_pool = None
            try:
              torch.cuda.synchronize()
            except Exception:
              pass
            torch.cuda.empty_cache()
            entry = False
          except Exception as exc_g:
            logging.warning(f"ScoreNet CUDA Graph 捕获失败，该形状降级普通前向：{exc_g}")
            entry = False
            self._score_graph_cache[key] = entry
        if entry:
          g, sA, sB, s_out, last_s, ev = entry
          cur_s = torch.cuda.current_stream(device=A.device)
          if last_s is not None and last_s != cur_s:
            cur_s.wait_event(ev)
          sA.copy_(A)
          sB.copy_(B)
          g.replay()
          res = {"score_logit": s_out["score_logit"].float().clone()}
          ev.record(cur_s)
          entry[4] = cur_s
          return res
    model_fn = self._get_infer_model() if A.is_cuda else self.model
    with torch.amp.autocast('cuda', enabled=self.amp):
      return model_fn(A, B, L=L)

  @staticmethod
  def _balanced_chunk_slices(total_n: int, max_bs: int = 256):
    """生成分块区间，当 total_n > max_bs 且 total_n % max_bs == 1 时均衡最后两块以避免退化 L=1 尾块。"""
    if total_n <= max_bs:
      return [(0, total_n)]
    slices = []
    pos = 0
    while pos < total_n:
      rem = total_n - pos
      if rem > max_bs and (rem % max_bs) == 1 and rem <= (max_bs + 1):
        first_len = (rem + 1) // 2
        slices.append((pos, pos + first_len))
        slices.append((pos + first_len, total_n))
        break
      end = min(pos + max_bs, total_n)
      slices.append((pos, end))
      pos = end
    return slices

  @torch.inference_mode()
  def predict(self, rgb, depth, K, ob_in_cams, normal_map=None, get_vis=False, mesh=None, mesh_tensors=None, glctx=None, mesh_diameter=None, xyz_map=None):
    '''
    @rgb: np array (H,W,3)
    '''
    device = self._model_device()
    ob_in_cams = ob_in_cams if (torch.is_tensor(ob_in_cams) and ob_in_cams.device == device and ob_in_cams.dtype == torch.float32) else torch.as_tensor(ob_in_cams, dtype=torch.float32, device=device)
    if len(ob_in_cams) == 0:
      return torch.zeros((0,), dtype=torch.float32, device=device), None

    if not self._use_normal:
      normal_map = None

    if mesh_tensors is None:
      mesh_tensors = make_mesh_tensors(mesh, device=device)

    rgb_t = rgb.to(device=device, dtype=torch.float32) if torch.is_tensor(rgb) else torch.from_numpy(np.ascontiguousarray(rgb)).to(device=device, non_blocking=True).float()
    depth_t = depth.to(device=device, dtype=torch.float32) if torch.is_tensor(depth) else torch.from_numpy(np.ascontiguousarray(depth)).to(device=device, non_blocking=True).float()

    pose_data = make_crop_data_batch(self._input_resize, ob_in_cams, mesh, rgb_t, depth_t, K, crop_ratio=self._crop_ratio, glctx=glctx, mesh_tensors=mesh_tensors, dataset=self.dataset, cfg=self._cfg_dict, mesh_diameter=mesh_diameter, xyz_map=xyz_map)

    def find_best_among_pairs(pose_data:BatchPoseData):
      ids = []
      scores = []
      total_n = int(pose_data.rgbAs.shape[0])
      for b, b_end in self._balanced_chunk_slices(total_n, 256):
        A = torch.cat([pose_data.rgbAs[b:b_end], pose_data.xyz_mapAs[b:b_end]], dim=1)
        B = torch.cat([pose_data.rgbBs[b:b_end], pose_data.xyz_mapBs[b:b_end]], dim=1)
        if pose_data.normalAs is not None:
          A = torch.cat([A, pose_data.normalAs[b:b_end].float()], dim=1)
          B = torch.cat([B, pose_data.normalBs[b:b_end].float()], dim=1)
        output = self._forward_score(A, B)
        scores_cur = output["score_logit"].float().reshape(-1)
        scores_cur = torch.nan_to_num(scores_cur, nan=-1e9, posinf=-1e9, neginf=-1e9)
        ids.append(scores_cur.argmax()+b)
        scores.append(scores_cur)
      ids = torch.stack(ids, dim=0).reshape(-1)
      scores = torch.cat(scores, dim=0).reshape(-1)
      return ids, scores

    pose_data_iter = pose_data
    global_ids = torch.arange(len(ob_in_cams), device=device, dtype=torch.long)
    scores_global = torch.full((len(ob_in_cams),), float('-inf'), dtype=torch.float32, device=device)

    round_idx = 0
    while 1:
      ids, scores = find_best_among_pairs(pose_data_iter)
      if round_idx == 0:
        scores_global[global_ids] = scores
      else:
        # 保证晋级轮次分数严格高于此前全集最大值，彻底杜绝负 logit<-100 反转排序与 C2F Top-K 全零截断
        finite_prev = scores_global[torch.isfinite(scores_global)]
        prev_max = float(finite_prev.max().item()) if finite_prev.numel() > 0 else 0.0
        finite_cur = scores[torch.isfinite(scores)]
        cur_min = float(finite_cur.min().item()) if finite_cur.numel() > 0 else 0.0
        offset = max(100.0, (prev_max - cur_min) + 10.0)
        scores_global[global_ids] = scores + offset
      if len(ids)==1:
        break
      round_idx += 1
      global_ids = global_ids[ids]
      pose_data_iter = pose_data.select_by_indices(global_ids)

    scores = scores_global

    if get_vis:
      ids = scores.argsort(descending=True)
      canvas = vis_batch_data_scores(pose_data, ids=ids, scores=scores)
      return scores, canvas

    return scores, None

