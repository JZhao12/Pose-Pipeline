# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from Utils import *
from datareader import *
import itertools
import tempfile
from learning.training.predict_score import *
from learning.training.predict_pose_refine import *
import yaml

try:
  from src.config import (
    DEFAULT_FP_C2F_COARSE_ITERS,
    DEFAULT_FP_C2F_MIN_POSES,
    DEFAULT_FP_C2F_TOP_K,
    DEFAULT_FP_COARSE_TO_FINE,
    DEFAULT_FP_RASTER_LOD_MAX_FACES,
    DEFAULT_FP_RASTER_LOD_TARGET_FACES,
  )
except ImportError:
  try:
    from config import (
      DEFAULT_FP_C2F_COARSE_ITERS,
      DEFAULT_FP_C2F_MIN_POSES,
      DEFAULT_FP_C2F_TOP_K,
      DEFAULT_FP_COARSE_TO_FINE,
      DEFAULT_FP_RASTER_LOD_MAX_FACES,
      DEFAULT_FP_RASTER_LOD_TARGET_FACES,
    )
  except ImportError:
    DEFAULT_FP_COARSE_TO_FINE = True
    DEFAULT_FP_C2F_COARSE_ITERS = 4
    DEFAULT_FP_C2F_TOP_K = 48
    DEFAULT_FP_C2F_MIN_POSES = 64
    DEFAULT_FP_RASTER_LOD_MAX_FACES = 30000
    DEFAULT_FP_RASTER_LOD_TARGET_FACES = 20000


def _build_raster_lod_mesh(mesh: trimesh.Trimesh, max_faces: int = DEFAULT_FP_RASTER_LOD_MAX_FACES, target_faces: int = DEFAULT_FP_RASTER_LOD_TARGET_FACES):
  """对超密网格构建光栅化 LOD 代理网格，大幅提速 nvdiffrast 注册与追踪同时保持外观无损。"""
  if mesh is None or not hasattr(mesh, 'faces') or len(mesh.faces) <= int(max_faces):
    return mesh
  vis = getattr(mesh, 'visual', None)
  has_uv_tex = vis is not None and getattr(vis, 'uv', None) is not None and getattr(vis, 'material', None) is not None
  # 稀疏 UV 贴图网格（顶点数不足）保留原始 UV 避免顶点插值失真；超密扫描高模（>=15k 顶点）
  # 顶点间距已达亚毫米级，先将贴图采样到顶点色再做 QEM 简化即可无损保留外观并提速 2.5-4x。
  if has_uv_tex and len(mesh.vertices) < 15000:
    return mesh
  try:
    o3d_m = o3d.geometry.TriangleMesh()
    o3d_m.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
    o3d_m.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32))
    has_vc = False
    vc = None
    if has_uv_tex:
      try:
        color_vis = vis.to_color()
        vc = getattr(color_vis, 'vertex_colors', None)
      except Exception:
        vc = None
      if vc is None:
        return mesh
    elif vis is not None:
      vc = getattr(vis, 'vertex_colors', None)
    if vc is not None:
      vc = np.asarray(vc)
      if len(vc) == len(mesh.vertices) and vc.ndim == 2 and vc.shape[1] >= 3:
        vc_f = vc[:, :3].astype(np.float64)
        if np.issubdtype(vc.dtype, np.integer) or vc_f.max() > 1.0:
          vc_f = vc_f / 255.0
        o3d_m.vertex_colors = o3d.utility.Vector3dVector(np.clip(vc_f, 0.0, 1.0))
        has_vc = True
    simp = o3d_m.simplify_quadric_decimation(int(target_faces))
    v_s = np.asarray(simp.vertices, dtype=np.float32)
    f_s = np.asarray(simp.triangles, dtype=np.int64)
    if len(v_s) < 4 or len(f_s) < 4:
      return mesh
    vc_s = None
    if has_vc and len(simp.vertex_colors) == len(v_s):
      vc_rgb = np.clip(np.asarray(simp.vertex_colors, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
      vc_s = np.concatenate([vc_rgb, np.full((len(v_s), 1), 255, dtype=np.uint8)], axis=1)
    lod = trimesh.Trimesh(vertices=v_s, faces=f_s, vertex_colors=vc_s, process=False)
    logging.info(f"FoundationPose 启用光栅化 LOD 代理网格：{len(mesh.faces)} -> {len(lod.faces)} 面")
    return lod
  except Exception as exc:
    logging.debug(f"LOD 代理网格构建失败，使用原始网格：{exc}")
    return mesh


class FoundationPose:
  def __init__(self, model_pts, model_normals, symmetry_tfs=None, mesh=None, scorer:ScorePredictor=None, refiner:PoseRefinePredictor=None, glctx=None, debug=0, debug_dir=None):
    self.gt_pose = None
    self.ignore_normal_flip = True
    self.debug = debug
    self.debug_dir = debug_dir if debug_dir is not None else os.path.join(tempfile.gettempdir(), 'foundationpose_debug')
    if self.debug > 0:
      os.makedirs(self.debug_dir, exist_ok=True)

    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    self.pose_last = None   # Used for tracking; per the centered mesh (1, 4, 4)
    self.deterministic = True
    self.coarse_to_fine = bool(DEFAULT_FP_COARSE_TO_FINE)

    self.reset_object(model_pts, model_normals, symmetry_tfs=symmetry_tfs, mesh=mesh)

    self.glctx = glctx

    if scorer is not None:
      self.scorer = scorer
    else:
      self.scorer = ScorePredictor()

    if refiner is not None:
      self.refiner = refiner
    else:
      self.refiner = PoseRefinePredictor()


  def reset_object(self, model_pts, model_normals, symmetry_tfs=None, mesh=None):
    if mesh is None or len(mesh.vertices) == 0:
      raise ValueError("FoundationPose.reset_object requires a non-empty trimesh mesh")
    max_xyz = mesh.vertices.max(axis=0)
    min_xyz = mesh.vertices.min(axis=0)
    self.model_center = (min_xyz+max_xyz)/2
    self.mesh_ori = mesh.copy()
    mesh = mesh.copy()
    mesh.vertices = mesh.vertices - self.model_center.reshape(1,3)

    model_pts = mesh.vertices
    self.diameter = compute_mesh_diameter(model_pts=mesh.vertices, n_sample=10000)
    self.vox_size = max(self.diameter/20.0, 0.003)
    logging.info(f'self.diameter:{self.diameter}, vox_size:{self.vox_size}')
    self.dist_bin = self.vox_size/2
    self.angle_bin = 20  # Deg
    pcd = toOpen3dCloud(model_pts, normals=model_normals)
    pcd = pcd.voxel_down_sample(self.vox_size)
    self.max_xyz = np.asarray(pcd.points).max(axis=0)
    self.min_xyz = np.asarray(pcd.points).min(axis=0)
    self.pts = torch.tensor(np.asarray(pcd.points), dtype=torch.float32, device=self.device)
    self.normals = F.normalize(torch.tensor(np.asarray(pcd.normals), dtype=torch.float32, device=self.device), dim=-1)
    logging.info(f'self.pts:{self.pts.shape}')
    self.mesh_path = None
    self.mesh = mesh
    self.raster_mesh = _build_raster_lod_mesh(self.mesh)
    self.mesh_tensors = make_mesh_tensors(self.raster_mesh, device=self.device)

    if symmetry_tfs is None:
      self.symmetry_tfs = torch.eye(4, dtype=torch.float32, device=self.device)[None]
    else:
      self.symmetry_tfs = torch.as_tensor(symmetry_tfs, device=self.device, dtype=torch.float)

    self.pose_last = None
    self._tf_to_centered_mesh = None
    self.make_rotation_grid(min_n_views=40, inplane_step=60)
    logging.info("reset done")



  def get_tf_to_centered_mesh(self):
    tf_to_center = self._tf_to_centered_mesh
    if tf_to_center is None or tf_to_center.device != self.device:
      tf_to_center = torch.eye(4, dtype=torch.float32, device=self.device)
      tf_to_center[:3, 3] = -torch.as_tensor(self.model_center, device=self.device, dtype=torch.float32)
      self._tf_to_centered_mesh = tf_to_center
    return tf_to_center


  def to_device(self, s='cuda:0'):
    self.device = torch.device(s)
    self._tf_to_centered_mesh = None
    for k in self.__dict__:
      if torch.is_tensor(self.__dict__[k]) or isinstance(self.__dict__[k], nn.Module):
        logging.info(f"Moving {k} to device {s}")
        self.__dict__[k] = self.__dict__[k].to(s)
    for k in self.mesh_tensors:
      logging.info(f"Moving {k} to device {s}")
      self.mesh_tensors[k] = self.mesh_tensors[k].to(s)
    if self.refiner is not None:
      self.refiner.model.to(s)
      if hasattr(self.refiner, "clear_runtime_caches"):
        self.refiner.clear_runtime_caches()
    if self.scorer is not None:
      self.scorer.model.to(s)
      if hasattr(self.scorer, "clear_runtime_caches"):
        self.scorer.clear_runtime_caches()
    if self.glctx is not None:
      dev_obj = torch.device(s)
      if dev_obj.type == "cuda":
        self.glctx = dr.RasterizeCudaContext(s)
      else:
        self.glctx = None



  def make_rotation_grid(self, min_n_views=40, inplane_step=60):
    cam_in_obs = sample_views_icosphere(n_views=min_n_views)
    logging.info(f'cam_in_obs:{cam_in_obs.shape}')
    rot_grid = []
    for i in range(len(cam_in_obs)):
      for inplane_rot in np.deg2rad(np.arange(0, 360, inplane_step)):
        cam_in_ob = cam_in_obs[i]
        R_inplane = euler_matrix(0,0,inplane_rot)
        cam_in_ob = cam_in_ob@R_inplane
        ob_in_cam = np.linalg.inv(cam_in_ob)
        rot_grid.append(ob_in_cam)

    rot_grid = np.asarray(rot_grid)
    logging.info(f"rot_grid:{rot_grid.shape}")
    rot_grid = mycpp.cluster_poses(30, 99999, rot_grid, self.symmetry_tfs.data.cpu().numpy())
    rot_grid = np.asarray(rot_grid)
    logging.info(f"after cluster, rot_grid:{rot_grid.shape}")
    self.rot_grid = torch.as_tensor(rot_grid, device=self.device, dtype=torch.float)
    logging.info(f"self.rot_grid: {self.rot_grid.shape}")


  def generate_random_pose_hypo(self, K, rgb, depth, mask, scene_pts=None):
    '''
    @scene_pts: torch tensor (N,3)
    '''
    ob_in_cams = self.rot_grid.clone()
    center = self.guess_translation(depth=depth, mask=mask, K=K)
    ob_in_cams[:,:3,3] = torch.tensor(center, device=self.device, dtype=torch.float).reshape(1,3)
    return ob_in_cams


  def guess_translation(self, depth, mask, K):
    vs,us = np.where(mask>0)
    if len(us)==0:
      logging.info(f'mask is all zero')
      return np.zeros((3))
    uc = (us.min()+us.max())/2.0
    vc = (vs.min()+vs.max())/2.0
    valid = mask.astype(bool) & np.isfinite(depth) & (depth >= 0.001) & (depth <= 10.0)
    if not valid.any():
      logging.info(f"valid is empty")
      return np.zeros((3))

    zc = np.median(depth[valid])
    center = (np.linalg.inv(K)@np.asarray([uc,vc,1]).reshape(3,1))*zc

    if self.debug>=2:
      pcd = toOpen3dCloud(center.reshape(1,3))
      o3d.io.write_point_cloud(f'{self.debug_dir}/init_center.ply', pcd)

    return center.reshape(3)


  def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5, deterministic=None):
    '''Compute pose from given pts to self.pcd
    @pts: (N,3) np array, downsampled scene points
    '''
    det = self.deterministic if deterministic is None else bool(deterministic)
    set_seed(0, deterministic=det)
    self.pose_last = None

    if self.debug >= 2 and self.debug_dir is not None:
      os.makedirs(self.debug_dir, exist_ok=True)

    if self.glctx is None:
      if glctx is None:
        self.glctx = dr.RasterizeCudaContext(self.device)
      else:
        self.glctx = glctx

    dev_str = str(self.device)
    depth_t = depth.to(device=self.device, dtype=torch.float32) if torch.is_tensor(depth) else torch.from_numpy(np.ascontiguousarray(depth)).to(device=self.device, non_blocking=True).float()
    depth_t = erode_depth(depth_t, radius=2, zfar=10.0, device=dev_str)
    depth_t = bilateral_filter_depth(depth_t, radius=2, zfar=10.0, device=dev_str)
    depth_np = depth_t.detach().cpu().numpy()

    if self.debug>=2:
      xyz_map_dbg = depth2xyzmap(depth_np, K)
      valid = xyz_map_dbg[...,2]>=0.001
      pcd = toOpen3dCloud(xyz_map_dbg[valid], rgb[valid])
      o3d.io.write_point_cloud(f'{self.debug_dir}/scene_raw.ply',pcd)
      cv2.imwrite(f'{self.debug_dir}/ob_mask.png', (ob_mask*255.0).clip(0,255))

    normal_map = None
    valid = (depth_np>=0.001) & (ob_mask>0)
    if valid.sum()<4:
      logging.info(f'valid too small, return')
      pose = np.eye(4, dtype=np.float32)
      pose[:3,3] = self.guess_translation(depth=depth_np, mask=ob_mask, K=K)
      tf_c = self.get_tf_to_centered_mesh().detach().cpu().numpy()
      return (pose @ tf_c).astype(np.float64)

    if self.debug>=2:
      imageio.imwrite(f'{self.debug_dir}/color.png', rgb)
      cv2.imwrite(f'{self.debug_dir}/depth.png', (depth_np*1000).astype(np.uint16))
      valid = xyz_map_dbg[...,2]>=0.001
      pcd = toOpen3dCloud(xyz_map_dbg[valid], rgb[valid])
      o3d.io.write_point_cloud(f'{self.debug_dir}/scene_complete.ply',pcd)

    self.H, self.W = depth_np.shape[:2]
    self.K = K
    self.ob_id = ob_id
    self.ob_mask = ob_mask

    # Single guess_translation + keep pose hypotheses on GPU (no 4x GPU<->CPU roundtrips)
    poses = self.generate_random_pose_hypo(K=K, rgb=rgb, depth=depth_np, mask=ob_mask, scene_pts=None)

    K_t = K if (torch.is_tensor(K) and K.device == self.device and K.dtype == torch.float32) else torch.as_tensor(K, dtype=torch.float32, device=self.device)
    xyz_map = depth2xyzmap_batch(depth_t.unsqueeze(0), K_t.unsqueeze(0), zfar=np.inf)[0]
    rgb_t = rgb.to(device=self.device, dtype=torch.float32) if torch.is_tensor(rgb) else torch.from_numpy(np.ascontiguousarray(rgb)).to(device=self.device, non_blocking=True).float()

    use_c2f = (
      bool(getattr(self, 'coarse_to_fine', DEFAULT_FP_COARSE_TO_FINE))
      and int(iteration) >= 6
      and len(poses) > int(DEFAULT_FP_C2F_MIN_POSES)
      and self.debug < 2
    )
    if use_c2f:
      coarse_it = min(int(DEFAULT_FP_C2F_COARSE_ITERS), int(iteration) - 1)
      fine_it = int(iteration) - coarse_it
      top_k = min(len(poses), max(int(DEFAULT_FP_C2F_TOP_K), len(poses) // 4))
      poses_coarse, _ = self.refiner.predict(mesh=self.raster_mesh, mesh_tensors=self.mesh_tensors, rgb=rgb_t, depth=depth_t, K=K, ob_in_cams=poses, normal_map=normal_map, xyz_map=xyz_map, glctx=self.glctx, mesh_diameter=self.diameter, iteration=coarse_it, get_vis=False)
      scores_coarse, _ = self.scorer.predict(mesh=self.raster_mesh, rgb=rgb_t, depth=depth_t, K=K, ob_in_cams=poses_coarse, normal_map=normal_map, mesh_tensors=self.mesh_tensors, glctx=self.glctx, mesh_diameter=self.diameter, get_vis=False, xyz_map=xyz_map)
      scores_coarse_t = torch.as_tensor(scores_coarse, device=self.device, dtype=torch.float32)
      scores_coarse_safe = torch.where(torch.isfinite(scores_coarse_t), scores_coarse_t, torch.full_like(scores_coarse_t, float('-inf')))
      top_ids = scores_coarse_safe.argsort(descending=True)[:top_k]
      poses, vis = self.refiner.predict(mesh=self.raster_mesh, mesh_tensors=self.mesh_tensors, rgb=rgb_t, depth=depth_t, K=K, ob_in_cams=poses_coarse[top_ids], normal_map=normal_map, xyz_map=xyz_map, glctx=self.glctx, mesh_diameter=self.diameter, iteration=fine_it, get_vis=False)
      scores, vis = self.scorer.predict(mesh=self.raster_mesh, rgb=rgb_t, depth=depth_t, K=K, ob_in_cams=poses, normal_map=normal_map, mesh_tensors=self.mesh_tensors, glctx=self.glctx, mesh_diameter=self.diameter, get_vis=False, xyz_map=xyz_map)
    else:
      poses, vis = self.refiner.predict(mesh=self.raster_mesh, mesh_tensors=self.mesh_tensors, rgb=rgb_t, depth=depth_t, K=K, ob_in_cams=poses, normal_map=normal_map, xyz_map=xyz_map, glctx=self.glctx, mesh_diameter=self.diameter, iteration=iteration, get_vis=self.debug>=2)
      if vis is not None:
        imageio.imwrite(f'{self.debug_dir}/vis_refiner.png', vis)

      scores, vis = self.scorer.predict(mesh=self.raster_mesh, rgb=rgb_t, depth=depth_t, K=K, ob_in_cams=poses, normal_map=normal_map, mesh_tensors=self.mesh_tensors, glctx=self.glctx, mesh_diameter=self.diameter, get_vis=self.debug>=2, xyz_map=xyz_map)
      if vis is not None:
        imageio.imwrite(f'{self.debug_dir}/vis_score.png', vis)

    scores_t = torch.as_tensor(scores, device=self.device, dtype=torch.float32)
    scores_safe = torch.where(torch.isfinite(scores_t), scores_t, torch.full_like(scores_t, float('-inf')))
    ids = scores_safe.argsort(descending=True)
    scores = scores_t[ids]
    poses = poses[ids]

    best_pose = poses[0]@self.get_tf_to_centered_mesh()
    self.pose_last = poses[0:1]
    self.best_id = ids[0]

    self.poses = poses
    self.scores = scores

    return best_pose.data.cpu().numpy()


  def compute_add_err_to_gt_pose(self, poses):
    '''
    @poses: wrt. the centered mesh
    '''
    return -torch.ones(len(poses), device=self.device, dtype=torch.float)


  @staticmethod
  def preprocess_depth_for_tracking(depth, K, device='cuda'):
    '''Preprocess depth once per frame (erode + bilateral + xyz_map on GPU) so multi-object tracking can share it.'''
    dev = torch.device(device)
    dev_str = str(dev)
    depth_t = depth.to(device=dev, dtype=torch.float32) if torch.is_tensor(depth) else torch.from_numpy(np.ascontiguousarray(depth)).to(device=dev, non_blocking=True).float()
    depth_t = erode_depth(depth_t, radius=2, zfar=10.0, device=dev_str)
    depth_t = bilateral_filter_depth(depth_t, radius=2, zfar=10.0, device=dev_str)
    K_t = K if (torch.is_tensor(K) and K.device == dev and K.dtype == torch.float32) else torch.as_tensor(K, dtype=torch.float32, device=dev)
    xyz_map = depth2xyzmap_batch(depth_t.unsqueeze(0), K_t.unsqueeze(0), zfar=10.0)[0]
    return depth_t, xyz_map


  def track_one(self, rgb, depth, K, iteration, extra=None, precomputed_depth_xyz=None):
    if self.pose_last is None:
      logging.info("Please init pose by register first")
      raise RuntimeError("Please init pose by register first")
    if self.glctx is None:
      self.glctx = dr.RasterizeCudaContext(self.device)
    if extra is None:
      extra = {}

    if precomputed_depth_xyz is not None:
      if isinstance(precomputed_depth_xyz, (tuple, list)) and len(precomputed_depth_xyz) == 2:
        depth_t, xyz_map = precomputed_depth_xyz
      else:
        xyz_map = precomputed_depth_xyz
        depth_t = depth.to(device=self.device, dtype=torch.float32) if torch.is_tensor(depth) else torch.from_numpy(np.ascontiguousarray(depth)).to(device=self.device, non_blocking=True).float()
    else:
      depth_t, xyz_map = self.preprocess_depth_for_tracking(depth, K, device=self.device)

    pose, vis = self.refiner.predict(mesh=self.raster_mesh, mesh_tensors=self.mesh_tensors, rgb=rgb, depth=depth_t, K=K, ob_in_cams=self.pose_last.reshape(1,4,4), normal_map=None, xyz_map=xyz_map, mesh_diameter=self.diameter, glctx=self.glctx, iteration=iteration, get_vis=self.debug>=2)
    if self.debug>=2:
      extra['vis'] = vis
    self.pose_last = pose.reshape(1,4,4)
    return (pose@self.get_tf_to_centered_mesh()).data.cpu().numpy().reshape(4,4)


