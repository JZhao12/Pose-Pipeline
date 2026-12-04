# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import argparse, copy, gc, glob, logging, os, shutil, sys, tempfile, yaml

_code_dir = os.path.dirname(os.path.realpath(__file__))
_fp_dir = os.path.abspath(os.path.join(_code_dir, '..'))
for _p in (_fp_dir, _code_dir):
  if _p not in sys.path:
    sys.path.append(_p)

from bundlesdf.nerf_runner import *
from bundlesdf.tool import *
from datareader import *


def _resolve_cancel_exc_cls(cancel_exc_cls=None):
  if cancel_exc_cls is not None:
    return cancel_exc_cls
  for mod_name in ("model_free.types", "src.model_free.types"):
    mod = sys.modules.get(mod_name)
    if mod is not None and hasattr(mod, "ReconstructionCancelledError"):
      return getattr(mod, "ReconstructionCancelledError")
  try:
    from model_free.types import ReconstructionCancelledError
    return ReconstructionCancelledError
  except Exception:
    return RuntimeError


def _check_cancel(cancel_event=None, cancel_exc_cls=None):
  if cancel_event is not None and cancel_event.is_set():
    exc_cls = _resolve_cancel_exc_cls(cancel_exc_cls)
    raise exc_cls("Neural Object Field reconstruction cancelled")


def _normalize_occ_masks(occ_masks, N, H, W):
  if occ_masks is None:
    return None
  occ_arr = np.array(occ_masks, copy=True)
  if occ_arr.ndim == 4:
    occ_arr = occ_arr[..., 0] if occ_arr.shape[-1] == 1 else occ_arr.any(axis=-1)
  if occ_arr.shape != (N, H, W):
    raise ValueError(f"occ_masks shape {occ_arr.shape} does not match rgbs {(N, H, W)}")
  return (occ_arr > 0).astype(np.uint8)


def _validate_and_normalize_nom_inputs(K, rgbs, depths, masks, cam_in_obs):
  K = np.asarray(K, dtype=np.float32).copy()
  if K.shape == (1, 3, 3):
    K = K[0]
  if K.shape != (3, 3) or not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0:
    raise ValueError(f"Invalid camera intrinsics K: shape={K.shape}, values={K}")

  rgbs_arr = np.array(rgbs, copy=True)
  if rgbs_arr.ndim != 4 or len(rgbs_arr) == 0:
    raise ValueError(f"rgbs must be non-empty (N, H, W, 3), got shape={rgbs_arr.shape}")
  if rgbs_arr.shape[-1] == 4:
    rgbs_arr = rgbs_arr[..., :3]
  if rgbs_arr.shape[-1] != 3:
    raise ValueError(f"rgbs last dim must be 3 or 4, got shape={rgbs_arr.shape}")
  if np.issubdtype(rgbs_arr.dtype, np.floating):
    scale = 255.0 if float(np.nanmax(rgbs_arr)) <= 1.0 + 1e-6 else 1.0
    rgbs_arr = np.clip(rgbs_arr * scale, 0.0, 255.0).astype(np.uint8)
  else:
    rgbs_arr = rgbs_arr.astype(np.uint8, copy=False)

  N, H, W = rgbs_arr.shape[:3]
  depths_arr = np.array(depths, dtype=np.float32, copy=True)
  if depths_arr.ndim == 4 and depths_arr.shape[-1] == 1:
    depths_arr = depths_arr[..., 0]
  if depths_arr.shape != (N, H, W):
    raise ValueError(f"depths shape {depths_arr.shape} does not match rgbs {(N, H, W)}")
  depths_arr = np.where(np.isfinite(depths_arr) & (depths_arr > 0.0), depths_arr, np.float32(0.0))

  masks_arr = np.array(masks, copy=True)
  if masks_arr.ndim == 4:
    masks_arr = masks_arr[..., 0] if masks_arr.shape[-1] == 1 else masks_arr.any(axis=-1)
  if masks_arr.shape != (N, H, W):
    raise ValueError(f"masks shape {masks_arr.shape} does not match rgbs {(N, H, W)}")
  masks_arr = (masks_arr > 0).astype(np.uint8)

  poses_arr = np.array(cam_in_obs, dtype=np.float32, copy=True)
  if poses_arr.shape != (N, 4, 4) or not np.all(np.isfinite(poses_arr)):
    raise ValueError(f"cam_in_obs must be finite ({N}, 4, 4), got shape={poses_arr.shape}")

  return K, rgbs_arr, depths_arr, masks_arr, poses_arr


def _filter_mesh_floaters(mesh):
  if mesh is None or len(mesh.faces) < 20:
    return mesh
  try:
    comps = mesh.split(only_watertight=False)
  except Exception:
    return mesh
  if not comps or len(comps) <= 1:
    return mesh
  comps = sorted(comps, key=lambda c: len(c.faces), reverse=True)
  main = comps[0]
  max_faces = len(main.faces)
  if max_faces == 0:
    return mesh
  main_bmin, main_bmax = main.bounds
  main_diag = max(float(np.linalg.norm(main.extents)), 1e-4)
  prox_thresh = 0.5 * main_diag
  min_keep_faces = max(10, int(0.10 * max_faces))
  kept = [main]
  for comp in comps[1:]:
    if len(comp.faces) < min_keep_faces:
      continue
    c_bmin, c_bmax = comp.bounds
    gap = np.maximum(0.0, np.maximum(c_bmin - main_bmax, main_bmin - c_bmax))
    if float(np.linalg.norm(gap)) <= prox_thresh:
      kept.append(comp)
  filtered = kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)
  if len(filtered.faces) < min(len(mesh.faces), 50):
    return mesh
  return filtered


def run_neural_object_field(
    cfg,
    K,
    rgbs,
    depths,
    masks,
    cam_in_obs,
    debug=0,
    save_dir=None,
    occ_masks=None,
    cancel_event=None,
    cancel_exc_cls=None,
):
  _check_cancel(cancel_event, cancel_exc_cls)
  cfg = copy.deepcopy(cfg)
  K, rgbs, depths, masks, cam_in_obs = _validate_and_normalize_nom_inputs(
      K, rgbs, depths, masks, cam_in_obs
  )
  N, H, W = rgbs.shape[:3]
  occ_masks_arr = _normalize_occ_masks(occ_masks, N, H, W)
  glcam_in_obs = cam_in_obs @ glcam_in_cvcam

  if debug == 0:
    cfg['save_octree_clouds'] = False
    cfg['i_img'] = 0
    cfg['i_weights'] = 0
    cfg['i_mesh'] = 0
    cfg['i_pose'] = 0

  tmp_dir_ctx = None
  if save_dir is None:
    if debug == 0:
      tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="fp_bundlesdf_")
      effective_save_dir = tmp_dir_ctx.name
    else:
      effective_save_dir = os.path.join(tempfile.gettempdir(), "foundationpose_bundlesdf")
      os.makedirs(effective_save_dir, exist_ok=True)
  else:
    effective_save_dir = str(save_dir)
    os.makedirs(effective_save_dir, exist_ok=True)
  cfg['save_dir'] = effective_save_dir

  nerf = None
  # Snapshot global PyTorch determinism / cuDNN / TF32 flags so BundleSDF's internal
  # _safe_set_seed(0) does not permanently overwrite caller fast-inference settings.
  prev_det = (
      bool(torch.are_deterministic_algorithms_enabled())
      if hasattr(torch, "are_deterministic_algorithms_enabled")
      else None
  )
  prev_warn = (
      bool(torch.is_deterministic_algorithms_warn_only_enabled())
      if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
      else False
  )
  prev_cudnn_det = bool(torch.backends.cudnn.deterministic)
  prev_cudnn_bench = bool(torch.backends.cudnn.benchmark)
  prev_cudnn_tf32 = (
      bool(torch.backends.cudnn.allow_tf32)
      if hasattr(torch.backends.cudnn, "allow_tf32")
      else None
  )
  prev_matmul_tf32 = (
      bool(torch.backends.cuda.matmul.allow_tf32)
      if hasattr(torch.backends.cuda, "matmul")
      and hasattr(torch.backends.cuda.matmul, "allow_tf32")
      else None
  )
  try:
    _check_cancel(cancel_event, cancel_exc_cls)
    if debug >= 1:
      for i, rgb in enumerate(rgbs):
        imageio.imwrite(os.path.join(effective_save_dir, f'rgb_{i:07d}.png'), rgb)

    masks_for_bounds = masks
    if occ_masks_arr is not None:
      masks_for_bounds = masks.copy()
      for i in range(N):
        cleaned = masks[i] & (occ_masks_arr[i] == 0)
        if int(cleaned.sum()) >= 16:
          masks_for_bounds[i] = cleaned

    bounds_dir = effective_save_dir if debug >= 1 else None
    sc_factor, translation, pcd_real_scale, pcd_normalized = compute_scene_bounds(
        None,
        glcam_in_obs,
        K,
        use_mask=True,
        base_dir=bounds_dir,
        rgbs=rgbs,
        depths=depths,
        masks=masks_for_bounds,
        eps=cfg['dbscan_eps'],
        min_samples=cfg['dbscan_eps_min_samples'],
    )
    cfg['sc_factor'] = sc_factor
    cfg['translation'] = translation

    _check_cancel(cancel_event, cancel_exc_cls)

    if debug >= 1 and pcd_normalized is not None:
      o3d.io.write_point_cloud(os.path.join(effective_save_dir, 'pcd_normalized.ply'), pcd_normalized)

    rgbs_, depths_, masks_, normal_maps, poses = preprocess_data(
        rgbs,
        depths,
        masks,
        normal_maps=None,
        poses=glcam_in_obs,
        sc_factor=cfg['sc_factor'],
        translation=cfg['translation'],
    )

    _check_cancel(cancel_event, cancel_exc_cls)
    nerf = NerfRunner(
        cfg,
        rgbs_,
        depths_,
        masks_,
        normal_maps=None,
        poses=poses,
        K=K,
        occ_masks=occ_masks_arr,
        build_octree_pcd=pcd_normalized,
    )
    if cancel_event is not None:
      nerf.train(cancel_event=cancel_event, cancel_exc_cls=cancel_exc_cls)
    else:
      nerf.train()

    _check_cancel(cancel_event, cancel_exc_cls)
    mesh = nerf.extract_mesh(isolevel=0, voxel_size=cfg['mesh_resolution'])
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
      logging.warning("extract_mesh returned empty mesh; returning None")
      return None

    _check_cancel(cancel_event, cancel_exc_cls)
    mesh = _filter_mesh_floaters(mesh)
    if cancel_event is not None:
      mesh = nerf.mesh_texture_from_train_images(
          mesh,
          rgbs_raw=rgbs,
          tex_res=1028,
          cancel_event=cancel_event,
          cancel_exc_cls=cancel_exc_cls,
      )
    else:
      mesh = nerf.mesh_texture_from_train_images(mesh, rgbs_raw=rgbs, tex_res=1028)
    _check_cancel(cancel_event, cancel_exc_cls)
    if nerf.models.get('pose_array') is not None:
      optimized_cvcam_in_obs, offset = get_optimized_poses_in_real_world(
          poses, nerf.models['pose_array'], cfg['sc_factor'], cfg['translation']
      )
    else:
      offset = np.eye(4, dtype=np.float32)
    mesh = mesh_to_real_world(
        mesh,
        pose_offset=offset,
        translation=nerf.cfg['translation'],
        sc_factor=nerf.cfg['sc_factor'],
    )
    return mesh
  finally:
    if prev_det is not None and hasattr(torch, "use_deterministic_algorithms"):
      try:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
      except TypeError:
        torch.use_deterministic_algorithms(prev_det)
    torch.backends.cudnn.deterministic = prev_cudnn_det
    torch.backends.cudnn.benchmark = prev_cudnn_bench
    if prev_cudnn_tf32 is not None and hasattr(torch.backends.cudnn, "allow_tf32"):
      torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    if (
        prev_matmul_tf32 is not None
        and hasattr(torch.backends.cuda, "matmul")
        and hasattr(torch.backends.cuda.matmul, "allow_tf32")
    ):
      torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
    if nerf is not None:
      del nerf
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()
    if tmp_dir_ctx is not None:
      tmp_dir_ctx.cleanup()


def run_one_ob(base_dir, cfg, use_refined_mask=False):
  save_dir = os.path.join(base_dir, 'nerf')
  shutil.rmtree(save_dir, ignore_errors=True)
  os.makedirs(save_dir, exist_ok=True)
  select_frames_path = os.path.join(base_dir, 'select_frames.yml')
  if os.path.isfile(select_frames_path):
    with open(select_frames_path, 'r') as ff:
      _ = yaml.safe_load(ff)

  color_files = sorted(glob.glob(os.path.join(base_dir, 'rgb', '*.png')))
  if not color_files:
    raise FileNotFoundError(f"run_one_ob: no RGB frames found under {os.path.join(base_dir, 'rgb')}")

  k_path = os.path.join(base_dir, 'K.txt')
  if not os.path.isfile(k_path):
    k_path = os.path.join(base_dir, 'cam_K.txt')
  K = np.loadtxt(k_path).reshape(3, 3)

  depth_scale_path = os.path.join(base_dir, 'depth_scale.txt')
  depth_scale = float(np.loadtxt(depth_scale_path)) if os.path.isfile(depth_scale_path) else 1e-3

  depth_dir = os.path.join(base_dir, 'depth_enhanced')
  if not os.path.isdir(depth_dir):
    depth_dir = os.path.join(base_dir, 'depth')

  if use_refined_mask and os.path.isdir(os.path.join(base_dir, 'mask_refined')):
    mask_dir = os.path.join(base_dir, 'mask_refined')
  elif os.path.isdir(os.path.join(base_dir, 'mask')):
    mask_dir = os.path.join(base_dir, 'mask')
  else:
    mask_dir = os.path.join(base_dir, 'masks')

  pose_dir = os.path.join(base_dir, 'cam_in_ob')

  rgbs = []
  depths = []
  masks = []
  cam_in_obs = []
  for color_file in color_files:
    fname = os.path.basename(color_file)
    stem = os.path.splitext(fname)[0]
    rgb = imageio.v2.imread(color_file) if hasattr(imageio, 'v2') else imageio.imread(color_file)
    depth_raw = cv2.imread(os.path.join(depth_dir, fname), -1)
    if depth_raw is None:
      raise FileNotFoundError(f"run_one_ob: missing depth frame {os.path.join(depth_dir, fname)}")
    depth = depth_raw.astype(np.float32) * depth_scale
    mask = cv2.imread(os.path.join(mask_dir, fname), -1)
    if mask is None:
      raise FileNotFoundError(f"run_one_ob: missing mask frame {os.path.join(mask_dir, fname)}")
    cam_in_ob = np.loadtxt(os.path.join(pose_dir, f'{stem}.txt')).reshape(4, 4)
    rgbs.append(rgb)
    depths.append(depth)
    masks.append(mask)
    cam_in_obs.append(cam_in_ob)

  mesh = run_neural_object_field(cfg, K, rgbs, depths, masks, cam_in_obs, save_dir=save_dir, debug=0)
  return mesh


def run_ycbv():
  if not args.ref_view_dir or not os.path.isdir(args.ref_view_dir):
    raise ValueError(f"Invalid --ref_view_dir (or FOUNDATIONPOSE_REF_VIEW_DIR): {args.ref_view_dir!r}")
  ob_ids = np.arange(1,22)
  code_dir = os.path.dirname(os.path.realpath(__file__))
  with open(f'{code_dir}/config_ycbv.yml','r') as ff:
    cfg = yaml.safe_load(ff)

  for ob_id in ob_ids:
    base_dir = os.path.join(args.ref_view_dir, f'ob_{ob_id:07d}')
    mesh = run_one_ob(base_dir=base_dir, cfg=cfg)
    if mesh is None:
      logging.warning(f"run_ycbv: skipping export for {base_dir} (empty mesh)")
      continue
    out_file = os.path.join(base_dir, 'model', 'model.obj')
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    mesh.export(out_file)


def run_linemod():
  if not args.ref_view_dir or not os.path.isdir(args.ref_view_dir):
    raise ValueError(f"Invalid --ref_view_dir (or FOUNDATIONPOSE_REF_VIEW_DIR): {args.ref_view_dir!r}")
  ob_ids = np.setdiff1d(np.arange(1,16), np.array([7,3])).tolist()
  code_dir = os.path.dirname(os.path.realpath(__file__))
  with open(f'{code_dir}/config_linemod.yml','r') as ff:
    cfg = yaml.safe_load(ff)
  for ob_id in ob_ids:
    base_dir = os.path.join(args.ref_view_dir, f'ob_{ob_id:07d}')
    mesh = run_one_ob(base_dir=base_dir, cfg=cfg, use_refined_mask=True)
    if mesh is None:
      logging.warning(f"run_linemod: skipping export for {base_dir} (empty mesh)")
      continue
    out_file = os.path.join(base_dir, 'model', 'model.obj')
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    mesh.export(out_file)
    logging.info(f"saved to {out_file}")


if __name__=="__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument('--ref_view_dir', type=str, default=os.environ.get('FOUNDATIONPOSE_REF_VIEW_DIR', ''))
  parser.add_argument('--dataset', type=str, default='ycbv', help='one of [ycbv/linemod]')
  args = parser.parse_args()

  if args.dataset=='ycbv':
    run_ycbv()
  else:
    run_linemod()
