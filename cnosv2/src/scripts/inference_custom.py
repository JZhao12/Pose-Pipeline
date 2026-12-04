import os, sys
import numpy as np
import shutil
from tqdm import tqdm
import time
import torch
from PIL import Image
import logging
import os, sys
import os.path as osp
from hydra import initialize, compose
# set level logging
logging.basicConfig(level=logging.INFO)
import logging
import numpy as np
from hydra.utils import instantiate
import argparse
import glob
from src.utils.bbox_utils import CropResizePad
from omegaconf import DictConfig, OmegaConf
from torchvision.utils import save_image
import torchvision.transforms as T
from src.model.utils import Detections, convert_npz_to_json
from src.model.loss import Similarity
from src.utils.inout import save_json_bop23
import cv2
import distinctipy
from skimage.feature import canny
from skimage.morphology import binary_dilation
from segment_anything.utils.amg import rle_to_mask
inv_rgb_transform = T.Compose(
        [
            T.Normalize(
                mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
                std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
            ),
        ]
    )

def visualize(rgb, detections, save_path=None):
    """detections: 按分数降序的 dict 列表。返回 (原图|叠加图 拼接, 最高分检测的 0/255 mask)。"""
    img = rgb.copy()
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    colors = distinctipy.get_colors(max(len(detections), 1))
    alpha = 0.33

    best_mask = None
    for mask_idx, det in enumerate(detections):
        mask = rle_to_mask(det["segmentation"]).astype(bool)
        if best_mask is None:
            best_mask = mask
        edge = canny(mask)
        edge = binary_dilation(edge, np.ones((2, 2)))
        temp_id = max(0, min(det["category_id"] - 1, len(colors) - 1))
        r = int(255*colors[temp_id][0]); g = int(255*colors[temp_id][1]); b = int(255*colors[temp_id][2])
        img[mask, 0] = alpha*r + (1 - alpha)*img[mask, 0]
        img[mask, 1] = alpha*g + (1 - alpha)*img[mask, 1]
        img[mask, 2] = alpha*b + (1 - alpha)*img[mask, 2]
        img[edge, :] = 255

    prediction = Image.fromarray(np.uint8(img))
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        prediction.save(save_path)
    mask_pil = Image.fromarray((best_mask.astype(np.uint8) * 255), mode="L")

    concat = Image.new('RGB', (rgb.size[0] + prediction.size[0], rgb.size[1]))
    concat.paste(rgb, (0, 0))
    concat.paste(prediction, (rgb.size[0], 0))
    return concat, mask_pil
        
def run_inference(template_dir, rgb_path, mask_path, num_max_dets, conf_threshold, stability_score_thresh):
    if int(num_max_dets) < 1:
        raise ValueError(f"num_max_dets 必须 >= 1，收到 {num_max_dets}")
    with initialize(version_base=None, config_path="../../configs"):
        cfg = compose(config_name='run_inference.yaml')
    cfg_segmentor = cfg.model.segmentor_model
    if "fast_sam" in cfg_segmentor._target_:
        logging.info("Using FastSAM, ignore stability_score_thresh!")
    else:
        cfg.model.segmentor_model.stability_score_thresh = stability_score_thresh
    metric = Similarity()
    logging.info("Initializing model")
    model = instantiate(cfg.model)
    
    desc = model.descriptor_model
    print("\n[Descriptor Debug]")
    print("descriptor class:", desc.__class__)
    print("configured model_name:", getattr(desc, "model_name", None))
    print("token_name:", getattr(desc, "token_name", None))
    print("patch_size:", getattr(desc, "patch_size", None))
    print("hub model type:", type(desc.model))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.descriptor_model = model.descriptor_model.to(device).eval()
    model.descriptor_model.model = model.descriptor_model.model.to(device).eval()
    model.descriptor_model.model.device = device
    # if there is predictor in the model, move it to device
    if hasattr(model.segmentor_model, "predictor"):
        model.segmentor_model.predictor.model = (
            model.segmentor_model.predictor.model.to(device).eval()
        )
    else:
        model.segmentor_model.model.setup_model(device=device, verbose=True)
    logging.info(f"Moving models to {device} done!")
        
    
    logging.info("Initializing template")
    template_paths = sorted(glob.glob(f"{template_dir}/*.png"))
    if not template_paths:
        raise FileNotFoundError(f"{template_dir} 下没有模板 png，请先运行 src/scripts/render_pipeline.sh <物体名>")
    boxes, templates, masks_list = [], [], []
    for path in template_paths:
        image = Image.open(path)
        bbox = image.getbbox()
        if bbox is None:
            logging.warning(f"模板 {path} 是空图，跳过")
            continue
        boxes.append(bbox)
        if image.mode in ("RGBA", "LA"):
            rgba = np.array(image.convert("RGBA"), dtype=np.float32)
            alpha_ch = rgba[..., 3] / 255.0
            rgb_np = rgba[..., :3] / 255.0
        else:
            rgb_np = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
            alpha_ch = (rgb_np.max(axis=-1) > 1e-4).astype(np.float32)
        templates.append(torch.from_numpy(rgb_np).float())
        masks_list.append(torch.from_numpy(alpha_ch).float())
    if not templates:
        raise RuntimeError(f"{template_dir} 下所有模板都是空图，渲染可能失败")
    templates = torch.stack(templates).permute(0, 3, 1, 2)
    masks_t = torch.stack(masks_list)
    boxes = torch.tensor(np.array(boxes))

    # 与查询分支严格一致：先做 ImageNet 归一化，再用 alpha mask 屏蔽背景并按 0.0 补边（消除 ~2σ 域差）
    imagenet_norm = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    templates_norm_full = imagenet_norm(templates)

    processing_config = OmegaConf.create(
        {
            "image_size": 224,
        }
    )
    proposal_processor = CropResizePad(processing_config.image_size)
    templates_norm = proposal_processor(images=templates_norm_full, boxes=boxes, masks=masks_t).to(device)
    os.makedirs(f"{template_dir}/cnos_results", exist_ok=True)
    save_image(proposal_processor(images=templates, boxes=boxes, masks=masks_t), f"{template_dir}/cnos_results/templates.png", nrow=7)
    ref_feats = model.descriptor_model.compute_features(
                    templates_norm, token_name="x_norm_clstoken"
                )
    logging.info(f"Ref feats: {ref_feats.shape}")
    
    # run inference
    rgb = Image.open(rgb_path).convert("RGB")
    detections = model.segmentor_model.generate_masks(np.array(rgb))
    detections = Detections(detections)
    if len(detections) == 0:
        raise RuntimeError(
            f"分割器未在 {rgb_path} 生成任何有效提案；尝试降低 --stability_score_thresh"
        )
    decriptors = model.descriptor_model.forward(np.array(rgb), detections)
    
    # get scores per proposal
    scores = metric(decriptors[:, None, :], ref_feats[None, :, :])
    k_tpl = min(5, ref_feats.shape[0])
    score_per_detection = torch.topk(scores, k=k_tpl, dim=-1)[0]
    score_per_detection = torch.mean(
        score_per_detection, dim=-1
    )
    
    # get top-k detections
    k_det = min(int(num_max_dets), len(score_per_detection))
    scores, index = torch.topk(score_per_detection, k=k_det, dim=-1)
    detections.filter(index)
    
    # 先挂载 scores 与 object_ids 再按阈值过滤，避免字段长度错位
    detections.add_attribute("scores", scores)
    detections.add_attribute("object_ids", torch.zeros_like(scores, dtype=torch.long))
    detections.filter(scores > conf_threshold)
        
    detections.to_numpy()
    save_path = f"{template_dir}/cnos_results/detection"
    detections.save_to_file(0, 0, 0, save_path, "custom", return_results=False)
    detections, _ = convert_npz_to_json(idx=0, list_npz_paths=[save_path+".npz"])
    if len(detections) == 0:
        raise RuntimeError(
            f"没有分数高于 conf_threshold={conf_threshold} 的检测，无法生成 mask；"
            f"尝试降低 --conf_threshold 或 --stability_score_thresh")
    detections = sorted(detections, key=lambda d: d["score"], reverse=True)
    save_json_bop23(save_path+".json", detections)
    vis_img, mask_img = visualize(rgb, detections, save_path=f"{template_dir}/cnos_results/overlay.png")
    vis_img.save(f"{template_dir}/cnos_results/vis.png")

    os.makedirs(os.path.dirname(os.path.abspath(mask_path)), exist_ok=True)
    mask_img.save(mask_path)
    logging.info(f"mask 已保存到 {mask_path}（{len(detections)} 个检测，取最高分）")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_dir", required=True, help="Path to root directory of the template")
    parser.add_argument("--rgb_path", required=True, help="Path to RGB image")
    parser.add_argument("--mask_path", required=True, help="Path to write the 0/255 mask PNG of the best detection")
    parser.add_argument("--num_max_dets", default=1, type=int, help="Number of max detections")
    parser.add_argument("--conf_threshold", "--confg_threshold", dest="conf_threshold", default=0.5, type=float, help="Confidence threshold")
    parser.add_argument("--stability_score_thresh", default=0.97, type=float, help="stability_score_thresh of SAM")
    args = parser.parse_args()

    os.makedirs(f"{args.template_dir}/cnos_results", exist_ok=True)
    run_inference(args.template_dir, args.rgb_path, args.mask_path, num_max_dets=args.num_max_dets, conf_threshold=args.conf_threshold, stability_score_thresh=args.stability_score_thresh)
