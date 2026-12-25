import torch
import torchvision.transforms as T
from tqdm import tqdm
import numpy as np
from PIL import Image
import logging
import os
import os.path as osp
from torchvision.utils import make_grid, save_image
import pytorch_lightning as pl
from src.utils.inout import save_json, load_json, save_json_bop23
from src.model.utils import BatchedData, Detections, convert_npz_to_json
from hydra.utils import instantiate
import time
import glob
from functools import partial
import multiprocessing


class CNOS(pl.LightningModule):
    def __init__(
        self,
        segmentor_model,
        descriptor_model,
        onboarding_config,
        matching_config,
        post_processing_config,
        save_mask,
        **kwargs,
    ):
        # define the network
        super().__init__()
        self.segmentor_model = segmentor_model
        self.descriptor_model = descriptor_model

        self.onboarding_config = onboarding_config
        self.matching_config = matching_config
        self.post_processing_config = post_processing_config
        self.save_mask = save_mask

        self.inv_rgb_transform = T.Compose(
            [
                T.Normalize(
                    mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
                    std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
                ),
            ]
        )
        logging.info(f"Init CNOS done!")

    def _expected_descriptor_meta(self):
        backbone_name = str(
            getattr(self.descriptor_model, "model_name", type(self.descriptor_model).__name__)
        )
        expected_dim = None
        inner_model = getattr(self.descriptor_model, "model", None)
        if inner_model is not None:
            for attr in ("embed_dim", "num_features"):
                val = getattr(inner_model, attr, None)
                if isinstance(val, int) and val > 0:
                    expected_dim = val
                    break
        return {
            "schema_version": 2,
            "backbone": backbone_name,
            "num_objects": int(len(self.ref_dataset)),
            "rendering_type": str(getattr(self.onboarding_config, "rendering_type", "")),
            "embed_dim": expected_dim,
        }

    def set_reference_objects(self):

        logging.info("Initializing reference objects ...")

        start_time = time.time()
        self.ref_data = {"descriptors": BatchedData(None)}
        descriptors_path = osp.join(self.ref_dataset.template_dir, "descriptors.pth")
        if self.onboarding_config.rendering_type == "pbr":
            descriptors_path = descriptors_path.replace(".pth", "_pbr.pth")
        expected_meta = self._expected_descriptor_meta()
        loaded_desc = None
        if (
            os.path.exists(descriptors_path)
            and not self.onboarding_config.reset_descriptors
        ):
            try:
                payload = torch.load(
                    descriptors_path, map_location=self.device, weights_only=True
                )
                if isinstance(payload, dict) and "descriptors" in payload and "meta" in payload:
                    meta = payload.get("meta") or {}
                    cand = payload["descriptors"]
                    meta_ok = (
                        meta.get("backbone") == expected_meta["backbone"]
                        and meta.get("num_objects") == expected_meta["num_objects"]
                        and meta.get("rendering_type") == expected_meta["rendering_type"]
                        and (
                            expected_meta["embed_dim"] is None
                            or (torch.is_tensor(cand) and cand.shape[-1] == expected_meta["embed_dim"])
                        )
                    )
                    if meta_ok and torch.is_tensor(cand):
                        loaded_desc = cand.to(self.device)
                    else:
                        logging.warning(
                            "descriptors.pth 元数据与当前骨干/模板不匹配（cached=%s vs expected=%s），将重新提取",
                            meta,
                            expected_meta,
                        )
                elif torch.is_tensor(payload):
                    dim_ok = (
                        expected_meta["embed_dim"] is None
                        or payload.shape[-1] == expected_meta["embed_dim"]
                    )
                    obj_ok = payload.shape[0] == expected_meta["num_objects"]
                    if dim_ok and obj_ok:
                        logging.warning(
                            "检测到旧版无元数据 descriptors.pth（shape=%s），建议核验骨干一致性；如无异常将暂用",
                            tuple(payload.shape),
                        )
                        loaded_desc = payload.to(self.device)
                    else:
                        logging.warning(
                            "旧版 descriptors.pth 维度/物体数不匹配（shape=%s vs expected=%s），将自动重算",
                            tuple(payload.shape),
                            expected_meta,
                        )
            except Exception as exc:
                logging.warning(f"加载 descriptors.pth 失败，将重新计算：{exc}")

        if loaded_desc is not None:
            self.ref_data["descriptors"] = loaded_desc
        else:
            for idx in tqdm(
                range(len(self.ref_dataset)),
                desc="Computing descriptors ...",
            ):
                ref_imgs = self.ref_dataset[idx]["templates"].to(self.device)
                ref_feats = self.descriptor_model.compute_features(
                    ref_imgs, token_name="x_norm_clstoken"
                )
                self.ref_data["descriptors"].append(ref_feats)

            self.ref_data["descriptors"].stack()  # N_objects x descriptor_size
            self.ref_data["descriptors"] = self.ref_data["descriptors"].data

            save_meta = dict(expected_meta)
            save_meta["embed_dim"] = int(self.ref_data["descriptors"].shape[-1])
            torch.save(
                {"descriptors": self.ref_data["descriptors"].detach().cpu(), "meta": save_meta},
                descriptors_path,
            )

        end_time = time.time()
        logging.info(
            f"Runtime: {end_time-start_time:.02f}s, Descriptors shape: {self.ref_data['descriptors'].shape}"
        )

    def move_to_device(self):
        self.descriptor_model.model = self.descriptor_model.model.to(self.device).eval()
        self.descriptor_model.model.device = self.device
        # if there is predictor in the model, move it to device
        if hasattr(self.segmentor_model, "predictor"):
            self.segmentor_model.predictor.model = (
                self.segmentor_model.predictor.model.to(self.device).eval()
            )
        else:
            self.segmentor_model.model.setup_model(device=self.device, verbose=True)
            self.segmentor_model.current_device = self.device
        logging.info(f"Moving models to {self.device} done!")

    def find_matched_proposals(self, proposal_decriptors):
        if len(proposal_decriptors) == 0:
            device = proposal_decriptors.device
            n_obj = self.ref_data["descriptors"].shape[0]
            return (
                torch.zeros((0,), dtype=torch.long, device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
                torch.zeros((0,), dtype=torch.float32, device=device),
                torch.zeros((0, n_obj), dtype=torch.float32, device=device),
            )
        # compute matching scores for each proposals
        scores = self.matching_config.metric(
            proposal_decriptors, self.ref_data["descriptors"]
        )  # N_proposals x N_objects x N_templates
        if self.matching_config.aggregation_function == "mean":
            score_per_proposal_and_object = (
                torch.sum(scores, dim=-1) / scores.shape[-1]
            )  # N_proposals x N_objects
        elif self.matching_config.aggregation_function == "median":
            score_per_proposal_and_object = torch.median(scores, dim=-1)[0]
        elif self.matching_config.aggregation_function == "max":
            score_per_proposal_and_object = torch.max(scores, dim=-1)[0]
        elif self.matching_config.aggregation_function == "avg_5":
            k_tpl = min(5, scores.shape[-1])
            score_per_proposal_and_object = torch.topk(scores, k=k_tpl, dim=-1)[0]
            score_per_proposal_and_object = torch.mean(
                score_per_proposal_and_object, dim=-1
            )
        else:
            raise NotImplementedError

        # assign each proposal to the object with highest scores
        score_per_proposal, assigned_idx_object = torch.max(
            score_per_proposal_and_object, dim=-1
        )  # N_query

        idx_selected_proposals = torch.arange(
            len(score_per_proposal), device=score_per_proposal.device
        )[score_per_proposal > self.matching_config.confidence_thresh]
        # for bop challenge, we only keep top 100 instances
        if len(idx_selected_proposals) > self.matching_config.max_num_instances:
            logging.info(f"Selecting top {self.matching_config.max_num_instances} instances ...")
            _, idx = torch.topk(
                score_per_proposal[idx_selected_proposals], k=self.matching_config.max_num_instances
            )
            idx_selected_proposals = idx_selected_proposals[idx]
        pred_idx_objects = assigned_idx_object[idx_selected_proposals]
        pred_scores = score_per_proposal[idx_selected_proposals]
        pred_score_distribution = score_per_proposal_and_object[idx_selected_proposals]
        return idx_selected_proposals, pred_idx_objects, pred_scores, pred_score_distribution

    def test_step(self, batch, idx):
        if idx == 0:
            self.move_to_device()
            self.set_reference_objects()
        assert batch["image"].shape[0] == 1, "Batch size must be 1"

        image_np = (
            self.inv_rgb_transform(batch["image"][0])
            .cpu()
            .numpy()
            .transpose(1, 2, 0)
        )
        image_np = np.uint8(image_np.clip(0, 1) * 255)

        # run propoals
        proposal_stage_start_time = time.time()
        proposals = self.segmentor_model.generate_masks(image_np)

        # init detections with masks and boxes
        detections = Detections(proposals)
        detections.remove_very_small_detections(
            config=self.post_processing_config.mask_post_processing
        )
        # compute descriptors
        query_decriptors = self.descriptor_model(image_np, detections)
        proposal_stage_end_time = time.time()

        # matching descriptors
        matching_stage_start_time = time.time()
        (
            idx_selected_proposals,
            pred_idx_objects,
            pred_scores,
            pred_score_distribution,
        ) = self.find_matched_proposals(query_decriptors)

        # update detections
        detections.filter(idx_selected_proposals)
        detections.add_attribute("scores", pred_scores)
        detections.add_attribute("score_distribution", pred_score_distribution)
        detections.add_attribute("object_ids", pred_idx_objects)
        detections.apply_nms_per_object_id(
            nms_thresh=self.post_processing_config.nms_thresh
        )
        matching_stage_end_time = time.time()

        runtime = (
            proposal_stage_end_time
            - proposal_stage_start_time
            + matching_stage_end_time
            - matching_stage_start_time
        )
        detections.to_numpy()

        scene_id = batch["scene_id"][0]
        frame_id = batch["frame_id"][0]

        # save detections to file
        save_path = osp.join(
            self.log_dir,
            f"detection_ism/{self.dataset_name}_{int(scene_id):06d}_{int(frame_id):06d}",
        )
        os.makedirs(osp.dirname(save_path), exist_ok=True)
        results = detections.save_to_file(
            scene_id=int(scene_id),
            frame_id=int(frame_id),
            runtime=runtime,
            file_path=save_path,
            dataset_name=self.dataset_name,
            return_results=True,
            save_mask=self.save_mask,
            save_score_distribution=True,
        )

        return 0
