"""Cutie._parse_output 的测试（不实例化 Cutie，不需要 GPU）。"""
import types

import numpy as np
import pytest

pytest.importorskip("torchvision")  # VOT 顶部会 import torchvision

from VOT import Cutie  # noqa: E402
from utils.pose_utils import LOST_BBOX  # noqa: E402


def _parse(mask):
    # _parse_output 只用到 self.erosion_size，用 SimpleNamespace 充当 self
    return Cutie._parse_output(types.SimpleNamespace(erosion_size=5), mask)


def test_empty_mask_returns_lost_bbox():
    bbox = _parse(np.zeros((100, 100), dtype=np.uint8))
    assert bbox == LOST_BBOX


def test_bbox_after_erosion_is_inclusive_python_ints():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:60, 30:80] = 1
    bbox = _parse(mask)
    # 腐蚀 5x5 后行 22..57、列 32..77，宽高含端点：w = 77-32+1 = 46，h = 57-22+1 = 36
    assert bbox == [32, 22, 46, 36]
    assert all(type(v) is int for v in bbox)


def test_threshold_prob_returns_copy_and_boosts_background():
    import torch
    from VOT import Cutie
    prob = torch.tensor([[[0.45, 0.60]], [[0.55, 0.40]]])     # [bg, obj1] × 1×2
    out = Cutie._threshold_prob(prob, 0.1)
    assert out is not prob and out.data_ptr() != prob.data_ptr()
    assert torch.equal(prob, torch.tensor([[[0.45, 0.60]], [[0.55, 0.40]]]))   # 输入未被修改
    assert torch.allclose(out[0], prob[0] + 0.1) and torch.equal(out[1], prob[1])
    assert torch.argmax(prob, dim=0).tolist() == [[1, 0]]
    assert torch.argmax(out, dim=0).tolist() == [[0, 0]]                       # 0.55 < 0.45+0.1 → 判为背景


def test_small_mask_falls_back_when_eroded_away():
    """小于 5x5 腐蚀核的小目标前景不应被误判为 LOST_BBOX。"""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:43, 50:53] = 1
    bbox = _parse(mask)
    assert bbox == [50, 40, 3, 3]


def test_validate_frame_rejects_bad_inputs():
    Cutie._validate_frame(np.zeros((16, 16, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        Cutie._validate_frame(np.zeros((16, 16), dtype=np.uint8))
    with pytest.raises(ValueError):
        Cutie._validate_frame(np.zeros((16, 16, 3), dtype=np.float32))


def test_track_with_mask_delegates_and_writes_vis(tmp_path):
    import torch

    cutie = Cutie.__new__(Cutie)
    cutie.cutie_seg_threshold = 0.1
    cutie.erosion_size = 5
    cutie.cutie = torch.nn.Linear(1, 1)

    probs = torch.zeros((2, 32, 32), dtype=torch.float32)
    probs[0] = 0.2
    probs[1, 8:24, 6:26] = 0.9

    class _FakeProc:
        def step(self, frame_t):
            return probs

        def output_prob_to_mask(self, prob):
            return torch.argmax(prob, dim=0)

    cutie.cutie_processor = _FakeProc()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    mask_vis = str(tmp_path / "mask.png")
    bbox_vis = str(tmp_path / "bbox.png")
    bbox, fg_mask = cutie.track_with_mask(
        frame, mask_visualization_path=mask_vis, bbox_visualization_path=bbox_vis
    )
    assert fg_mask.dtype == np.uint8 and fg_mask.shape == (32, 32)
    assert int(fg_mask.sum()) == 16 * 20
    assert bbox == cutie._parse_output(fg_mask)
    assert cutie.track(frame) == bbox
    assert (tmp_path / "mask.png").is_file() and (tmp_path / "bbox.png").is_file()


def test_reinitialize_object_slices_last_mask_and_clears_obj_v():
    import torch

    cutie = Cutie.__new__(Cutie)
    cutie.cutie = torch.nn.Linear(1, 1)

    obj1 = types.SimpleNamespace(id=1)
    obj2 = types.SimpleNamespace(id=2)

    class _FakeObjMgr:
        def __init__(self):
            self.obj_id_to_obj = {1: obj1, 2: obj2}
            self.tmp_id_to_obj = {1: obj1, 2: obj2}

    class _FakeMem:
        def __init__(self):
            self.obj_v = {1: torch.ones(4), 2: torch.full((4,), 2.0)}

    class _FakeProc:
        def __init__(self):
            self.object_manager = _FakeObjMgr()
            self.memory = _FakeMem()
            # (1, 2, 16, 16): channel 0 = 10.0 (obj1), channel 1 = 20.0 (obj2)
            ch0 = torch.full((1, 1, 16, 16), 10.0)
            ch1 = torch.full((1, 1, 16, 16), 20.0)
            self.last_mask = torch.cat([ch0, ch1], dim=1)
            self.deleted = []
            self.step_calls = []

        def delete_objects(self, objs):
            self.deleted.append(list(objs))
            for oid in objs:
                self.object_manager.obj_id_to_obj.pop(oid, None)
            self.object_manager.tmp_id_to_obj = {1: obj2}

        def step(self, frame_t, mask_t, objects=None):
            # Capture last_mask right as step() receives it after slicing + delete_objects
            self.step_calls.append({
                "objects": list(objects),
                "last_mask": None if self.last_mask is None else self.last_mask.clone(),
                "mask_t": mask_t.clone(),
            })
            return torch.zeros((3, 16, 16), dtype=torch.float32)

    proc = _FakeProc()
    cutie.cutie_processor = proc

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    mask1 = np.zeros((16, 16), dtype=np.uint8)
    mask1[2:8, 3:9] = 1

    cutie.reinitialize_object(frame, obj_id=1, mask=mask1)

    assert proc.deleted == [[1]]
    assert 1 not in proc.memory.obj_v
    assert 2 in proc.memory.obj_v and torch.allclose(proc.memory.obj_v[2], torch.full((4,), 2.0))
    assert len(proc.step_calls) == 1
    call = proc.step_calls[0]
    assert call["objects"] == [1]
    assert call["last_mask"].shape == (1, 1, 16, 16)
    assert torch.allclose(call["last_mask"], torch.full((1, 1, 16, 16), 20.0))
    assert int((call["mask_t"] == 1).sum()) == 36
    assert int((call["mask_t"] == 0).sum()) == 16 * 16 - 36


def test_reinitialize_object_rejects_invalid_inputs():
    cutie = Cutie.__new__(Cutie)
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    valid_mask = np.ones((16, 16), dtype=bool)

    for bad_id in (0, -1, True):
        with pytest.raises(ValueError):
            cutie.reinitialize_object(frame, bad_id, valid_mask)
    with pytest.raises(ValueError):
        cutie.reinitialize_object(frame, 1, np.zeros((16, 16), dtype=bool))
    with pytest.raises(ValueError):
        cutie.reinitialize_object(frame, 1, np.ones((8, 8), dtype=bool))
    with pytest.raises(ValueError):
        cutie.reinitialize_object(frame, 1, np.ones((16, 16, 3), dtype=bool))


def test_reset_supports_new_mock_instance():
    cutie = Cutie.__new__(Cutie)
    cutie.cutie = types.SimpleNamespace(cfg={"dummy": True})

    created = []

    class _FakeCore:
        def __init__(self, model, cfg=None):
            self.model = model
            self.cfg = cfg
            self.max_internal_size = -1
            created.append(self)

    cutie._inference_core_cls = _FakeCore
    cutie.reset()
    assert cutie.cutie_processor is created[-1]
    assert cutie.cutie_processor.max_internal_size == 480

    cutie.max_internal_size = 320
    cutie.reset()
    assert cutie.cutie_processor.max_internal_size == 320
