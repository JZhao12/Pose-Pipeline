# Pose-Pipeline 详尽中文技术文档、使用与调试手册

> 本手册系统梳理 **Pose-Pipeline** 当前版本（Phase 3 + 全仓深度 Code Review 完成态）所采用的全部算法原理、所有运行模式、完整参数与环境变量、在线 GUI 与机械臂 ZeroMQ 接入方式、常见排障调试方法，以及现阶段已知问题与边界限制。
>
> - 英文总览：[README.md](../README.md)
> - 工程记忆与核心不变量：[PROJECT_MEMORY.md](PROJECT_MEMORY.md)

---

## 一、系统全景与核心算法清单

Pose-Pipeline 是一套面向 RGB-D 视频与 Intel RealSense 实时流的 **零样本（Zero-Shot）6-DoF 物体位姿估计、在线 3D 重建与实时追踪系统**，无需针对任何新物体做额外训练。整体由五大子系统构成：

### 1. 零样本 2D 检测与交互式分割

| 模块 | 关键文件 | 核心算法与加速策略 |
|---|---|---|
| **CNOSv2 零样本检测**（Model-Based） | `cnosv2/src/model/sam2.py`、`dinov3.py`、`src/online/cnos_service.py`、`src/redetector.py` | **SAM 2.1**（支持 `large` / `base_plus` / `small`）生成 2D 候选掩码 + **DINOv3 ViT-L/16** 提取全局 `x_norm_clstoken` 与局部 Patch 特征进行 **Top-3 模板余弦聚合 + Top-8 Patch Rerank（权重 `0.35`）**。<br>**关键加速**：<br>① 仅对静态输入尺寸 `[1,3,1024,1024]` 的 `sam2.image_encoder` 启用无副作用 `torch.compile`（零重编译）；<br>② `MaskDecoder` 在 `output_upscaling` 之前做位级等价的 early-IoU 剪枝；<br>③ 利用有效深度掩码与多物已追踪排除区剪枝提示词点网格；<br>④ 模板渲染从 CPU/EGL `pyrender` 升级为 **GPU `nvdiffrast` 批量 162 视角（level-1）渲染**，并带网格/参数指纹缓存（`cache/templates/<name>/`），制备时间从 `31.54 s` 降至 `0.97–1.83 s`（提速 `17–32×`）。 |
| **交互式 Prompt 分割**（Model-Free） | `src/model_free/segmentor.py` | 基于 **SAM 2.1 `SAM2ImagePredictor`**，支持 2D 框选（`bbox`）、前景/背景点击（`points`）及外部二值掩码输入；通过 `src/vram_manager.py` 与 `CNOSService` 共享同一份 SAM 2.1 权重，避免双份显存占用。 |

### 2. 2D 视频目标追踪（VOT）与 3D→2D 反哺

| 模块 | 关键文件 | 核心算法与特性 |
|---|---|---|
| **Cutie 2D VOT** | `src/VOT.py`、`Cutie/` | 使用 `cutie-base-mega` 权重，默认开启 AMP 与 `torch.compile`，`max_internal_size=480`、`cutie_seg_threshold=0.10`、`max_mem_frames=5`。<br>- **多物体隔离重置**：单物体丢失恢复时调用 `Cutie.reinitialize_object(frame, obj_id, mask)` / `reinitialize_objects()`，只更新该物体记忆槽，绝不干扰同场其他已稳定追踪的物体。<br>- **3D→2D 抗漂移反哺**：`ObjectTrack.build_3d_corrected_mask()` 在 3D 深度高度吻合（`derr < 10 mm`）且 2D 掩码覆盖 3D 主体（3D 轮廓召回率 `sil_recall >= 0.80`）同时明显外溢（`sil_iou < 0.62`）时，用 3D 渲染网格扣除前景遮挡物后反哺刷新 Cutie，遏制掩码持续漂移。 |

### 3. 6-DoF 位姿注册、逐帧追踪与容错门控

| 模块 | 关键文件 | 核心算法与特性 |
|---|---|---|
| **FoundationPose 注册与精修** | `FoundationPose/estimater.py`、`predict_pose_refine.py`、`predict_score.py` | - **由粗到精（Coarse-to-Fine）首帧注册**：从 42 视角 × 6 平面内滚转 = 252 个旋转假设出发，先执行 4 轮粗精修并由 `ScorePredictor` 筛选 Top-48，再做余下精修（若 `est_refine_iter <= 4` 则直接全量精修）。已修复 `N > 256` 分数数组 `-inf` 初始化与单调偏置，杜绝低分倒置。<br>- **自动光栅 LOD**：面数 `> 30,000` 的高密 CAD 自动减面至 `20,000` 面专用于 `nvdiffrast` 光栅化（保留原网格供评估与可视化）。<br>- **`B=1..16` CUDA Graph + 共享图内存池**：Refiner（`B=1..16`）与 Scorer（`B=2..16`）共享 `torch.cuda.graph_pool_handle()`，大幅削减 Python/CUDA launch 开销。<br>- **多物体批量前向 `predict_multi` + GPU 原位遮挡屏蔽**：整帧 RGB/depth/xyz 只上传预处理一次，所有活跃物体在同一批次 CUDA Graph 内完成精修；检测到裁剪框内存在显著前景遮挡像素（`>= 30 px` 且比目标前表面更近）时，直接在预计算 GPU 张量上原位 `0.05 ms` 置零遮挡 ROI（`occ_roi`），**不踢出批处理、不重跑整帧双边滤波**。 |
| **12 维 `SO(3)` 误差状态卡尔曼滤波** | `src/utils/kalman_filter_6d.py` | 在**居中网格坐标系**下维护 12 维状态 `[t, log(R), v_t, w]`：<br>- 支持在线真实帧间耗时 `dt_s`（钳位 `[1/120, 0.25] s`），平移采用衰减常速模型（`vel_alpha_t=0.85`），旋转采用随机游走（`vel_alpha_rot=0.0`），Joseph 形式协方差更新带 Cholesky 抖动/最小二乘奇异回退。<br>- **连续对称轴抖动抑制**：配置 `symmetry.json` 或 BOP `models_info.json` 的 `symmetries_continuous` 后，将体坐标系连续对称子空间实时投影到相机系（`P_par = R @ P_par_obj @ R.T`），定向收紧对称轴过程噪声并放大观测噪声，消除旋转轴抖动而不拖慢法向倾角响应。 |
| **滞回 2D-3D 门控与三级渐进恢复** | `src/multi_tracker.py`、`src/config.py` | - **滞回一致阈值**：追踪异常阈值（`derr > max(45mm, 0.30d)` 等）严格宽松于重注册验收阈值（`derr <= max(35mm, 0.25d)` 等），消除反复重注册震荡。<br>- **3D 物理深度锚定**：若 3D 渲染网格在真实深度图上有足够物理支撑（`sup_frac >= 0.22` 且 `sup_frac + occ_frac >= 0.72`），说明物体仍在原地仅 2D 掩码外泄，不触发重注册。<br>- **反光表面 IR 深度掉帧保护**：当腐蚀后掩码内有效深度占比 `< 15%`（如光滑红色盒/反光面导致 Kinect/D435 红外深度大面积为 0，仅剩边缘背景桌面像素渗透）且 2D 框/3D 轮廓依然贴合时，禁止凭残余背景深度触发全局重注册瞬移到背景桌面。<br>- **三级渐进恢复**：Tier-1 13 假设局部快速恢复（`~15–30 ms`）→ Tier-2 全局 `reregister()`（带冷却与 ScoreNet 边际仲裁）→ Tier-3 延迟加载 `CnosReDetector` 全局重检。<br>- **抗 180° 伪对称翻转三道防线**：① 首帧/重注册 `<4 ms` 表观+ScoreNet 双信号早检；② 追踪期低频 `Flip Watchdog` 双信号投票无缝翻正；③ 重注册近原地（落点在一倍物体直径 `max(0.10, 0.85d)` 内）180° 翻转防误杀门控。 |

### 4. Model-Free 无先验 3D 物体重建

位于 `src/model_free/`，支持 **6 种重建方法** 与 **4 种 Onboarding 相机位姿估计方法**：

- **Onboarding 相对位姿估计（`pose_estimator.py`，`--pose-method`）**：
  - `auto`（默认）：按硬件与依赖自动优选 `loftr_icp` / `vggt` / `icp_sift`。
  - `loftr_icp`：`kornia` LoFTR 稠密匹配 + PnP/RANSAC + Colored/Point-to-Plane ICP。
  - `vggt`：VGGT 多视角几何前馈先验（可用时）。
  - `icp_sift`：SIFT 特征 + ICP 轻量纯几何备选。
  - 所有多视角方法后端均接 **360° Open3D PoseGraph 全局闭环优化**（含自适应 Tikhonov 阻尼与退化边保护）。
- **3D 网格重建方法（`reconstructor.py`，`--recon-method`）**：
  1. **`auto`（推荐默认）**：多视角真实分辨率下优先 **`sam3d_hybrid` → `2dgs` → `tsdf_nvdiffrast`** 自动逐级安全回退；单帧（`N==1`）走 `sam3d`。
  2. **`sam3d_hybrid`（2.0，多视角综合最佳）**：通过独立隔离进程守护（`sam3d` Python 3.11 环境）生成 SAM 3D Objects 完整几何先验 → 高密网格预简化（保留最大连通域并补洞，剔除内部封闭壳体，彻底消除 `462 s` 后处理长尾）→ 多视角 RGB-D 点云度量尺度 Umeyama/ICP 对齐 → **3D 视角跨度门控的多视角可微 GPU 几何精修**（视角跨度 `>=145°` 启用 360° 精修，窄弧段严格约束防背面畸变，且带 `0.5 mm` 深度不退化与法向翻转 `<=2%` 提交护栏）→ `xatlas` + GPU `nvdiffrast` 多视角可见度加权 UV 纹理烘焙。
  3. **`sam3d`（单帧 1-View 快速先验）**：仅需单帧 RGB-D + 掩码即可生成完整闭环 3D 网格，并基于深度图完成度量尺度对齐与视角可见区域纹理回投。
  4. **`2dgs`**：基于 `gsplat==1.5.3` 的 2D Gaussian Splatting（带深度/法向掩码正则与梯度裁剪防发散）+ TSDF 网格提取与纹理烘焙。
  5. **`tsdf_nvdiffrast`**：物体直径自适应体素分辨率（`adaptive_voxel_resolution`）的 Open3D RGB-D TSDF 融合 + `nvdiffrast` 可微纹理优化（零额外大模型依赖，最快纯几何兜底）。
  6. **`bundlesdf`**：保留的 BundleSDF Neural Object Modeling 传统后端。
- **显存协同（`src/vram_manager.py`）**：调用隔离 `sam3d` 守护进程前，自动将主进程内的 SAM 2.1、DINOv3、Cutie、FoundationPose 卸载至 CPU 并调用 `clear_loftr_cache()` 清空 LoFTR 显存，重建完毕再按需恢复至 GPU，确保 24 GB 显存（RTX 3090）稳定不 OOM。

### 5. 在线实时引擎、GUI 与机械臂接口

- **三线程解耦（`src/online/backend.py`）**：
  1. `CameraCaptureThread`：独享 `RealSenseSource`（内置对齐前视差域温和空间滤波、预计算去畸变映射：`INTER_LINEAR` 彩图 + `INTER_NEAREST` `depth_m`/`depth_raw`）或 `OfflineReplaySource`，更新单槽最新帧缓存，零队列积压延迟。
  2. `OnlineGPUWorker`：串行执行全部 CUDA/EGL 任务（CNOSv2、SAM 2.1 Prompt、Cutie、FoundationPose、Model-Free 重建），彻底避免多线程 CUDA/Hydra/nvdiffrast 竞态；退出时等待上限 `15.0 s`，防止首帧 `torch.compile` 期间关窗触发 `SIGABRT`。
  3. `_vis_thread`（单槽 drop-oldest 异步可视化线程）：将 3D 框、坐标轴、HUD 叠加渲染移出追踪主循环，解耦绘制耗时与位姿发布。
- **机械臂 ZeroMQ 位姿广播（`src/online/pose_publisher.py`）**：通过 `tcp://*:5555` 等端点每帧非阻塞发布 `[b"pose", json_bytes]`，支持加载 `.npy`/`.json`/`.txt` 格式手眼标定矩阵 `T_base_cam`（严格校验正交旋转矩阵 `SO(3)` 与底行 `[0,0,0,1]`），同时输出相机系与机器人基坐标系 6-DoF 位姿（位置 + `xyzw` 四元数 + `4×4` 矩阵），端到端环回延迟仅 `0.23–0.38 ms`。

---

## 二、全部运行模式与使用指南

所有命令均在仓库根目录、激活 `pipeline` 环境后执行。Linux 无桌面或启用 EGL 离屏渲染时建议始终加 `PYOPENGL_PLATFORM=egl`。

### 模式 1：在线 Model-Based 单物体 / 多物体实时 GUI

先将度量尺度（**单位：米**）CAD 放入 `assets/objects/<物体名>/mesh/mesh.obj`（可选同目录放 `symmetry.json`）：

```bash
# 单物体实时 RealSense D435
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-based --width 640 --height 480 --fps 30 \
    --object medbox [--auto_init]

# 多物体同时追踪（逗号分隔）
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-based --objects "tissue,hand_cream" \
    --width 640 --height 480 --fps 30

# 可选参数：切换轻量化 SAM 2.1 / 关闭编译 / 开启 KF 输出平滑 / 关闭自动重检
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --object medbox --sam2-variant base_plus [--no-compile] \
    [--enable-kf-smoothing] [--no-auto-redetect] [--hardware_reset]
```

**GUI 操作流程**：选定单个或多个物体 → 点击 **`1. Initialise`**（首次自动 GPU 渲染 162 视角模板并缓存到 `cache/templates/<name>/`，约 1–2 s）→ 点击 **`2. Segment`**（查看辅助视口分割掩码）→ 点击 **`3. Start Pose`** / **`Stop Pose`**（或直接一键 **`Segment & Track`**）。辅助视口可随时切换 `CNOS Segmentation` / `Live Cutie 2D Mask` / `Depth Colormap (m)`。

### 模式 2：在线 Model-Free 交互式建图、3D 预览与实时追踪

无需任何预先 CAD 模型，现场扫描任意刚体物体并立即追踪：

```bash
# 交互式 RealSense 实时建图与追踪（默认 auto -> sam3d_hybrid）
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-free --recon-method auto --width 640 --height 480 --fps 30

# 仅需单帧即可建图（SAM 3D Objects 1-View）
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-free --recon-method sam3d --allow-single-view \
    --width 640 --height 480 --fps 30

# 无头自动化 Model-Free 回放测试
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-free --replay offline/medbox_D435 --no-gui \
    --prompt-bbox "180,140,420,360" --recon-method sam3d_hybrid \
    --onboarding-frames 30 --onboarding-keyframes 24
```

**GUI 操作步骤**：
1. **交互式提示分割**：在主视频画面拖拽 2D 框（或左键前景点 / 右键背景点），SAM 2.1 即时给出目标掩码。
2. **多视角 Onboarding 采集**：点击 **`Start Onboarding`**，缓慢绕物体旋转采集多角度画面（实时 Cutie 自动跟踪掩码）。右侧 **360° 视角覆盖率进度条（`pb_onb_coverage`，12 个方位扇区）** 与嵌入式 3D 点云预览会实时更新；支持 `Pause/Resume Auto`、按空格/`Capture Frame` 手动补采、`Add More Views` 补视角。
3. **选择算法并重建**：下拉选择 `Auto (SAM 3D Hybrid)` / `SAM 3D Hybrid` / `SAM 3D Objects (1-View)` / `2DGS` / `TSDF + nvdiffrast` / `BundleSDF`，点击 **`Finish & Reconstruct`**。
4. **3D 检查与后续动作**：在 **3D Reconstruction Preview** 窗口旋转缩放核验纹理网格，随后可：
   - **`Start Tracking`**：立即基于重建网格启动实时 6-DoF 位姿追踪；
   - **`Save CAD`**：输入名称保存至 `assets/objects/<name>/mesh/mesh.obj`；
   - **`Save & Add Multi`**：一键保存 CAD、切换至 Model-Based 模式并自动追加进多物体追踪池；
   - **`Re-Reconstruct` / `Add More Views` / `Reset to Segment`**。

### 模式 3：无相机离线回放调试模式（`--replay`）

使用任意已录制的 `offline/<seq>/` 序列完整复现并调试在线后端与 GUI：

```bash
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --replay offline/medbox_D435 --object medbox --fps 15 --start_paused
```

回放专属按钮：**`Pause/Resume`**、**`Step`**（暂停态精确单步推进，不让 KF 空转漂移）、**`Restart`**、**`Use Frame-0 Mask`**（跳过 CNOS 直接用 `masks/000000.png`）。

### 模式 4：机械臂 ZeroMQ 位姿流与手眼标定

```bash
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-based --objects "medbox,teabox" \
    --pose-pub "tcp://*:5555" \
    --hand-eye /path/to/T_base_cam.npy
```

- `--hand-eye` 支持 `.npy`（4×4 float）、`.json`（`{"T_base_cam": [[...]]}` 或 `{"matrix": ...}` 或直接 4×4 列表）及 `.txt`（4×4 空格分隔文本），加载时强制校验 `R^T R = I`、`det(R) = +1` 与末行 `[0,0,0,1]`。
- 发布格式为 2 帧 multipart：`[b"pose", utf8_json]`，`allow_nan=False`，包含 `frame_id`、`timestamp`、`mode`、`fps`、`has_hand_eye`、`active_objects` 及每个物体的 `valid`、`fail_count`、`bbox_2d`、`position_cam_m`、`quat_cam_xyzw`、`T_cam_obj`（以及加载手眼矩阵后的 `position_base_m`、`quat_base_xyzw`、`T_base_obj`）。

### 模式 5：RealSense 录制与离线单/多物体脚本

```bash
# 1. 录制 RGB-D 序列（空格开始/停止录制，q 退出；自动保存 cam_K.txt 与 depth_scale.txt）
python src/run_realsense.py --obj_path my_obj --width 640 --height 480 --fps 30

# 2. （可选）离线 CNOS 生成首帧 masks/000000.png
bash cnosv2/src/scripts/render_pipeline.sh my_obj
bash cnosv2/src/scripts/inference_pipeline.sh my_obj 000000

# 3. 离线单物体（Model-Based）
PYOPENGL_PLATFORM=egl python src/run_offline.py --testcase my_obj \
    --est_refine_iter 5 --track_refine_iter 2 --kf_scale 0.05 \
    [--symmetry_file offline/my_obj/symmetry.json] [--seed 0] [--no_vis]

# 4. 离线单物体（Model-Free）
PYOPENGL_PLATFORM=egl python src/run_offline.py --testcase my_obj --mode model-free \
    --prompt-bbox "180,140,420,360" --recon-method sam3d_hybrid --onboarding-frames 60 [--no_vis]

# 5. 离线多物体（Model-Based 或 Model-Free）
PYOPENGL_PLATFORM=egl python src/run_offline_multi.py --testcases "obj_a,obj_b" \
    --est_refine_iter 5 --track_refine_iter 2 --kf_scale 0.05 \
    [--symmetry_files "a_sym.json,b_sym.json"] [--mode model-based|model-free] [--seed 0] [--no_vis]

# 6. 合成 MP4 可视化视频
python src/run_offline_video.py --testcase my_obj --fps 30
```

### 模式 6：BOP / YCB-Video 评测与 Model-Free 重建定量基准

```bash
# 单场景 BOP 评测（mask_source 可选 cnos / cutie / gt）
PYOPENGL_PLATFORM=egl python src/run_bop_multi.py \
    --dataset_root datasets/ycbv --split test_all --scene 000048 \
    --mask_source cnos --est_refine_iter 5 --track_refine_iter 2 --kf_scale 0.05 --seed 0 --no_vis

# 全 12 场景批量评测（隔离进程 + 断点续跑 --resume + 自动汇总 eval_summary.json 与 bop_results.csv）
PYOPENGL_PLATFORM=egl python src/eval_bop_all.py \
    --dataset_root datasets/ycbv --split test_all \
    --results_root results/bop_eval --summary_dir results/bop_eval/summary_all12 \
    --mask_source cnos --est_refine_iter 5 --track_refine_iter 2 --kf_scale 0.05 --seed 0 [--resume] [--render_video]

# Model-Free 3D 重建定量基准（YCB-V 3 物 + RealSense 360° 3 序列 + hand_cream 代理）
PYOPENGL_PLATFORM=egl python src/eval_model_free_recon.py \
    --methods sam3d_hybrid,2dgs,tsdf_nvdiffrast --output_dir results/recon_bench
```

---

## 三、核心配置真源（`src/config.py`）与环境变量

所有默认超参统一收敛在 `src/config.py`（零重型依赖，任何进程安全导入）：

- **追踪与门控**：`DEFAULT_EST_REFINE_ITER=5`、`DEFAULT_TRACK_REFINE_ITER=2`、`DEFAULT_KF_SCALE=0.05`、`DEFAULT_KF_VEL_ALPHA_T=0.85`、`TRACK_DERR_MIN_M=0.045`、`REREG_DERR_MIN_M=0.035`、`REREG_DEBOUNCE_FRAMES=2`、`REREG_COOLDOWN_FRAMES=15`、`REREG_SCORE_MARGIN=0.15`、`TIER1_LOCAL_ITERS=3`、`RENDER_CONSISTENCY_SCALE=0.5`、`RENDER_CONSISTENCY_STEADY_INTERVAL=2`。
- **伪对称看门狗**：`DEFAULT_FLIP_WATCHDOG_ENABLED=True`、`DEFAULT_FLIP_WATCHDOG_INTERVAL=45`、`DEFAULT_FLIP_WATCHDOG_MIN_SIL_COV=0.72`、`DEFAULT_FLIP_WATCHDOG_SCORE_MARGIN=0.25`、`DEFAULT_FLIP_WATCHDOG_PHOTO_MARGIN=0.04`、`DEFAULT_FLIP_WATCHDOG_CONFIRM_COUNT=2`。
- **CNOSv2**：`DEFAULT_CNOS_CONF_THRESHOLD=0.45`、`DEFAULT_CNOS_STABILITY_SCORE_THRESH=0.82`、`DEFAULT_CNOS_POINTS_PER_SIDE=24`、`DEFAULT_CNOS_TEMPLATE_LEVEL=1`（162 视角）、`DEFAULT_CNOS_TOP_K_AGG=3`、`DEFAULT_CNOS_PATCH_RERANK_TOP_K=8`、`DEFAULT_CNOS_PATCH_RERANK_WEIGHT=0.35`。
- **Model-Free 重建**：`DEFAULT_MF_MAX_ONBOARDING_FRAMES=60`、`DEFAULT_MF_NUM_KEYFRAMES=36`、`DEFAULT_MF_MESH_RESOLUTION=0.003`、`DEFAULT_MF_MAX_FACES=12000`、`DEFAULT_MF_TEX_RES=512`（直径 `>=0.25m` 自动升至 `1024`）。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `PYOPENGL_PLATFORM` | 无 `DISPLAY` 时自动 `egl` | 无头服务器或 PySide6 + pyrender 共存时推荐设为 `egl`。 |
| `QT_QPA_PLATFORM` | 系统默认 | 无显示器跑 GUI 测试时设为 `offscreen`。 |
| `PP_TORCH_COMPILE` | `1`（确定性模式下自动关闭） | 设为 `0`（或 CLI `--no-compile`）可立即关闭 `torch.compile`，适合单帧冷启动调试。 |
| `PP_SAM2_VARIANT` | `large` | 切换 SAM 2.1 权重：`large` / `base_plus` / `small`。 |
| `PP_CNOS_TEMPLATE_BACKEND` | GPU `nvdiffrast` | 设为 `pyrender` 可回退传统 CPU/EGL 模板渲染做 A/B 对比。 |
| `PP_COMPILE_DINOV3` | `0`（eager BF16） | 实验性开启 DINOv3 编译（默认关闭，避免动态形状长时编译卡顿）。 |
| `CUBLAS_WORKSPACE_CONFIG` | 自动 `:4096:8` | 确定性模式必需环境变量。 |
| `SAM3D_OBJECTS_DIR` / `SAM3D_CHECKPOINT` / `SAM3D_PYTHON` | 自动探测 | 指定独立 `sam-3d-objects` 仓库、`pipeline.yaml` 及 Python 3.11 解释器路径。 |
| `SAM3D_PERSISTENT_WORKER` | `1` | 常驻 SAM 3D 子进程守护；设为 `0` 每次重建后立即销毁进程释放显存。 |
| `SAM3D_WORKER_OFFLOAD_IDLE` / `SAM3D_WORKER_IDLE_TIMEOUT_S` | `1` / `600` | 空闲时自动卸载 SAM 3D 权重至 CPU，超 600 s 自动回收子进程。 |
| `SAM3D_STAGE1_STEPS` / `SAM3D_STAGE2_STEPS` | 管线默认 | 覆盖 SAM 3D 扩散采样步数以权衡速度与几何细节。 |
| `PP_GPU_TESTS` | 未设置 | 设为 `1` 以运行 GPU、在线 GPU 与 RealSense 真机测试套件。 |

---

## 四、详尽调试与排障手册

### 1. 优先用 `--replay` 脱机复现
任何在线 GUI / 追踪 / 丢失恢复问题，先录制 10 秒序列到 `offline/medbox_D435/`，再用：
```bash
PYOPENGL_PLATFORM=egl python src/run_online.py --replay offline/medbox_D435 --object medbox --start_paused
```
配合 **`Step`** 逐帧步进与辅助视口切换（`CNOS Segmentation` → `Live Cutie 2D Mask` → `Depth Colormap (m)`），可立刻区分问题出在**深度传感器**、**2D 分割/Cutie 漂移**、还是 **FoundationPose 3D 精修**。

### 2. 3D Reconstruction Preview 窗口看不到模型
- **检查日志确认实际重建来源与顶点数**：日志会输出 `3D 网格重建完成（耗时 ... ms，N 顶点 / M 面，方法摘要）`。
- **检查网格单位与尺度**：流水线全链路严格要求**米（meters）**；若导入了毫米级 CAD，物体会被缩放到百米开外导致视野空白。点击预览窗口 **`Reset View`** 可自动按网格包围球重置相机距离。
- **检查纹理/顶点色范围**：`preview3d.py` 已兼容 `[0,1]` 浮点色与 `uint8` 顶点色；若无纹理将回退灰白漫反射着色。

### 3. 首次分割或首帧追踪卡顿 5–8 秒
- 正常现象：`PP_TORCH_COMPILE=1` 下，SAM 2.1 `image_encoder`（首次约 5 s）与 Cutie `mask_decoder`（首次约 6 s）会进行一次性 Triton/TorchInductor 编译并落盘缓存至 `/tmp/pose_pipeline_*_cache_<uid>`，此后所有帧全速运行。
- 快速调试单帧时可加 `--no-compile` 或 `PP_TORCH_COMPILE=0` 跳过编译等待。

### 4. 光滑/反光/深色物体（如红色光面纸盒）深度掉帧导致位姿瞬移到背景桌面
- 在辅助视口切换到 **`Depth Colormap (m)`**：若物体表面大面积发黑（`depth == 0`），即属于红外结构光/主动双目 IR 掉帧。
- 当前版本已在单/多物体追踪中内置 **IR 深度大面积掉帧保护**（腐蚀掩码内有效深度占比 `< 15%` 且 2D/3D 轮廓贴合时屏蔽背景渗透深度引发的误重注册）。
- 若 RealSense D435 环境反光严重，可调整打光避免直射镜面反射、适度调节激光器功率，或在启动时对比 `--enable-depth-filters`（默认开启温和空间滤波）与 `--no-depth-filters`。

### 5. 近似对称物体（如长方体盒）出现 180° 翻转
- 确保物体纹理完整（含 `.mtl` 与清晰贴图），因为 `Flip Watchdog` 与首帧早检依赖 ScoreNet + GPU 表观渲染相关性双信号确认。
- 若物体确实存在真实物理离散或连续对称性（如圆柱罐、瓶子），务必在 `assets/objects/<name>/symmetry.json` 或 `offline/<name>/symmetry.json` 填写 BOP 标准对称定义（`"unit": "m"` 或 `"mm"`），可显著抑制旋转抖动。

### 6. CNOS 找不到物体或误检背景
- 确认 `assets/objects/<name>/mesh/mesh.obj` 单位是**米**（若外部导出为毫米，直径 `> 10` 时 CNOS 虽会尝试自动缩放，但 FoundationPose 仍要求米级网格，建议统一用米制网格）。
- 在 GUI 中调低 `conf_threshold`（如 `0.45 → 0.35`）或 `stability_score_thresh`（如 `0.82 → 0.70`），并勾选 **`Force Re-Render`** 重新生成 162 视角模板缓存。
- 若怀疑 GPU `nvdiffrast` 模板渲染与旧版有差异，可设 `PP_CNOS_TEMPLATE_BACKEND=pyrender` 对比验证。

### 7. Model-Free 重建 OOM 或 `sam3d` 守护进程失败
- 切勿将 `sam-3d-objects` 装进 `pipeline` 环境！它必须位于独立 Python 3.11 环境 `sam3d` 中。
- 验证配置：`python -c "import sys; sys.path.insert(0,'src'); from model_free.sam3d_reconstructor import is_sam3d_available; print(is_sam3d_available())"`。
- 24 GB 显存下如有其他进程占用显存，可设 `SAM3D_PERSISTENT_WORKER=0`（用完即释放显存），或直接切换 `--recon-method 2dgs` / `tsdf_nvdiffrast`。

### 8. OpenGL / EGL / Qt 无头环境报错
- 报错 `No valid display` / `GLError`：加 `PYOPENGL_PLATFORM=egl`；纯命令行/CI 测试加 `QT_QPA_PLATFORM=offscreen`。
- 报错 `CUBLAS_WORKSPACE_CONFIG` 警告：在启动 Python 前显式 `export CUBLAS_WORKSPACE_CONFIG=:4096:8`。

### 9. RealSense D435 断流或启动超时
- 确认 USB 3.0 接口供电充足；若设备卡死可加 `--hardware_reset` 触发一次硬件复位。
- `RealSenseSource` 已内置 `poll_for_frames` 异常隔离与错误退避，不会把采集线程锁死。

### 10. 复现确定性结果
- 离线/BOP 默认 `--seed 0` 即开启严格确定性；在线模式默认关闭以换取 CUDA Graph / `torch.compile` 极限吞吐，需要逐比特可复现时传 `--deterministic --seed 0`。

---

## 五、全量量化评测与性能基准（RTX 3090）

### 1. YCB-Video `test_all` 全 12 场景零真值（Zero-GT CNOS，20,738 帧 / 98,567 物体帧）

| 阶段 | Valid Rate | `ADD-S@0.1d` | 旋转误差（均 / 中位） | `ADD-S`（均 / 中位） | 平移误差（均 / 中位） |
|---|---:|---:|---:|---:|---:|
| Baseline | 99.57% | 95.84% | 7.34° / 2.68° | 9.57 / 3.19 mm | 9.88 / 2.53 mm |
| Phase 1 | 99.82% | 96.53% | 8.17° / — | 5.65 / — mm | 3.27 / — mm |
| Phase 2 | 99.79% | 99.12% (`0.99119`) | 3.92° / 2.77° | 3.83 / 3.16 mm | 3.27 / 2.53 mm |
| **Phase 3（当前）** | **99.79%** | **99.12% (`0.99121`)** | **3.63° / 2.71°** | **3.80 / 3.16 mm** | **3.26 / 2.54 mm** |

### 2. Model-Free 3D 重建（`sam3d_hybrid` 2.0 vs Phase 2）

| 基准集 | 指标 | Phase 2 | Phase 3 | 提升 |
|---|---|---:|---:|---|
| RealSense 360°（3 序列均值） | 总耗时 | 201.0 s | **62.7 s** | **提速 `3.21×`**（`ball_D435`: `473.7s → 82.6s`，**`5.73×`**） |
| RealSense 360°（3 序列均值） | 尺寸误差 / Track Mask IoU | 8.4% / 0.819 | **5.7% / 0.829** | 尺寸误差 `-2.7%`，IoU `+0.010` |
| RealSense `medbox_D435` | 倒角距离 CD-L1 | 2.20 mm | **2.04 mm** | `-0.16 mm` |
| YCB-V 3 物体下游追踪均值 | 下游 `Acc@0.1d` | 0.550 | **0.653** | **`+10.3%`**（`obj_000014`: `0.650 → 0.960`） |
| `hand_cream` 代理评估 | RGB L1 / Depth L1 / ADD(-S) / CNOS | 0.099 / 2.33 mm / 24.32 mm / 0.722 | **0.075 / 2.27 mm / 23.43 mm / 0.737** | 四项全面提升 |

### 3. 在线吞吐与 ZeroMQ 延迟（`deterministic=False`）

- **CNOSv2**：162 视角模板制备 **`0.97–1.83 s`**（提速 `17–32×`）；热态分割 **`363.1 ms`**（单物）/ **`225.5 ms`**（多物排除掩码，提速 `3.2×`）。
- **实时追踪 + ZeroMQ PUB→SUB**：
  - `1 物体`：中位 **`11.90 ms`（`84.0 FPS`）**，均值 `22.19 ms`（`45.1 FPS`），ZeroMQ E2E **`0.227 ms`**。
  - `3 物体`（含 2/3 物体前景遮挡）：中位 **`25.64 ms`（`39.0 FPS`）**，均值 `37.81 ms`（`26.4 FPS`），ZeroMQ E2E **`0.293 ms`**。
  - `5 物体`（杂乱桌面）：中位 **`41.86 ms`（`23.9 FPS`）**，均值 `63.93 ms`（`15.6 FPS`），ZeroMQ E2E **`0.382 ms`**。

---

## 六、回归测试体系（626 项去重唯一用例，3 分区严格不重叠）

```bash
# 1. 核心 CPU 单元测试、离线与加固回归（415 passed, 71 GPU-gated skipped；CUDA_VISIBLE_DEVICES="" 下全绿）
QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short \
    --ignore=tests/test_gpu_smoke.py --ignore=tests/test_online_gpu.py \
    --ignore=tests/test_hardware_realsense.py --ignore=tests/e2e_online_client \
    --ignore=tests/test_determinism.py --ignore=tests/test_phase2_improvements.py \
    --ignore=tests/test_phase3_improvements.py tests/

# 2. 在线客户端 E2E 套件 Tier 1–4（93 passed, 1 物理 D435 未连跳过）
QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short tests/e2e_online_client/

# 3. GPU + 确定性 + RealSense D435 真机 + Phase 2/3 + mycuda 回归（44 passed, 2 物理 D435 未连跳过）
PP_GPU_TESTS=1 PYOPENGL_PLATFORM=egl QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short \
    tests/test_gpu_smoke.py tests/test_online_gpu.py tests/test_hardware_realsense.py \
    tests/test_determinism.py tests/test_phase2_improvements.py tests/test_phase3_improvements.py
```

---

## 七、现阶段已知问题与改进方向

1. **冷启动首次编译耗时**：开启 `torch.compile` 时，SAM 2.1 `image_encoder`（~5 s）与 Cutie `mask_decoder`（~6 s）首帧存在一次性编译延迟；首次调用 `sam3d` 守护进程需 ~15–20 s 加载权重。后续全部热态极速运行。
2. **极端反光/全透明/极小物体深度瓶颈**：虽然已加入反光 IR 深度大面积掉帧保护（有效深度 `<15%` 时抑制背景桌面误瞬移），但若全透明玻璃或纯镜面物体长时间完全无深度，仅靠单目 RGB 无法维持长期精确 Z 尺度，且掩码内有效深度 `< 4` 像素时会输出 `NaN`。
3. **无纹理与极端局部视角的 180° 伪对称歧义**：例如 `000059/obj_000009` 刚出现时仅露出纯红窄边、正反面视觉几乎不可分，可能短暂锁在反面，需待相机转出文字/图案面后由 `Flip Watchdog` 翻正；连续旋转对称物体的绝对自转角在物理上不可观测。
4. **Model-Free 重建速度与单侧视角上限**：
   - `sam3d_hybrid` 2.0 在 RTX 3090 上平均需 **`~63 s`**（RealSense 360°）至 **`70–118 s`**（YCB-V），仍属于交互式“扫描-建模-追踪”离线/准在线环节，尚未达到实时 SLAM 级秒建。
   - 若用户采集视角跨度不足 `145°`（仅拍到物体单面），背面几何主要依赖 SAM 3D 生成先验，多视角精修会主动收紧缩放幅度以避免背面畸变。
   - `sam3d` / `sam3d_hybrid` 需额外申请 HuggingFace 门控权重并维护独立 Python 3.11 `sam3d` 环境（未安装时 `auto` 会无缝退化至 `2dgs → tsdf_nvdiffrast`）。
5. **5 物体以上杂乱场景吞吐下降**：1–3 物体中位可达 `39–84 FPS`，但 5 物体以上因逐物体渲染一致性检查与 Cutie 解码开销降至 `~16–24 FPS`；在线多物同时丢锁时，CNOS 重检按帧预算顺序执行。
6. **离线多物体/BOP 限制与许可证约束**：
   - `run_offline_multi.py` 要求各 testcase 具备一致的 `cam_K.txt`、`depth_scale.txt` 与帧数，合并可视化仅写入首个 testcase 目录；BOP 稀疏关键帧评测下 KF 仍以 `dt=1` 步进。
   - 确定性按固定 GPU/CUDA/驱动栈逐比特可复现，跨 GPU 架构存在微小浮点差异。
   - `FoundationPose` 与 `nvdiffrast` 采用 NVIDIA 非商用源代码许可，商用需替换对应组件。
