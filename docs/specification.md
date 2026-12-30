# 装甲板合成训练与评测规范

本文件约定本仓库 PureSynth Zero-shot 管线（`tools/synth_3d_backfill.py`、`tools/blender_render_3d_backfill.py`、`tools/pure_synth_v2.py`、`tools/zero_shot_3d_eval.py`）的统一硬约束与唯一真源契约。设计取舍与踩坑复盘见 `docs/design.md`，实验记录见 `docs/log.md`。修改 `thirdparty/` 以外的相关脚本时，均应遵守本规范。

## 1. 范围与类别编码

- **目标范围**：
  - **历史基准（`PlanA / PlanA2`）**：仅小装甲板（排除大板与 `1` 号），供体跳过 `SKIP_ID_RANGES`（`2597–2948` 与 `3181–3599`）并过滤 `ar > 3.0`。
  - **`PlanA3` 扩域口径**：全 7 类均等（`--uniform-7cls`，含 `1` 号英雄）、`red 35% / blue 35% / gray_off 30%`（`--off-prob 0.30`）、双峰大小板（`no1` 固定大板，`sentry/no2/outpost` 固定小板，`no3/no4/base` 在非 `backfill` 轨按 `--big-prob` 小/大混合）。
- **硬性禁令**：不得用 `W/H <= 3.0` 作为大板过滤条件，不得将特定视频帧号区间硬编码进训练或推理逻辑。
- **类别兼容性**：`data.yaml` 中保留 `nc_vehicle: 7` 以兼容 `thirdparty/armor-ulm` 模型结构与权重。
- **颜色编码**：`armor-ulm` 训练管线统一采用 `0 = red`、`1 = blue`、`2 = gray_off`（熄灭状态）；`tools/render_sim_batch.py` 导出的 `labels_at/` 与 `labels_rm/` 沿用 `README.md` 中的 `蓝 0、红 1` 约定，跨脚本混用时须显式转换。

## 2. 三维关键点与物理尺寸规范

- **唯一真源**：
  - 小板：`blender/armor_A_B1_red.blend` 中挂在 `Part` 下的 4 个 `EMPTY` 对象 `Armor.KP.{TL,BL,BR,TR}`，物理尺寸 `ARMOR_KP_W = 0.135000 m`、`ARMOR_KP_H = 0.055591 m`（`W/H = 2.4284`）。
  - 大板：`blender/armor_big.blend` 中同命名 `Armor.KP.*`（前平面 `x=0.0`，法向 `+X`），物理尺寸 `0.230000 × 0.055591 m`（`W/H = 4.1374`）；`link` 后须调用 `bpy.context.view_layer.update()`。
- **Track A 尺寸一致性**：`backfill_jitter` 严禁将小板供体替换为大板（亦不分配 `no1`）；大板样本仅由 `free_pose` 与 `rmuc_free_pose` 生成。
- **4 板刚体簇（无外壳）**：副本须先设 `rotation_mode = "QUATERNION"`；启用运动模糊时所有可见 `clones` 须与主板同步写入 `1/2/3` 帧线性关键帧；附板标注须在遮挡物就位后经可见对象 `obj.ray_cast` 5 点校验（中心可见且 `>= 4/5` 未遮挡，4 角点均在 `[-0.02, 1.02]`）。`backfill_jitter` 多槽位帧禁用 4 板簇；`free_pose`/`rmuc` 多目标帧须做附板投影框防碰撞检查，且合成端对跨 pass 掩膜覆盖 `>20%` 的帧直接丢弃。
- **PnP 局部坐标系**（OpenCV Armor Frame）：原点位于 4 个锚点几何中心，`+X` 向右、`+Y` 向下、`+Z` 指向装甲板背面；4 点顺序为 `[-hw, -hh, 0]`、`[-hw, +hh, 0]`、`[+hw, +hh, 0]`、`[+hw, -hh, 0]`。
- **禁止回退项**：不得再使用外灯罩网格边界 `get_diffuser_3d_corners` 或硬编码尺寸 `0.1258 × 0.0596 m`（该口径会引入每角点 `5.68–5.72 mm` 的三维偏差）。
- **对齐验收阈值**：使用理论投影点经 Blender 渲染回投时，4 角点均值重投影偏差须 `< 0.05 px`（小板实测 `0.01 px`）；`backfill_jitter` 严禁出现大板重投影错位。

## 3. 二维角点顺序与规范化规范

- **标准拓扑顺序**：`[lt, lb, rb, rt]`（左上 → 左下 → 右下 → 右上），在图像坐标系（`x` 向右、`y` 向下）下呈**逆时针**，有向面积 `signed_area2 < 0`。
- **强制规范化入口**：所有外部数据集读取、供体筛选、宽高比计算、PnP 求解、验证集生成与诊断评测入口，均须调用 `s3d.canonicalize_armor_kpts(kpts)`：
  1. 以四角质心为原点按极角排成逆时针环；
  2. 比较两对相邻边的水平投影比例，识别左右灯条边；
  3. 选取左侧边中 `y` 较小的顶点作为起点 `lt`，按逆时针输出 4 点。
- **外接框同步**：规范化或重投影关键点后，外接框 `bbox` 须由最终 `kpts_norm` 的 `[min, max]` 同步计算。
- **宽高比过滤**：小装甲板判定必须在规范化后的角点上计算 `w / h`（避免 90° 旋转标错导致 `w/h` 倒置漏网），默认上限 `ar <= 3.0`。
- **验证要求**：`tools/verify_kpt_fixes.py` 须保持全量 XJTLU 非退化标注 `bad_area=0`、`bad_convex_ccw=0`、`non_idempotent=0`，且 `yaw ±65° / pitch ±25° / roll ±20°` 全部 24 种角点排列不变性通过率 `100%`。

## 4. 数据增强与翻转约束

- `flip_idx: [3, 2, 1, 0]`（对应 `[lt, lb, rb, rt]` 的水平翻转映射；注：`thirdparty/armor-ulm` 文档中的 `[1, 0, 3, 2]` 对应垂直翻转）。
- 因装甲板数字与字符左右不对称，训练时统一设置 `fliplr=0.0`、`flipud=0.0`，避免镜像翻转破坏字形语义与角点拓扑。

## 5. 数据集与验证集管理

- **只读保护**：严禁直接修改或覆盖原始数据集 `data/xjtlu_2023/XJTLU_2023_Keypoints_ALL` 及历史对照验证集 `tmp/zs_3d_eval/ds_pure_synth_1000`。
- **零泄漏隔离**：所有训练集（Track A 供体与 Track B 背景）必须严格排除 `ds_pure_synth_1000/images/val` 的全部 `1,000` 个帧号。
- **验证集口径**：
  - **规范化干净主验证集**（`tmp/zs_3d_eval/ds_clean_val_763`）：基于 `ds_pure_synth_1000` 剔除 `SKIP_ID_RANGES`、排除 `1` 号、规范化角点顺序并过滤 `ar > 3.0` 得到，共 **`760` 张 / `1,217` 个目标**，`cw_after = 0`（较旧版未规范化 `763` 张多剔除了 `5026`、`7309`、`7312` 三帧旋转漏网目标）。
  - **历史对照验证集**（`--eval-legacy-val`）：仅用于与历史版本（v1/v2/v3/未修复 v3b）做同口径横向对比，不得再作为判断关键点定位上限的唯一依据。

## 6. 关键点与检测评测指标规范

- **固定像素误差**：报告 `kpt_err_mean / median (px)` 与 `PCK@2 / @5 / @10`。由于 `>110 px` 近距目标上 `2 px` 不足对角线的 `1.8%`，`PCK@2` 受人工标注边缘抖动影响较大，仅作参考。
- **尺度归一化误差（NME）**：必须同时报告 `nme_mean_pct`、`nme_median_pct`（四角平均像素误差除以 GT 对角线长度 `||rb - lt||` 的百分比），用于跨尺度对比真实几何定位精度。
- **顺序隔离诊断**：`run_diagnostic` 与 `eval_real_b3r3` 同时输出原始索引对齐误差与 `canon_*`（两侧均经 `canonicalize_armor_kpts` 对齐）误差；在规范化验证集上两者应当完全一致。
- **分桶诊断**：保留按偏航角（`<15° / 15-30° / 30-45° / >45° / pnp_fail`）与对角线尺度（`<35 / 35-65 / 65-110 / >110 px`）的召回率分解，并单独拆分 `FP_on_other_armors` 与 `FP_on_bg`。

## 7. 渲染、合成与训练基准配置

- **Blender 渲染（`tools/blender_render_3d_backfill.py`）**：Blender 5.2.2 Cycles OPTIX GPU，`use_crop_to_border=True`、`use_persistent_data=True`、`denoiser="OPTIX"`、`adaptive_sampling=0.04`、`max_bounces=4`、`png-compression=0`、`samples=10`，清晰帧跳过运动模糊。
- **光学合成（`--degrade-v3b`）**：禁用与 `armor_diag` 耦合的多重 2D 模糊、低清缩放回放与方向性横向拉糊；采用与目标尺寸解耦的各向同性模糊分桶（55% 清晰 / 30% 轻度 / 15% 中度），保留 AO 阴影、外边缘溢色、传感器噪声与 `JPEG 78–95`。
- **训练基线**：`yolo26n-armor-dual-pose.yaml`，`optimizer=MuSGD`，`imgsz=640`，`epochs=100`，`val=True`，`fliplr=0.0`，`flipud=0.0`，`seed=42`。
- **版本记录要求**：每次新实验在 `docs/log.md` 中须标注所用的物理尺寸口径（旧 `DIFFUSER` 或 `Armor.KP.*`）与验证集口径（旧未规范化或规范化 `ds_clean_val_763`），禁止混表直比不同口径的 `Pose mAP` 与 `PCK`。
