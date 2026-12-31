# Armor Learning 设计决策与踩坑复盘（Design / ADR）

本仓库文档职责划分：
- **`docs/specification.md`**：精简的**硬约束与唯一真源契约**（几何尺寸、拓扑顺序、编码、验证集冻结规则）。
- **`docs/design.md`（本文）**：**为什么这样设计、方案取舍与踩坑复盘**（ADR 风格，随重大迭代更新）。
- **`docs/log.md`**：实验流水、量化指标与对比图表。

---

## ADR-01：纯合成零样本三轨混合 + 零毒化负样本

- **背景**：纯依赖真实赛场标注存在成本高、分布偏斜与未标注大小板混淆问题；早期使用擦除后背景（`neg_erased_*`）做负样本时出现误检和漏标毒化。
- **决策**：
  - 保留 `Track A (backfill_jitter)` + `Track B (free_pose)` + `Track C (rmuc_free_pose)` 三轨合成；
  - 负样本统一采用 `rmuc` Mode B + `neg_ext_coco`（`--no-erased-neg`），彻底弃用 XJTLU `neg_erased_*`。
- **取舍**：`rmuc` 与 COCO 引入与真实赛场不同的背景域，可能略增全图语义域差距（DINOv2 全图 `MMD² = 0.0673`），但换取了严格零漏标毒化的背景抑制效果。

---

## ADR-02：大小装甲板双峰采样、不拆大小头、禁止 `backfill` 小换大

- **背景与证据**（详见 `results/dino_audit_summary.json`、`docs/log.md` §14）：
  - `XJTLU` 原始 `classes.txt` 无大小板标签；`SZU` 在后处理硬编码 `class_id == 1 || 7` 为大板；`HEBUST` 拆分 `s0/s1` 头。
  - `PlanA2_8k`（仅小板 `0.135 m` 训练）在 `HEBUST coord` 检出的大板（`coord_BIG_s1`，`diag_p50=94.1 px`）上召回仅 **`44.4% (20/45)`**，且无法自过滤大板（`conf_p50=0.055`, `conf_p90=0.830`）。
  - 斜视大板 2D `W/H` 会跌至 `2.28–2.96`（如 `4275.jpg = 2.28`），因此**不能用 `W/H <= 3.0` 作为大板过滤条件**，更不能按 2D `W/H` 反向判定小板。
- **决策**：
  - 不拆大小板检测头（赛场同一车号只出现一种板宽），在 3D 渲染端直接使用 `blender/armor_big.blend`（`0.230000 × 0.055591 m`, `W/H=4.1374`，与 `armor_A_B1_red.blend` 共用规范与材质槽）按比例采样大/小板，不拉伸数字。
  - **严格禁止硬编码视频帧号区间**（如 `3600–4304`）进入训练或过滤逻辑；如需切片诊断，使用外部检测器动态分桶。
  - **已从 `ses_d3dbf4686ffd7kPUBVHSOvUTcO` 确认的类别与颜色配比**：
    - 加入 `1` 号英雄，采用**全 7 类均等采样**（`--uniform-7cls`，每类 `≈ 14.3%`），取消早期 `no3_prob=0.40` 偏斜；
    - 颜色 / 发光态设为 **`red 35% / blue 35% / gray_off 30%`**（`--off-prob 0.30`），应对实拍不发光板类别跳动与角点抖动问题；
    - `no3/no4` 尺寸按 **`--big-prob 0.30`**（小 `65–75%` / 大 `25–35%`）双峰混合；`no1` 固定大板，`sentry/no2/outpost` 固定小板。
- **踩坑复盘**：
  1. **`load_big_armor_rig` 未刷新 depsgraph（已修复）**：`link` 大板对象后未调 `bpy.context.view_layer.update()`，导致 4 个 `Armor.KP.*` 的 `matrix_world` 全为 `0`。已补刷新、局部坐标回退与跨度断言（`>= 0.15 m`）。
  2. **`backfill_jitter` 小板强换大板错位（2026-12-30 `PlanA3_4000` 审计，已修复）**：`backfill_jitter` 中曾有 **`660 / 2,315 (28.5%)`** 把原图小装甲（`0.135 m`）直接套用小板 PnP 位姿强换为大装甲（`0.230 m`，宽 `1.70×`），重投影偏差从 **`small = 0.01 px`** 飙升至 **`big = 21.03 px`（最大 `116.5 px`）**。
     - **已落地修复**：`backfill_jitter` 强制 `is_big=False` 且 `allow_no1=False`，在 `free_pose`/`rmuc_free_pose` 动态补偿 `no1_weight` 保持全局 7 类均衡。`smoke_v3` 实测 `bf_no1=0`、`bf_big=0`、`backfill_jitter small mean=0.049 px`。

---

## ADR-03：4 板刚体簇（无外壳）必须同步运动模糊与遮挡校验

- **背景**：纯单板渲染缺乏自遮挡和多板共现场景；按项目约束不引入机器人外壳/底盘，仅绑定 4 块装甲板（法向与 `-Z` 锐角 `75°`、非灯条边与 `XY` 平面 `<5°`、`XY` 投影对齐 `±X/±Y ±5°`）。
- **踩坑复盘**：
  1. **`v3b_fp_1194` 四元数写入顺序错误（已修复）**：`place_four_plate_cluster` 在切换 `rotation_mode = "QUATERNION"` 之前写入 `rotation_quaternion`，Blender 按默认 `"XYZ"` 忽略四元数导致 `matrix_world` 误差达 `2.40`、附板画面与标注严重错位。已改为先设 `"QUATERNION"` 并加 `max_diff < 1e-4` 断言。
  2. **附板在运动模糊时静止（2026-12-30 审计，已修复）**：`blender_render_3d_backfill.py` 此前先对主板写入 `1/2/3` 帧运动模糊关键帧，随后才静态摆放 3 个 `clones`。
     - **已落地修复**：所有可见 `clones` 与主板按同一 `m_rel = mf_prim @ inv_base_mat` 同步写入 `1/2/3` 帧线性关键帧（`smoke_v3` 实测 `8/14 = 57.1%` 含附板渲染开启 `use_mb=True`，拖影方向完全同步）。
  3. **附板缺少遮挡判定（2026-12-30 审计，已修复）**：仅靠法向点积与宽高阈值导致被遮挡附板仍保留 GT 框。
     - **已落地修复**：在遮挡物就位后，基于显式可见对象执行 5 点 `obj.ray_cast`（中心 + 4 内缩 20% 角点），要求中心可见且 `>= 4/5` 未遮挡，且 4 角点在 `[-0.02, 1.02]` 内（`smoke_v3` 实测保留附板均为 `vis_rays=5`）。
  4. **跨 Pass 4 板簇附板覆盖同帧其他装甲板（2026-12-30 `smoke_v3` 用户复查 `bf_2011` 发现，已修复）**：在多目标帧 `bf_2011` 中，`armor[1]`（右槽位 `c1v4`）生成的 4 板簇附板直接盖到了先贴入的 `armor[0]`（左槽位 `c2v0`）上，而 `c2v0` 因被高亮 `"4"` 覆盖反而在对比度检查中被保留为错误 GT 框。
     - **已落地双层修复**：(1) `blender_render_3d_backfill.py` 在 `backfill_jitter` 多槽位帧禁用 `use_multi_plate`，并在 `free_pose`/`rmuc` 中检查全部 3 个附板投影框是否与同帧其他装甲板（预留大板 `1.75×` 边界）重叠；(2) `pure_synth_v2.py` 在合成端按实际渲染 RGBA 掩膜做跨 pass 防覆盖校验（后续 pass 掩膜覆盖前面任一目标 `>20%` 面积即整帧丢弃并记入 `cross_pass_occ`）。复测 `smoke_v3` 达到 **`Overlapping armor pairs (IoMin > 0.05) = 0`**，且额外捕获 `cross_pass_occ = 1`。

---

## ADR-04：并集扩域（Union Expansion）与 HikRobot 成像链路

- **背景与证据**：
  - DINOv2 + 光度直方图审计（`results/dino_audit_summary.json`）：合成 `contrast = 80–88` 明显低于真实 `127–139`；`sat_frac = 0.12` 低于真实 `0.16–0.26`；合成 `bg_lum = 60–69` 发灰长尾较重；`R4_miss`/`B4_miss` 的 `1-NN` 余弦距离显著大于命中样本。
  - `thirdparty/hikrobot/hikrobot.cpp` 实机链路：`PixelType_Gvsp_BayerRG8` → `cv::cvtColor(..., cv::COLOR_BayerRG2RGB)` 双线性解码、`BalanceWhiteAuto = CONTINUOUS`、手动曝光/增益、**全局快门（无 rolling shutter）**、`150 fps`。
- **决策**：
  - 采用**并集扩域**（用户明确要求：“不要从一种方式转到另一种方式，而是要随机化，都要有，去扩大他的域”）：保留原分布区间并向外扩到目标真实域（贴纸对比度/黑电平、暗/常/亮三桶曝光、深蓝紫到电光青蓝灯条、紧/松 `led_spatial_mask`、`hikrobot_prob=0.55`），避免窄区间硬替换导致旧域回归。
  - 不模拟 rolling shutter。
- **踩坑复盘**：
  1. **OpenCV `COLOR_BayerRG2RGB` 命名陷阱（已验证修复）**：OpenCV 中 `COLOR_BayerRG2RGB` 实际按 BGGR 规则解码，对 RGGB 打包的 `bayer` 数组直接输出 **BGR**。实测纯红输入 BGR `(0,0,255)` 经 `COLOR_BayerRG2RGB` 输出 `[0,0,255]`，而 `COLOR_BayerRG2BGR` 会交换成 `[255,0,0]`。切勿在之后再做 `RGB→BGR` 转换。
  2. **重噪点先于去马赛克引发彩色雪花伪影（已修复）**：此前 `25%` 概率 `noise_mult *= 1.8–3.2` 注入在 `BayerRG8` 双线性去马赛克之前；已收紧为 `18% × 1.20–1.85` 并将 `chroma_scale` 由 `0.75` 降至 `0.45`。
  3. **畸变逆映射精度偏差（已修复）**：在畸变坐标 `(xd, yd)` 处直接除以 `1 + k1·rd² + k2·rd⁴`（近似逆映射）在角落 `k1=-0.18` 时与正向 GT 映射偏差 **`2.43 px`**；改用 6 次不动点迭代后实测最大误差 **`0.0004 px`**（2 次迭代仍残余 `1.10 px`）。

---

## ADR-05：合成后可见性过滤不得误杀熄灭灰板

- **背景**：用户抽查 `debug_fp4986.jpg` 指出极端侧视下左侧板已不可辨认图案却仍被标注，因此引入三层可见性门控（采样 `yaw/R[2,2]` 收紧 + 附板尺寸/AR 阈值 + 合成后 `check_armor_pattern_visible`）。
- **踩坑复盘（2026-12-30 `PlanA3_4000` 审计，已修复）**：
  - 4,000 帧实测 **`dropped_frames_vis = 513 (12.8%)`**、`dropped_extra_vis = 68`；抽查发现大量肉眼可辨的**熄灭灰板**因 `min_contrast = 16.0` 过严被误杀。
  - **已落地修复**：对 `target_color == 2` 将 `min_contrast` 放宽至 `8.0`，并在 `*_stats.json` 中记录按颜色/原因分桶丢弃统计（`smoke_v3` 实测 `dropped_frames_vis_by_color = {"0": 2, "1": 2, "2": 0}`）。
- **决策**：对 `target_color == 2`（灭灯灰板）使用更宽松的对比度阈值，并记录按颜色/轨道分桶的丢弃统计，确保不引入隐性类别偏斜。

---

## ADR-06：训练与验证开关解耦、评估口径冻结

- **踩坑复盘（2026-12-30 `PlanA3_4000` 审计，已修复）**：
  - `pure_synth_v2.py` 此前将训练用的 `--no-ar-filter` 一并作用到验证集（`args.val_max_ar = 99.0`），导致 `val_kept` 从 `760` 变为 **`866`**；已移除该联动覆盖（`smoke_v3` 实测 `val_kept = 760`）。
  - `tmp/run_plan_a3_4000_local.sh` 与 `tmp/run_plan_a3_remote.sh` 已补充 `ds_clean_val_full`（`3,022` 张）评测并保留 `ds_clean_val_763` 作为历史横比切片。
- **决策**：
  - 训练侧 `--no-ar-filter` 与验证侧 `--val-max-ar` 必须彻底解耦；冻结训练期验证集口径以保证跨版本 `best.pt` 可横比。
  - 离线终评统一使用完整 `ds_clean_val_full`（`3,022` 张）双切片，并补充 `hikrobot_raw.mp4` / `hikrobot_raw1.mp4` 实拍回放指标。

---

## ADR-07：C++ OpenVINO 部署脚本约定（`deploy/`）

- **架构**：参考深大 `thirdparty/26_NNDeployment_Lib_and_Detection_Models` 的 `NNdeployment` / `NNDetector`，使用 OpenVINO `PrePostProcessor` + `async` 双缓冲帧队列对齐 + `DualPoseHead [1, 26, 8400]` 后处理（per-class NMS `0.5` + `IoMin >= 0.6`）。
- **脚本约定**：
  - `deploy/run.sh` 使用默认配置 `deploy/config/deploy.json`，不传 `--out` 时按 `<来源>_<模型名>_YYYYMMDD_HHMMSS.mp4` 自动命名。
  - **不做防抖 / 平滑后处理**（用户明确要求：“部署端不要防抖，就展现真实效果”）：不添加 EMA / One-Euro 滤波或多帧类别/颜色投票，保证实测视频真实暴露模型抖动与跳变。
- **踩坑复盘**：
  1. **MVS SDK 动态库版本冲突（已修复）**：`deploy/CMakeLists.txt` 早期优先链接 `thirdparty/hikrobot/lib/amd64/libMvCameraControl.so`，与系统 `/opt/MVS/lib/64`（MVS `4.6.1.3`）冲突导致 `MV_E_RESOURCE 0x80000006` 枚举不到 `2bdf:0001`。已改为优先使用 `/opt/MVS/include` 和 `/opt/MVS/lib/64`。
  2. **MV-CS016-10UC 硬件增益上限（已修复）**：实测该相机增益范围为 `[0, 16.9807]`，传 `45` 报 `0x80000102`。已在 `hikrobot_camera.cpp` 增加范围检查与自动 clamp，并将 `deploy/config/deploy.json` 设为 `gain: 16.9`。
  3. **`deploy/run.sh` 的 `set -u` 崩溃（已修复）**：`/opt/intel/openvino_2024/setupvars.sh` 第 152 行引用未绑定的 `python_version`，直接 `source` 会退出。已在 `source` 前后包裹 `set +u` / `set -u`。
  4. **`setupvars.sh` 会 `shift` 调用方 `$@`（已修复）**：`setupvars.sh` 第 20/25/31 行直接消费位置参数，不隔离会导致 `--video ...` 被清空并意外回退到 `--camera`。已在 `source` 前保存 `ORIG_ARGS=("$@")` 并 `set --`，结束后恢复。
- **已知环境限制**：本机 OpenVINO 2024.6.0 `CPU` 正常，`GPU` 报 `no supported devices found`（需排查 OpenCL / `/dev/dri/renderD*` 权限）。

---

## ADR-08：回归灯条 4 角点 vs 数字/图案特征点（PnP / EKF 能观性）

- **背景**：来自 `ses_d3dbf4686ffd7kPUBVHSOvUTcO` `[151]`–`[152]` 讨论——相比灯条，用数字/图案特征点或整板信息回归是否更好，对后端估计器能观性有何影响。
- **结论**：
  - **不以数字/图案笔画点替代灯条 4 角点**：单帧 PnP 偏航噪声满足 σ_yaw ∝ (z·σ_u) / (f·b·cos(yaw))。数字特征点横向基线 b 远小于灯条间距（`135/230 mm`），`1` 号甚至近似竖线，会导致单帧 yaw 近乎不可观；且 7 类数字拓扑各异，会破坏 Pose 回归头权重共享。
  - **“用整板信息回归”与“回归灯条 4 角点”并不矛盾**：YOLO DualPose 感受野已覆盖整块装甲板与护甲框；保持灯条中心线 4 端点统一监督，同时靠提高 `gray_off`（`30%`）和遮挡样本比例，使网络在灭灯/遮挡时借助整板与数字透视自动推理角点。

---

## 已对齐配置与唯一待确认差异

### 已确认配置（无需再问）

| 参数项 | 已确认取值 | 来源 |
| :--- | :--- | :--- |
| `--uniform-7cls` | 启用（含 `1` 号，7 类均等 `~14.3%`） | 用户明确要求“1号也加入、所有类别数据量类似” |
| `--off-prob` | `0.30`（红 `35%` / 蓝 `35%` / 熄灭 `30%`） | 会话 `[81]` 确认 |
| `--big-prob` | `0.30`（`no3/no4/base` 混合） | 会话 `[81]` 确认；修复后仅作用于 `free_pose` / `rmuc_free_pose` |
| `base (tveh=6)` 尺寸 | **小/大混合** | 用户 2026-12-30 拍板（“base大小混合”） |
| 域随机化原则 | 并集扩域（保留原分布并向外混合） | 用户明确要求“扩域不换域” |
| 部署端防抖 | **不启用**（展现模型真实抖动/跳变） | 用户明确要求 |
| 训练规模与并发 | 本地 `4k` + 远程 4090 并发 `8k + 16k` | 用户明确要求（注意监控 24GB VRAM） |
| 评测切片 | `ds_clean_val_full` 双切片 + `hikrobot_raw/raw1` 回放 | 会话 `[81]` 确认 |

### 审计发现的 7 项实现 Bug（已修复）
1. `clones` 同步写 `1/2/3` 帧运动模糊关键帧（修 `62.0%` 静止附板）；
2. `backfill_jitter` 禁止小板强换大板（并排除 `no1`，在 `free_pose`/`rmuc` 动态补偿 `no1_weight` 保持全局 7 类均衡，消除 `21.03 px` 重投影错位）；
3. `extra_plates` 移到遮挡物摆放后，增加 5 点 `obj.ray_cast` 可见性校验（避开 `scene.ray_cast` 忽略 `hide_render` 的陷阱）并收紧 4 角点在画面内；
4. 收紧 `BayerRG8` 前重噪点桶（`25% × 1.8–3.2` → `18% × 1.2–1.85`，`chroma_scale 0.75 → 0.45`）；
5. `check_armor_pattern_visible` 对 `gray_off (c=2)` 放宽 `min_contrast`（`16.0 → 8.0`），并输出按颜色分桶丢弃统计；
6. 解耦训练 `--no-ar-filter` 与验证 `--val-max-ar`（保持 `val_kept=760` 可比基准）；
7. `apply_hikrobot_pipeline` 畸变逆映射改用 6 次不动点迭代（角落误差 `2.43 px → 0.0004 px`，2 次迭代实测仍残余 `1.10 px`）。

---

## ADR-09：三层 Hydra 解耦管线（`PlanA3c`）、无硬 `yaw` 视线判据与终图后 v2 门控

- **背景与审计证据（2026-12-30 `PlanA3b_8000` 复盘）**：
  - `PlanA3b_8000_MuSGD` 相比 `PlanA3_8000_MuSGD` 显著退化：`763 Box mAP50` `0.6722 → 0.5740`，`B3/R3@0.25 F1` `0.6632 → 0.6120`，`colAcc` **`0.9843 → 0.8286`**（`val/color_loss` 卡在 `0.206@74` vs `0.055`）。
  - 根因排查确认 4 处结构性冲突：
    1. **重复注入退化（双 ISP）**：`pure_synth_v2.py` / `synth_3d_backfill.py` 在前景融合层与相机 ISP 层重复叠加白平衡抖动（`wb_bgr` + `[0.92,1.08]` + `±16%`）、黑电平抬升（`0–32` + `0–6`）、噪声与模糊，导致 `render_rgba` 贴纸被双重压暗/偏色；
    2. **可见性门控时序错误**：旧门控 `check_armor_pattern_visible` 跑在 `apply_dark_high_gain_dr()` 压暗之前，且用僵硬平均模板 `m_obs < 0`（会误杀 `fp_146_r2` `NCC=+0.947`、`fp_241` `NCC=+0.924` 与弹丸遮挡板 `bf_830`）与绝对 `R−B` 阈值（会误杀强蓝底光红板 `fp_1902`）；
    3. **正负样本 ISP 不对称**：负样本（`rmuc` / `coco`）未经过 `apply_hikrobot_pipeline`（无畸变、无 AWB、无黑电平、无 `BayerRG8` 去马赛克），仅 50% 经过暗场高增益；
    4. **硬编码欧拉角 `yaw` 上限失真**：实测 `render_meta.json`（`n=8,000`）中 `|yaw_atan2 - arccos(cos_los)|` 最大相差 **`70.33°`**（例：`fp_599_r2` `yaw=0.5°` 但真实入射角 `70.8°`）；近距大斜角 `bf_1887`（`z=0.50 m, cos_los=0.123, 入射角 82.9°`）在 640 下仍有 `d_perp=22.5 px, eh=65.1 px`，而远距 `bf_4752`（`z=4.39 m, cos_los=0.147`）仅 `d_perp=2.9 px, eh=7.9 px`。硬 `yaw <= 62°`、`R[2,2] > 0.34`、`cos_view >= 0.40`、`ear >= 0.70` 会错杀近距/大板斜视有效样本。
- **决策**：
  1. **三层 Hydra 配置解耦**（不动旧脚本 `tools/pure_synth_v2.py`、`tools/synth_3d_backfill.py`、`tools/blender_render_3d_backfill.py`）：
     - **Layer 1 (`priors`)**：3D 渲染先验与采样。本轮 `PlanA3c_8000` 复用 `PlanA3b_8000` 已有的 `8,000` 帧干净 Cycles 渲染（`render_rgba` + `erased_bg`、`13,547` 主板 + `1,413` 附板、`cos_los` 已覆盖至 `0.085`）做严格同源消融；后续若重新跑 Blender 渲染，自由位姿在**前向半球**（`cos_los > 0`）连续采样，移除硬 `yaw` / `R[2,2]` / `cos_view >= 0.40` / `ear >= 0.70` 截断。
     - **Layer 2 (`fusion`)**：纯前景光学融合（中调对齐、柔和环境色 tint、HDR 白芯 + 彩色 bloom、轻微色散、单次 PSF 模糊、AO 接触阴影、边缘溢色），**禁止在此层做相机级 WB、黑电平或传感器噪声**。
     - **Layer 3 (`camera_isp`)**：统一单次物理顺序全局快门 ISP，**100% 正负样本完全对称**：`径向畸变 (k1, k2, 6次不动点逆映射) → 可选单次散焦 → 曝光缩放 (4/6 常规/扩域切分) + 轻 LED 肩部 → 单次连续 AWB → 单次黑电平 + 散粒/读出噪声 → BayerRG8 去马赛克 → JPEG 往返`。
  2. **终图后第一性原理可见性门控 v2**（[visibility_gate.py](file:///home/coffee/armor_learning/tools/visibility_gate.py) + [first_principles.yaml](file:///home/coffee/armor_learning/configs/visibility/first_principles.yaml)）：在**最终解码 JPEG 的 `imgsz=640` 张量分辨率**上校验：
     - **几何前门（无硬 `yaw` / `cos_los` 上限）**：
       - 真实正面视线：`cos_los = n_cam · (-t_cam / ‖t_cam‖) > 0.0`（仅剔除物理背面）；
       - 正面绕向一致：OpenCV y 向下坐标系 CCW `[lt, lb, rb, rt]` 满足 `signed_area < -1e-3`（已验证 `7,176/7,176` 终图标签 `0` 例违反）；
       - 瑞利采样下限：`d_perp_640 = |signed_area_640| / eh_640 ≥ 3.0 px`、`eh_640 ≥ 4.0 px`（大板/近板自动允许更斜视角，远板/小板自动收紧），并叠加 3D 渲染阶段 5 点 `obj.ray_cast` 自遮挡与合成端 `cross_pass_occ > 20%` 检查。
     - **数字信号保持度（替代 `m_obs` 平均模板）**：将装甲板自身干净 `render_rgba` 按畸变后最终角点单应性对齐，做 3 步 MAD-IRLS 鲁棒仿射拟合 `y ≈ a·x + b`（自动剔除弹丸/局部眩光离群点），要求 `inlier_frac ≥ 0.45`、`ncc_inlier ≥ 0.35`、`fisher_z ≥ 3.0`、`snr_inlier ≥ 0.55`。
     - **背景相对色差 SNR（灭灯灰板豁免）**：在收窄的灯条采样带（`bar_band_ratio=0.08`, `top 15%`）上取 `z_col_eff = max(z_col_abs, z_col_rel) ≥ 2.5`，其中参考色偏取自板外圈非灯条未饱和像素（避免灯条自身 bloom 污染）。
- **验证基线（2026-12-30 `400` 组同源原型）**：
  - `PlanA3b`（旧双 ISP）通过 v2 门控 **`323/400 (80.75%)`**（数字失败 `63`、中位 `ncc=0.908`、`snr=2.557`）；
  - `PlanA3c`（三层单次 ISP）通过 v2 门控 **`384/400 (96.0%)`**（数字失败 **`4`**、中位 `ncc=0.975`、`snr=5.160` 翻倍）；
  - 全量 `PlanA3b_8000`（`7,176` 张）v2 门控救回 `bf_830 / fp_146_r2 / fp_241 / fp_1902 / fp_1084`，仍精准拦下纯雪花/眩光 `bf_2178 / bf_5454 / bf_6508 / bf_5722 / rmuc_00763 / fp_2307`。
- **代码位置**：`configs/visibility/first_principles.yaml`、`configs/synth/plan_a3c.yaml`、`configs/synth/plan_a3c_build.yaml`、`tools/visibility_gate.py`、`tools/eval_visibility_criteria.py`、`tools/proto_plan_a3c.py`、`tools/build_plan_a3c.py`。

## ADR-10：`PlanA3f_8000` 纯 sim-to-real 四层合成管线定稿与可视化总览

- **可视化总览图**：![PlanA3f_8000 合成管线总览](../results/figures/10_synthetic_pipeline_overview.png)
  - 图内展示了真实中间帧 `fp_4455`（蓝 4 号、`free_pose`）从 Layer 1 到 Layer 4 的逐层像素演变、三类对称 ISP 负样本、`ISP Residual |L3 - L2| × 3` 残差图，以及 `ds_plan_a3f_8000` 的真实数据漏斗、构成比例与视角保留率。
- **管线结构（`data_pipeline/`，配置：`configs/synth/plan_a3f_build.yaml`）**：
  1. **Layer 1（3D 渲染先验）**：干净背景 `erased_bg` + Blender Cycles 无光晕 `render_rgba`（来自 `free_pose`、`backfill_jitter`、`rmuc_free_pose` 三条轨迹）。
  2. **Layer 2（前景光学融合，`layer2_fuse_armor_pass`）**：
     - 贴纸中调对齐场景 `p90`（`wb_soft_scale_lit=wb_soft_scale_off=0.0`，不碰相机级白平衡/黑电平/底噪）；
     - 亮灯（`R/B`）：恢复自然 HDR 白芯与双尺度彩色 bloom（`core_tint_boost_range=[0,0]`、`lit_bar_chroma_clean_range=[0,0]`）；
     - 熄灯（`G`）：破除亮度捷径——`off_neutralize_prob=1.0` + 零均值对称色偏 + 宽域中性反光条（`off_bar_sheen_prob=0.65`、`[0.05, 1.35]` / tail `[0.50, 2.40]`）；
     - 轻微色差 CA（`ca_max_px=0.85`）→ 单次前景 PSF 模糊 → AO 接触阴影 + 边缘溢色。
     - 多 pass 时执行跨 pass 遮挡检查（后层 alpha 覆盖前层目标 `> 20%` 则丢弃整帧）。
  3. **Layer 3（单次物理全球快门 ISP，`layer3_camera_isp_multi`，正负 100% 对称）**：
     - 常规桶 **`40%`** / 长尾桶 **`60%`**，严格按物理顺序执行一次：
       1. 径向畸变（`p=0.45`, `k1∈[-0.18, 0.08]`, `k2∈[-0.04, 0.04]`）+ 6 次不动点逆映射 + GT 4 角点精确前向映射；
       2. 可选全局失焦（`p=0.20`, `σ∈[0.25, 0.65]`）；
       3. 曝光 DR（常规 `[0.65, 1.15]` / 长尾对数均匀 `[0.12, 1.25]`）+ LED 保护（`0.90`）与压制肩部（`p=0.45`, `[1.05, 1.28]`）；
       4. 单次连续 AWB 抖动（常规 `±5%` / 长尾 `±12%`）；
       5. **传感器底噪**（位于 `BayerRG8` 之前）：黑电平抬升（常规 `[0, 6]` / 长尾 `[0, 14]`）+ 散粒噪声（`k=0.18`）+ 读出噪声（常规 `[0.3, 1.2]` / 长尾 `[0.6, 2.2]`），按 `inv_s = min(1/sqrt(max(exp, 0.12)), 2.8)` 随暗场高增益放大，色度噪声占比压至 `0.25`（亮度主导，抑制彩色雪花）；
       6. `BayerRG8` 镶嵌 → `COLOR_BayerRG2RGB` 双线性去马赛克；
       7. JPEG 编码/解码往返（`q∈[78, 96)`）。
  4. **Layer 4（终图后第一性原理可见性门控 @640，`data_pipeline/visibility_gate.py`）**：在最终解码 JPEG 上同时校验几何（`cos_los>0`、逆时针绕序、`d_perp_640>=3.0px`、`eh_640>=4.0px`）、数字（IRLS 内点 `>=0.45`、`NCC>=0.35`、`Fisher-z>=3.0`、`SNR>=0.55`）与颜色（相对背景色差 SNR `z_col_rel>=2.5`，`gray_off` 上限 `max_z_col_gray_rel=5.5`）。
- **负样本池（纯 sim-to-real，零实机误检回灌，全部过同一 Layer 3 ISP）**：
  - `rmuc` 干净场帧 **`800`** + `coco/imagenet` **`800`** + `procedural_hard_negs.py` 程序化假板结构 **`400`**（排除装甲板数字 `0..6` 的非装甲字母、箭头、单条、非平行双条、螺钉、方框等）= **`2,000`**。
- **数据集实测统计（`ds_plan_a3f_8000`）**：
  - 输入 `8,000` 帧 → 保留正样本 **`6,888` 帧（`86.1%`）**、丢弃 `1,112` 帧（`color 703` / `digit 234` / `geom 167` / `cross_pass_occ 8`）；
  - 保留实例 **`12,371`**（`big=2,930 / small=9,441`；`R=4,478 / B=4,525 / G=3,368`）；正样本来源 `free_pose=3,117` / `backfill_jitter=2,400` / `rmuc_free_pose=1,371`；
  - 极斜视角 `cos_los ∈ (0.0, 0.2]` 仍保留 **`52%`**（`15/29`），全局中位 `NCC=0.981`、`SNR=5.967`、`z_col_eff_lit=11.99`；
  - 最终训练集 **`8,888`** 张（`6,888 + 2,000`），验证集 **`760`** 张。
- **代码位置**：`data_pipeline/build_plan_a3c.py`、`data_pipeline/visibility_gate.py`、`data_pipeline/procedural_hard_negs.py`、`configs/synth/plan_a3f_build.yaml`、`configs/visibility/first_principles.yaml`、`results/figures/10_synthetic_pipeline_overview.png`。
