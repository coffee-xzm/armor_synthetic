# Armor DualPose 部署测试程序

参考深大 `thirdparty/26_NNDeployment_Lib_and_Detection_Models` 的 `NNdeployment` / `NNDetector` 架构实现：
- 使用 OpenVINO `PrePostProcessor` 完成 `BGR u8 NHWC -> RGB f32 NCHW / 255` 预处理。
- 支持 `sync` 与 `async`（`pipeline_delay=1` 双缓冲 + 帧队列对齐，保证异步推理结果与原帧严格对应）。
- 后处理严格对齐 `armor-ulm` `DualPoseHead` 输出 `[1, 26, 8400]`（4 个关键点 `[lt, lb, rb, rt]`、7 类车号、3 类颜色 logit、per-class NMS `0.5` + 包含抑制 `IoMin >= 0.6`）。
- 集成海康威视 USB 工业相机采集（复用 `thirdparty/hikrobot` 的 `BayerRG8` 与参数设置），支持按参考配置录制测试视频。

## 目录结构

- `config/deploy.json`：模型与海康相机配置（默认使用 `PlanA2_8000_MuSGD_best.pt` 导出的 OpenVINO IR FP16 模型）
- `models/PlanA2_8000/`：`PlanA2_8000.xml` / `.bin`（静态输入 `[1,3,640,640]`，输出 `[1,26,8400]`）
- `include/dualpose_detector.hpp`、`src/dualpose_detector.cpp`：推理与帧对齐封装
- `include/hikrobot_camera.hpp`、`src/hikrobot_camera.cpp`：海康相机采集封装
- `src/main.cpp`：离线视频回放 / 实时相机采集与测试视频录制入口
- `outputs/`：录制输出的标注测试视频

## 编译

```bash
source /opt/intel/openvino_2024/setupvars.sh
cmake -S deploy -B deploy/build -DCMAKE_BUILD_TYPE=Release
cmake --build deploy/build -j$(nproc)
```

> 若在未安装海康 MVS SDK 的环境编译，可加 `-DENABLE_HIKROBOT=OFF`。

## 运行与录制测试视频

### 1. 离线视频测试（参考深大中段 10 秒录制）

```bash
source /opt/intel/openvino_2024/setupvars.sh
./deploy/build/armor_deploy_test \
  --config deploy/config/deploy.json \
  --video "thirdparty/26_NNDeployment_Lib_and_Detection_Models/测试视频/装甲板.mp4" \
  --seconds 10 --middle --no-show \
  --out deploy/outputs/szu_armor_PlanA2_8000.mp4
```

### 2. 海康相机实时测试与录制

默认配置（`deploy/config/deploy.json`）：
- `camera_name`: `"hikrobot"`
- `exposure_ms`: `1.8`
- `gain`: `45.0`
- `vid_pid`: `"2bdf:0001"`

```bash
source /opt/intel/openvino_2024/setupvars.sh
./deploy/build/armor_deploy_test \
  --config deploy/config/deploy.json \
  --camera \
  --out deploy/outputs/hikrobot_test.mp4 \
  --out-raw deploy/outputs/hikrobot_raw.mp4
```

按 `q` / `ESC` 或 `Ctrl+C` 停止并完成视频封装。可通过命令行覆盖参数，例如：
`--exposure 0.8 --gain 16.9 --device GPU --infer sync --conf 0.5 --my-color 2 --seconds 30 --no-show`

> `my_color`: `0`=我方红（过滤红）、`1`=我方蓝（过滤蓝）、`2`=保留全部颜色（测试/演示模式）。

## 当前环境说明

- 本机运行 C++ OpenVINO 2024.6.0 时，`CPU` 可直接运行；`GPU` 报 `no supported devices found`（需确认 OpenVINO GPU / OpenCL 驱动及 `/dev/dri/renderD*` 权限）。
- 当前未检测到连接的 `2bdf:0001` 海康 USB 相机，插入相机后即可直接执行 `--camera` 录制。
