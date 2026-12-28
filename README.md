rm装甲板深度学习方法探索工作区

## Blender 小装甲板标注

`blender/armor_A_B1_red.blend` 中 `Part` 下的四个球形空物体按 `Armor.KP.TL → BL → BR → TR`（左上、左下、右下、右上）投影。两套工具的小装甲板 SVG 均为 557 × 516，左右锚点位于两边，纵坐标为 143.26、372.74。映射到 135 × 125 mm 贴纸正面后，点距为 135 × 55.59 mm。需要重置时在 Blender 中运行 `tools/place_armor_anchors.py` 并保存。

```bash
blender -b blender/armor_A_B1_red.blend --python-exit-code 1 -P tools/render_sim_batch.py -- --out tmp/sim --num 36
```

批量渲染期间临时旁路镜头畸变，以匹配相机投影。`images/` 为图片，`meta.json` 保留像素坐标；同名 TXT 使用左上原点归一化坐标，`labels_at/` 为 `颜色 类别 八个坐标`，`labels_rm/` 为 `八个坐标 类别 颜色`。当前贴纸固定为小装甲 3 号，蓝 0、红 1。

## 统一图片识别脚本

`tools/recognize_all.py` 会用 thirdparty 中的全部 9 个模型对任意图片跑推理并输出可视化结果：

```bash
# 依赖（一次性）
pip install onnxruntime "numpy<2" openvino

# 单张图片 / 整个目录
python3 tools/recognize_all.py /path/to/image.jpg --out outputs/my_test
python3 tools/recognize_all.py /path/to/images_dir --out outputs/my_test

# 只跑部分模型 / 覆盖置信度阈值
python3 tools/recognize_all.py img.jpg --models armor-ulm-640,nn-v8n-armor --conf 0.4
```

输出：`<out>/<图片名>/<模型key>.jpg`、`<out>/<图片名>/grid.jpg`（全部模型对比）、`<out>/summary.json`（像素坐标检测结果与耗时）。
