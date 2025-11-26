工业零件检测数据集
bearing - 轴承
bolt - 螺栓
flange - 法兰
gear - 齿轮
nut - 螺母
spring - 弹簧
yolo格式，120轮map0.9

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6e1f97065d9c47c6b66254aeb013c4c7.png)


| 数据集属性         | 详情                                      |
|--------------------|-------------------------------------------|
| 总类别数           | 6                                         |
| 类别名称           | bearing（轴承）、bolt（螺栓）、flange（法兰）、gear（齿轮）、nut（螺母）、spring（弹簧） |
| 标注格式           | YOLO 格式（每张图像对应 `.txt` 标注文件） |
| 训练轮数（epochs） | 120                                       |
| mAP（平均精度）    | 0.90（即 90%）                            |
| 模型性能评价       | 训练效果很好                              |

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8fa1d23eb55748a48be36755447e53ad.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/934f1f83cf7a434f9de25f42b80fda12.png)


1. **环境配置**  
2. **数据集准备（YOLO格式）**  
3. **训练代码（调用官方预训练模型）**  
4. **推理与可视化**  
5. **部署简易检测系统（命令行 + Python 脚本）**

---

## ✅ 一、环境配置

### 1. 安装依赖（推荐使用 Python 3.8+ 和 CUDA）
```bash
# 创建虚拟环境（可选但推荐）
python -m venv yolov8_env
source yolov8_env/bin/activate  # Linux/macOS
# 或 yolov8_env\Scripts\activate  # Windows

# 安装 PyTorch（根据你的 CUDA 版本，参考 https://pytorch.org）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8
pip install ultralytics
```

> ✅ 验证安装：
```python
from ultralytics import YOLO
print("YOLOv8 安装成功！")
```

---

## 📁 二、数据集准备（YOLO 格式）

### 目录结构示例：
```
industrial_parts/
├── images/
│   ├── train/
│   ├── val/
│   └── test/ (可选)
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── parts.yaml
```

### `parts.yaml` 配置文件内容：
```yaml
# parts.yaml
path: ./industrial_parts      # 数据集根目录
train: images/train           # 训练图像路径
val: images/val               # 验证图像路径

nc: 6                         # 类别数量
names: ['bearing', 'bolt', 'flange', 'gear', 'nut', 'spring']  # 类别名称（顺序必须与标注 class_id 一致）
```

> ⚠️ 注意：  
> - 每张图像 `xxx.jpg` 对应一个 `xxx.txt` 标注文件；  
> - 标注格式：`class_id center_x center_y width height`（归一化到 [0,1]）；  
> - `class_id` 从 0 开始，对应 `names` 列表索引。

---

## 🚀 三、YOLOv8 训练代码（Python）

```python
# train_industrial_parts.py
from ultralytics import YOLO
import os

# 1. 加载官方预训练模型（YOLOv8n/s/m/l/x 可选）
model = YOLO('yolov8n.pt')  # 推荐从 yolov8n 开始，速度快；若需更高精度可用 yolov8m 或 yolov8l

# 2. 开始训练
results = model.train(
    data='industrial_parts/parts.yaml',   # 数据配置文件路径
    epochs=120,                           # 训练轮数
    imgsz=640,                            # 输入图像尺寸（可设为 416/640/1280）
    batch=32,                             # 批大小（根据 GPU 显存调整，如 16/32/64）
    name='industrial_parts_yolov8n',      # 实验保存目录名
    device=0,                             # 使用 GPU 0（多卡可用 [0,1]，CPU 用 'cpu'）
    workers=8,                            # 数据加载线程数
    patience=20,                          # 早停耐心值（验证指标不再提升时停止）
    save=True,                            # 保存 best.pt 和 last.pt
    exist_ok=True,                        # 允许覆盖同名实验
    optimizer='AdamW',                    # 优化器（可选 SGD/Adam/AdamW）
    lr0=0.01,                             # 初始学习率
    lrf=0.01,                             # 最终学习率（lr0 * lrf）
    augment=True                          # 启用默认数据增强（mosaic, flip, HSV 等）
)

print("✅ 训练完成！模型保存在：", results.save_dir)
```

> 💡 提示：  
> - 若 mAP 达到 0.9，说明数据质量高、类别区分度好；  
> - 可通过 `tensorboard --logdir runs/detect` 查看训练曲线。

---

## 🔍 四、推理与可视化

### 1. 单图推理（Python）
```python
# infer.py
from ultralytics import YOLO

# 加载最佳模型
model = YOLO('runs/detect/industrial_parts_yolov8n/weights/best.pt')

# 推理单张图像
results = model('test_image.jpg', conf=0.5)  # 置信度阈值 0.5

# 显示结果（弹出窗口）
results[0].show()

# 保存带框图像
results[0].save(filename='output.jpg')

# 获取检测结果（用于后续处理）
boxes = results[0].boxes  # 包含 xyxy, conf, cls 等属性
for box in boxes:
    cls_id = int(box.cls.item())
    conf = box.conf.item()
    xyxy = box.xyxy.tolist()[0]
    print(f"类别: {model.names[cls_id]}, 置信度: {conf:.2f}, 坐标: {xyxy}")
```

### 2. 视频/摄像头实时检测（可选）
```python
# 实时摄像头检测
model = YOLO('best.pt')
model.predict(source=0, show=True, conf=0.5)  # source=0 表示默认摄像头
```

---

## 🖥️ 五、构建简易检测系统（命令行 + 脚本）

### 方法 1：使用命令行（无需写代码）
```bash
# 训练
yolo train model=yolov8n.pt data=industrial_parts/parts.yaml epochs=120 imgsz=640 batch=32

# 推理（单图）
yolo predict model=runs/detect/industrial_parts_yolov8n/weights/best.pt source=test.jpg

# 推理（整个文件夹）
yolo predict model=best.pt source=images/test/

# 导出 ONNX（用于部署）
yolo export model=best.pt format=onnx
```

### 方法 2：封装为函数（便于集成到系统）
```python
# detect_system.py
from ultralytics import YOLO

class IndustrialPartDetector:
    def __init__(self, model_path='best.pt', conf_thres=0.5):
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres

    def detect(self, image_path):
        results = self.model(image_path, conf=self.conf_thres)
        detections = []
        for box in results[0].boxes:
            cls_id = int(box.cls.item())
            conf = box.conf.item()
            xyxy = box.xyxy.tolist()[0]
            detections.append({
                'class': self.model.names[cls_id],
                'confidence': conf,
                'bbox': xyxy  # [x1, y1, x2, y2]
            })
        return detections

# 使用示例
detector = IndustrialPartDetector('runs/detect/.../best.pt')
dets = detector.detect('sample.jpg')
for d in dets:
    print(d)
```

---

## 📦 六、部署建议

| 场景             | 方案 |
|------------------|------|
| **本地应用**     | 直接使用 `best.pt` + Python 脚本 |
| **Web 服务**     | Flask/FastAPI 封装 `detect()` 接口 |
| **边缘设备**     | 导出为 ONNX/TensorRT，在 Jetson/NPU 上运行 |
| **工业软件集成** | 通过 C++ API（Ultralytics 支持）或 ONNX Runtime |

---

## ✅ 总结

您已拥有：
- 高质量工业零件数据集（6类，YOLO格式）；
- YOLOv8 训练代码（基于官方预训练模型）；
- 推理与系统集成方案；
- mAP@0.5:0.95 = 0.9 的高性能模型。

> 如需进一步优化（如小目标检测、遮挡处理），可考虑：
> - 使用更高分辨率（imgsz=1280）；
> - 添加自定义数据增强；
> - 微调 Anchor 或使用 YOLOv8-seg（实例分割）。

如需完整项目模板（含目录结构、脚本、Dockerfile），也可告知，我可为您生成。
