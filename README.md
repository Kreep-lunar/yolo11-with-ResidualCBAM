# 基于 ResidualCBAM 改进的 YOLO11 道路缺陷检测

本项目使用 YOLO11 在 RDD2022 道路缺陷数据集上训练目标检测模型，并针对标准 CBAM 注意力模块在深层网络中可能导致有效特征衰减的问题，提出了 **ResidualCBAM** 模块，对 YOLO11 的主干与颈部结构进行了改进。

## 主要工作

1. 使用 RDD2022 公共数据集，按 75:25 划分训练集与验证集，检测 4 类道路缺陷。
2. 通过 OpenCV 对图像叠加随机强度的高斯噪声进行数据增强，模拟暗光环境下摄像机采集的图像。
3. 将 YOLO11 backbone 底层的 `C2PSA` 替换为 `ResidualCBAM`，并在 Neck 的 P3 特征后新增 `ResidualCBAM` 模块。
4. 在参数量、map与召回率等方面对比原始 YOLO11、YOLO11-CBAM 与 YOLO11-ResCBAM。

## 改进效果

![alt text](readme_img/对比1.png) 

![alt text](readme_img/对比2.png) 

![alt text](readme_img/对比3.png) 

![alt text](readme_img/对比4.png)

## 数据集

采用公开数据集 **RDD2022**，选取其中10,000张图片作为数据集，并将训练集与验证集按 **75:25** 划分：

| 划分 | 图像数量 |
| --- | --- |
| 训练集 | 7457 |
| 验证集 | 2382 |

共 4 个类别：

- `longitudinal_crack` 纵向裂缝
- `transverse_crack` 横向裂缝
- `alligator_crack` 网状裂缝
- `pothole` 坑槽

### 数据增强：随机高斯噪声

脚本 [`ultralytics/data-augmentation.py`](ultralytics/data-augmentation.py) 使用 OpenCV 为每张图片叠加标准差在 `[15, 60]` 范围内随机取值的高斯噪声，用于模拟暗光环境下摄像机拍摄的噪声图像：

![高斯噪声示例](ultralytics/noise-example.jpg)

## 模型改进

### ResidualCBAM

ResidualCBAM 参考 ResNet 的残差连接思想，引入可学习的残差权重 $\gamma$（初始化为 0）：

$$
Y = X + \gamma \cdot \mathrm{attn\_out}
$$

最坏情况下 $\gamma = 0$，模块退化为恒等映射 $Y = X$。

实现位于 [`ultralytics/nn/modules/block.py`](ultralytics/nn/modules/block.py) 中的 `ResidualCBAM` 类。

### 结构改动

对应配置文件：[`ultralytics/yolo11-ResCBAM.yaml`](ultralytics/yolo11-ResCBAM.yaml)（对照组：[`yolo11.yaml`](ultralytics/yolo11.yaml)、[`yolo11-CBAM.yaml`](ultralytics/yolo11-CBAM.yaml)）

- **Backbone 第 10 层**：将原 `C2PSA` 替换为 `ResidualCBAM`；
- **Neck**：在 P3 分支的 `C3k2`（第 16 层）之后新增一个 `ResidualCBAM` 模块：

![alt text](readme_img/architecture.png)

## 训练与推理

训练脚本：[`ultralytics/train-V100.py`](ultralytics/train-V100.py)

| 参数 | 取值 |
| --- | --- |
| 模型 | `yolo11-ResCBAM.yaml` / `yolo11-CBAM.yaml` / `yolo11.yaml` |
| epochs | 300 |
| imgsz | 640 |
| batch | 64 |
| optimizer | AdamW |
| lr0 | 0.01 |
| patience | 20 |
| AMP | True |
| workers | 4 |


推理脚本：[`ultralytics/predict.py`](ultralytics/predict.py)

### 实验硬件

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA V100-32GB × 1 |
| CPU | 6 vCPU Intel(R) Xeon(R) Gold 6130 |
| RAM | 25 GB |

## 实验结果

### 训练曲线

![alt text](readme_img/metrics_curve.png)

训练曲线显示 YOLO11 收敛更快，而 YOLO11-ResCBAM 约需 200 轮收敛。但是  YOLO11-resCBAM 曲线更平滑、最终收敛值更高；YOLO11 后期召回率出现下降，存在轻度过拟合。

### 验证集指标（2382 张图像 / 3948 个实例）

| 模型 | 参数量 | GFLOPs | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| YOLO11 | 2,582,932 | 6.4 | 0.555 | 0.483 | 0.500 | 0.236 |
| YOLO11-CBAM | 2,343,512 | 6.1 | 0.556 | 0.473 | 0.496 | 0.235 |
| **YOLO11-ResCBAM** | **2,343,514** | **6.1** | 0.537 | **0.509** | **0.504** | **0.238** |

各类别详细指标（YOLO11-ResCBAM）：

| 类别 | 图像数 | 实例数 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| longitudinal_crack | 735 | 1173 | 0.516 | 0.549 | 0.509 | 0.250 |
| transverse_crack | 572 | 993 | 0.511 | 0.406 | 0.423 | 0.176 |
| alligator_crack | 1005 | 1299 | 0.604 | 0.630 | 0.635 | 0.335 |
| pothole | 310 | 483 | 0.517 | 0.450 | 0.451 | 0.192 |
| all | 2382 | 3948 | 0.537 | 0.509 | 0.504 | 0.238 |

说明：

- 直接插入标准 CBAM 反而会导致 mAP50 由 0.500 下降至 0.496，召回率下降约 1%；
- 改为 ResidualCBAM 后，召回率提升约 2.6%（0.483 → 0.509），mAP50 与 mAP50-95 均略有提升；
- ResidualCBAM 比原 `C2PSA` 更轻量，参数量由 2,582,932 降至 2,343,514（约减少 9.3%），计算量由 6.4 GFLOPs 降至 6.1 GFLOPs；

### 推理速度

输入尺寸 `(1, 3, 640, 640)`，在 RTX 3060 上测试：

| 模型 | 参数量 | 预处理 | 推理 | 后处理 | 帧率 |
| --- | --- | --- | --- | --- | --- |
| YOLO11 | 2,582,932 | 2.3 ms | 7.1 ms | 1.2 ms | 90+ FPS |
| YOLO11-ResCBAM | 2,343,514 | 2.1 ms | 7.2 ms | 1.1 ms | 90+ FPS |

推理时间差异在 0.1 ms 左右，可视为正常数值波动；改进后模型参数量更少。


## 参考

- Ultralytics YOLO11
- RDD2022: A multi-national road damage dataset
- CBAM: Convolutional Block Attention Module
- ResNet: Deep Residual Learning for Image Recognition
