# YOLOv11 + CNN 车牌识别系统 (License Plate Recognition)

基于 YOLOv11 和 CRNN（CNN + BiLSTM + CTC）的**中国车牌检测与识别**系统，支持车牌定位、透视矫正和字符识别，并提供 PySide6 图形用户界面。

## 功能特性

- **车牌检测**：使用 YOLOv11 模型检测图像中的车牌区域
- **车牌矫正**：基于轮廓加权距离优化的透视变换算法，精确提取车牌区域
- **字符识别**：CRNN（CNN + 双向LSTM + CTC Loss）深度网络，支持中国车牌全字符集
- **GUI 界面**：基于 PySide6 的桌面应用程序，一键完成上传-检测-识别流程

## 项目结构

```
├── best.pt                     # YOLOv11 车牌检测模型权重
├── training_result/
│   └── final_model.h5          # CRNN 字符识别模型权重
├── MainUI.py                   # GUI 主程序（中文版）
├── run_gui.py                  # GUI 主程序（英文版，推荐）
├── detect.py                   # YOLO 检测脚本
├── test.py                     # 车牌检测 + 透视矫正流程
├── plate_align.py              # 车牌角点精调与矫正算法
├── ALPR_predict.py             # CRNN 字符识别预测模块
├── train.py                    # YOLOv11 模型训练脚本
├── train_cnn.py                # CRNN 模型训练脚本
├── requirements.txt            # 项目依赖
├── ui/                         # PySide6 界面文件
├── test_images/                # 测试图片
└── output/                     # 输出结果
```

## 环境要求

- Python >= 3.8
- PyTorch >= 1.8
- TensorFlow >= 2.x
- ultralytics
- PySide6
- OpenCV, NumPy, Pandas, Matplotlib, scikit-learn

## 安装

```bash
# 克隆仓库
git clone https://github.com/wenqingzhang1/YOLOv11-LPR.git
cd YOLOv11-LPR

# 安装依赖
pip install -r requirements.txt

# 额外安装（requirements.txt 中未包含的核心依赖）
pip install ultralytics tensorflow pyside6 scikit-learn opencv-python
```

## 快速开始

### 方式一：使用 GUI 界面（推荐）

```bash
python run_gui.py
```

操作步骤：
1. 点击 **Upload Image** 选择图片
2. 点击 **Detect Plate** 检测车牌
3. 点击 **Recognize** 识别车牌号码

### 方式二：命令行检测

```bash
# 运行完整检测 + 矫正流程
python test.py

# 仅运行 YOLO 检测
python detect.py
```

### 方式三：直接调用识别

```bash
# 先运行 test.py 生成矫正后的车牌图片
python test.py

# 再对矫正后的车牌进行字符识别
python ALPR_predict.py
```

## 训练自己的模型

### 训练 YOLOv11 检测模型

1. 准备车牌检测数据集和 `data.yaml` 配置文件
2. 修改 `train.py` 中的路径参数
3. 运行训练：

```bash
python train.py
```

### 训练 CRNN 字符识别模型

1. 准备按字符命名的车牌图片数据集（如 `京A12345.jpg`）
2. 修改 `train_cnn.py` 中的数据集路径
3. 运行训练：

```bash
python train_cnn.py
```

训练完成后模型保存至 `training_result/final_model.h5`。

## 识别字符集

系统支持中国车牌全部合法字符，共 65 类：

| 类别 | 字符 |
|------|------|
| 省份简称 | 京 沪 津 渝 冀 晋 蒙 辽 吉 黑 苏 浙 皖 闽 赣 鲁 豫 鄂 湘 粤 桂 琼 川 贵 云 藏 陕 甘 青 宁 新 |
| 数字 | 0-9 |
| 字母 | A B C D E F G H J K L M N P Q R S T U V W X Y Z |

识别输出格式：`京A·12345`

## 技术原理

### 检测阶段
- YOLOv11 目标检测模型定位车牌边界框
- 轮廓加权距离优化算法精调角点
- 透视变换矫正倾斜车牌

### 识别阶段
- 7层 CNN 提取图像特征（Conv + BatchNorm + MaxPooling）
- 双层双向 LSTM 建模序列上下文
- CTC Loss 端到端序列识别（无需字符分割）
- 输入尺寸：80×240×3，输出 7 位字符序列

## License

本项目基于 Ultralytics AGPL-3.0 许可，仅供学习和研究使用。
