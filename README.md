# GoBattle - 围棋AI训练与对弈平台

一个完整的围棋AI训练、推理和对弈系统，采用模块化架构设计，支持多种训练模式和ONNX格式模型部署。

## 🎯 功能特性

- **🧠 多模式训练系统**
  - 随机数据训练：快速初始训练
  - 自我对弈训练：通过自我对弈提升性能
  - 混合训练：预训练+微调的最佳实践

- **⚔️ 智能对弈平台**
  - AI模型对战：两个ONNX模型自动对弈
  - 单模型测试：测试和可视化模型性能
  - 多种显示模式：GUI实时对战、文本模式、混合模式

- **🏗️ 模块化架构**
  - `src/game`: 围棋规则引擎
  - `src/model`: 神经网络模型与ONNX推理
  - `src/training`: 完整训练系统
  - `src/gui`: 可视化界面组件
  - `src/utils`: 统一配置管理

- **📊 智能模型管理**
  - **🆕 时间戳目录**：每次训练独立会话文件夹，永不覆盖
  - **🆕 智能命名**：`go_model_best_v2_loss_0.123.pth` 格式
  - **🆕 详细元数据**：JSON格式记录完整训练信息
  - **🆕 符号链接**：自动创建最新模型快捷访问

- **🧪 完善测试框架**
  - 单元测试覆盖核心功能
  - 自动化测试流程
  - 多种测试模式支持

- **⚡ 高性能优化**
  - ONNX Runtime推理优化
  - GPU训练加速支持
  - 批量处理优化

## 📁 项目结构

```
goBattle/
├── README.md               # 项目文档
├── requirements.txt        # Python依赖
├── CLAUDE.md              # Claude Code开发指南
│
├── 主要入口文件
├── train.py               # 模块化版本训练入口
├── battle.py              # 模块化版本对弈平台
├── go_gui.py              # GUI可视化界面
├── convert_to_onnx.py     # 模型格式转换工具
├── demo_tromp_taylor.py   # Tromp-Taylor规则演示
│
├── src/                   # 核心源代码包
│   ├── game/              # 游戏逻辑模块
│   │   └── engine.py      # 围棋规则引擎（Tromp-Taylor规则）
│   ├── model/             # 模型相关模块
│   │   ├── network.py     # PyTorch神经网络模型
│   │   ├── inference.py   # ONNX推理引擎
│   │   └── utils.py       # 模型工具函数
│   ├── training/          # 训练系统模块
│   │   ├── dataset.py     # 数据集处理
│   │   ├── trainer.py     # 训练器
│   │   └── selfplay.py    # 自我对弈生成
│   ├── gui/               # GUI模块
│   │   └── renderer.py    # Pygame可视化渲染器
│   └── utils/             # 工具模块
│       └── config.py      # 配置管理
│
├── tests/                 # 单元测试
│   ├── test_engine.py     # 游戏引擎测试
│   ├── test_network.py    # 神经网络测试
│   ├── test_training.py   # 训练系统测试
│   ├── test_inference.py  # 推理系统测试
│   ├── test_gui.py        # GUI测试
│  
├── logs/                  # 训练日志目录
├── scripts/               # 工具脚本目录
└── target/                # 编译目标目录
```


## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd goBattle

# 安装基础依赖
pip install -r requirements.txt

# 可选：GPU训练支持
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 可选：GUI支持（推荐用于实时对战）
pip install pygame

# 可选：ONNX GPU推理
pip install onnxruntime-gpu
```

### 1.1 模型路径说明 (v2.1+)

> **重要**: 从v2.1版本开始，模型文件保存在时间戳目录中，不再使用固定的 `models/go_model.onnx` 路径。

```bash
# 查看训练结果目录
ls -lt models/                    # 按时间显示训练目录

# 查看最新训练的模型文件
LATEST_DIR=$(ls -1t models/ | head -1)
ls models/$LATEST_DIR/           # 显示: model_X.XXX.pth, model_X.XXX.onnx, checkpoints/, metadata.json

# 设置最新模型变量（用于后续命令）
LATEST_MODEL=$(ls -1t models/ | head -1 | xargs -I {} find models/{} -name "*.onnx" | head -1)
echo "Latest model: $LATEST_MODEL"
```

# 开发环境额外依赖
pip install pytest pytest-cov black flake8
```

conda activate stock_prediction


### 2. 一键快速体验

```bash
# 🆕 版本化训练（推荐）- 小棋盘快速训练（约5-10分钟）
python train.py --board-size 9 --num-games 50 --epochs 10 --mode random --versioned

# 传统训练（兼容模式）
python train.py --board-size 9 --num-games 50 --epochs 10 --mode random

# 立即测试训练结果（文本模式）
python battle.py --mode test --model models/latest/go_model_best_v1_loss_0.123.onnx --moves 10 --display-mode text

# 使用预训练模型快速对战
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --games 1 --display-mode text
```

#### 🔥 版本化训练的优势

```bash
# 🆕 使用版本化训练解决模型覆盖问题
python train.py --mode random --versioned --epochs 10
# ✅ 结果：models/20241118_143022_random/go_model_best_v1_loss_0.123.pth

python train.py --mode random --versioned --epochs 15
# ✅ 结果：models/20241118_144537_random/go_model_best_v2_loss_0.098.pth
# 💡 两个模型都保存，不会覆盖！

# 使用传统方式（会覆盖）
python train.py --mode random --epochs 10
# ⚠️  覆盖 models/go_model_random.pth
```

### 3. 完整训练流程

```bash
# 🆕 版本化混合训练（推荐）：随机预训练 + 自我对弈微调
python train.py --mode mixed --board-size 9 --num-games 100 --epochs 20 --versioned

# 传统混合训练（兼容模式）
python train.py --mode mixed --board-size 9 --num-games 100 --epochs 20

# 模型对战评估（实时GUI） - 使用版本化模型
python battle.py --model1 models/latest/go_model_best_v1_loss_0.123.onnx --model2 models/latest/go_model_best_v1_loss_0.123.onnx --games 3 --display-mode gui --delay 300

# 纯文本模式快速对战 - 使用传统模型
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --games 5 --display-mode text
```

### 4. 模型转换

```bash
# 将训练好的PyTorch模型转换为ONNX格式
python -c "
import sys
sys.path.append('.')
from src.model.utils import export_to_onnx
from src.model.network import GoModel
from src.utils.config import default_config

model = GoModel(default_config.model_config)
# 加载已训练的权重...
export_to_onnx(model, 'models/my_model.onnx', default_config.board_size)
print('模型转换完成！')
"
```

## 📖 使用指南

### 训练系统

#### 基础训练模式

```bash
# 随机数据训练 - 适合初始训练
python train.py --mode random --num-games 500 --epochs 50

# 自我对弈训练 - 提升模型性能
python train.py --mode selfplay --num-games 200

# 混合训练 - 最佳实践（推荐）
python train.py --mode mixed --num-games 300 --epochs 30

# 小棋盘快速训练
python train.py --mode random --board-size 9 --num-games 100 --epochs 20

python train.py --mode random  --num-games 20 --epochs 10
```

#### 🆕 简化版本管理训练系统（默认启用）

**基础训练命令**
```bash
# 随机训练 - 每次训练独立保存，永不覆盖
python train.py --mode random --num-games 500 --epochs 50

# 自我对弈训练（自动版本管理）
python train.py --mode selfplay --num-games 200

# 混合训练（自动版本管理）
python train.py --mode mixed --num-games 300 --epochs 30

# 小棋盘快速训练（自动版本管理）
python train.py --mode random --board-size 9 --num-games 100 --epochs 20
```

**简化版本管理训练输出示例**
```bash
# 第一次训练（现在无需--versioned参数！）
python train.py --mode random --epochs 10
# 🆕 Using simplified versioned model management
# 📁 Model directory: models/20241118_143022
# 📄 Model file: model_0.234.pth
# 🔧 ONNX file: model_0.234.onnx

# 第二次训练 - 自动保存到新目录，不会覆盖！
python train.py --mode random --epochs 15
# 🆕 Using simplified versioned model management
# 📁 Model directory: models/20241118_150845
# 📄 Model file: model_0.156.pth
# 🔧 ONNX file: model_0.156.onnx

# 查看训练结果
ls models/
# 20241118_143022/  20241118_150845/

ls models/20241118_150845/
# model_0.156.pth  model_0.156.onnx  checkpoints/  metadata.json
```

**简化版本管理的文件结构**
```bash
models/
├── 20241118_143022/              # 第一次训练会话（时间戳目录）
│   ├── metadata.json             # 训练元数据
│   ├── model_0.234.pth          # 统一文件命名格式
│   ├── model_0.234.onnx         # 对应ONNX文件
│   └── checkpoints/             # 训练检查点
│       ├── epoch_5.pth
│       └── epoch_10.pth
├── 20241118_150845/              # 第二次训练会话
│   ├── metadata.json
│   ├── model_0.156.pth          # 性能更好的模型
│   ├── model_0.156.onnx
│   └── checkpoints/
└── 20241118_163018/              # 自我对弈训练
    ├── metadata.json
    ├── model_0.089.pth
    ├── model_0.089.onnx
    └── checkpoints/
```

> **💡 文件命名规则**: 从v2.1开始，统一使用 `model_损失值.pth/onnx` 格式，不再使用训练模式前缀。

#### 高级训练配置

```bash
# 自定义训练参数
python train.py \
  --mode selfplay \
  --board-size 13 \
  --num-games 500 \
  --epochs 50 \
  --batch-size 32 \
  --learning-rate 0.001

# 恢复训练（从检查点继续）
python train.py --resume models/go_model_best.pth --mode selfplay

# 配置文件训练
python train.py --config my_config.json --mode mixed
```

#### 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | random | 训练模式：random/selfplay/mixed |
| `--board-size` | 19 | 棋盘大小：9/13/19 |
| `--num-games` | 100 | 生成游戏数量 |
| `--epochs` | 20 | 训练轮数 |
| `--batch-size` | 32 | 批次大小 |
| `--learning-rate` | 0.001 | 学习率 |
| `--config` | None | 配置文件路径 |
| `--resume` | None | 恢复训练的检查点路径 |

> **💡 注意**: 所有训练现在都自动使用简化版本管理系统，无需额外参数！

### 对弈系统

> **💡 模型路径提示**: 训练完成后，模型保存在 `models/时间戳/` 目录中，使用 `ls -lt models/` 查看最新的训练结果。

#### AI对战模式

```bash
# 基本对战（GUI模式）- 使用最新训练的模型
LATEST_MODEL=$(ls -1t models/ | head -1 | xargs -I {} find models/{} -name "*.onnx" | head -1)
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --games 5 --display-mode gui

# 文本模式对战（快速，无GUI）
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --games 10 --display-mode text

# 不同棋盘大小
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --board-size 9 --games 3 --delay 200

# 显示落子概率（GUI模式）
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --show-prob --display-mode gui

# 混合模式（文本+GUI）
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --games 3 --display-mode both
```

#### 单模型测试

```bash
# 测试模型决策能力（文本模式）
python battle.py --mode test --model $LATEST_MODEL --moves 20 --display-mode text

# GUI测试模式
python battle.py --mode test --model $LATEST_MODEL --moves 10 --display-mode gui

# 快速测试（5步）
python battle.py --mode test --model $LATEST_MODEL --moves 5 --display-mode text
```


#### 对弈参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | battle | 模式：battle/test |
| `--model1` | - | 第一个ONNX模型路径（建议使用最新模型） |
| `--model2` | - | 第二个ONNX模型路径（建议使用最新模型） |
| `--model` | - | 测试模式的模型路径 |
| `--games` | 5 | 对弈局数 |
| `--moves` | 10 | 测试模式步数 |

> **💡 模型路径提示**: 使用 `$LATEST_MODEL` 变量自动获取最新训练的模型，或者查看 `models/` 目录选择特定时间戳的模型。
| `--board-size` | 19 | 棋盘大小：9/13/19 |
| `--delay` | 500 | 落子延迟(毫秒) |
| `--display-mode` | gui | 显示模式：gui/text/both |
| `--no-gui` | False | 禁用GUI（等同于--display-mode text） |
| `--show-prob` | False | 显示落子概率（仅GUI模式） |

### 模型转换

当前项目提供多种模型转换方式：

#### 方式一：使用模块化架构工具（推荐）

```python
# Python脚本方式转换
import sys
sys.path.append('.')
from src.model.utils import export_to_onnx
from src.model.network import GoModel
from src.utils.config import default_config

# 创建模型
model = GoModel(default_config.model_config)

# 加载已训练的权重（如果有）
checkpoint_path = 'models/go_model_best.pth'
import torch
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

# 导出为ONNX格式
export_to_onnx(model, 'models/my_model.onnx', default_config.board_size)
print('模型转换完成！')
```

#### 方式二：训练时自动导出

```bash
# 训练时会自动导出ONNX模型
python train.py --mode random --num-games 100 --epochs 20
# 训练完成后，最佳模型会自动保存为 models/go_model_best.pth
# 需要手动转换为ONNX格式用于对弈
```


### 测试系统

```bash
# 运行所有测试
python -m pytest tests/ -v

# 运行特定测试
python -m pytest tests/test_engine.py -v
python -m pytest tests/test_network.py -v
python -m pytest tests/test_training.py -v
python -m pytest tests/test_inference.py -v
python -m pytest tests/test_gui.py -v

# 测试覆盖率
python -m pytest tests/ --cov=src

# 快速测试核心功能
python -m pytest tests/test_engine.py tests/test_network.py -v
```

## ⏺️ 系统架构

### 模块化架构设计

GoBattle采用清晰的模块化架构，提供专业的AI训练和对弈解决方案：

- **主要入口**: `train.py`, `battle.py`
- **核心库**: `src/` 包
- **设计理念**: 清晰分离、易于扩展、统一配置

### 模块化架构详细说明

```
train.py → src/training/trainer.py → src/model/network.py → PyTorch模型
    ↓
模型导出 → src/model/utils.py → ONNX格式 → battle.py
    ↓
battle.py → src/model/inference.py → src/game/engine.py → 对弈结果
    ↓
GUI显示 → src/gui/renderer.py → Pygame界面
```

#### 核心组件详解

**游戏引擎** (`src/game/engine.py`)
- Tromp-Taylor规则实现
- Zobrist哈希优化
- 支持多种棋盘尺寸 (9x9, 13x13, 19x19)
- 完整的打劫和提子规则

**神经网络** (`src/model/network.py`)
- AlphaGo Zero风格双头残差网络
- 策略头：输出落子概率分布
- 价值头：输出局面胜率评估
- 可配置的网络深度和宽度

**训练系统** (`src/training/`)
- 多模式数据生成（随机、自我对弈、混合）
- 高效的数据加载和批处理
- 自动模型保存和检查点管理
- 实时训练监控

**推理引擎** (`src/model/inference.py`)
- ONNX Runtime优化推理
- 温度参数控制探索/利用
- 批量推理支持
- GPU加速推理

**GUI系统** (`src/gui/renderer.py`)
- Pygame实时可视化
- 落子概率热力图
- 多种显示模式支持
- 响应式界面设计


## ⚙️ 配置系统

GoBattle使用统一的配置管理系统，支持文件配置和命令行参数覆盖。

### 配置示例

```python
from src.utils.config import Config

config = Config()

# 基本配置
config.board_size = 19
config.model_config = {
    'num_channels': 128,
    'num_residual_blocks': 10
}

# 训练配置
config.train_config = {
    'num_games': 500,
    'num_epochs': 50,
    'batch_size': 32,
    'learning_rate': 0.001,
    'use_gpu': True
}

# 自我对弈配置
config.selfplay_config = {
    'temperature': 1.0,
    'num_games': 200
}
```

### 命令行参数覆盖

所有训练和对弈参数都支持命令行覆盖，优先级：命令行 > 配置文件 > 默认值。

## 🧠 神经网络架构

### 模型结构

基于AlphaGo Zero的双头残差网络设计：

```
输入: (batch, 3, board_size, board_size)
├─ 通道0: 当前玩家棋子位置
├─ 通道1: 对手棋子位置
└─ 通道2: 当前玩家标识(全1)

主干网络:
├─ Conv2d(3→128, 3×3) + BatchNorm + ReLU
└─ ResidualBlock × N (默认5-10个)
   ├─ Conv2d(128→128, 3×3) + BatchNorm
   ├─ ReLU
   ├─ Conv2d(128→128, 3×3) + BatchNorm
   └─ Skip Connection + ReLU

双头输出:
├─ 策略头: Conv2d + FC → (board_size²)
└─ 价值头: Conv2d + FC + FC → (1)
```

### 输出说明

- **策略输出 (Policy)**: `(batch, board_size²)`
  - 每个位置的落子概率分布
  - 使用softmax归一化
  - 361维 (19×19棋盘)

- **价值输出 (Value)**: `(batch, 1)`
  - 当前局面胜率评估
  - 范围: [-1, 1]
  - 1表示必胜，-1表示必败

## 🏎️ 性能优化

### GPU训练加速

```bash
# 安装GPU版本的PyTorch（需要CUDA）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 自动检测并使用GPU（如果可用）
python train.py --mode random --num-games 100 --epochs 20

# 手动指定GPU设备
export CUDA_VISIBLE_DEVICES=0
python train.py --mode selfplay --num-games 200
```

### ONNX推理优化

```bash
# 安装GPU推理支持
pip install onnxruntime-gpu

# 性能测试
python battle.py --mode test --model models/go_model.onnx --moves 100 --display-mode text
```

### 内存优化

```bash
# 减少批次大小（内存不足时）
python train.py --batch-size 16 --num-games 100 --epochs 10

# 使用更小的模型配置
python train.py --mode random --num-games 50 --epochs 10
```

## 📊 模型性能

### 训练时间参考

| 棋盘大小 | 残差块 | 游戏数 | 训练时间 | GPU时间 |
|---------|---------|--------|----------|---------|
| 9×9 | 5 | 100 | 5-15分钟 | 2-5分钟 |
| 13×13 | 8 | 300 | 30-60分钟 | 10-20分钟 |
| 19×19 | 10 | 500 | 2-4小时 | 30-60分钟 |

### 性能指标

- **模型大小**: ~2.5M 参数 (5残差块, 128通道)
- **推理速度**: ~50-100ms/步 (CPU), ~10-20ms/步 (GPU)
- **内存需求**: 训练时2-4GB, 推理时<1GB

## 🎮 显示模式详解

### GUI模式（实时可视化）

```bash
# 完整GUI体验
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --display-mode gui

# 带概率显示的GUI
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --show-prob --display-mode gui

# 加速显示（减少延迟）
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --delay 100 --display-mode gui
```

**GUI功能**:
- 实时棋盘渲染
- 落子动画效果
- 可选的概率热力图
- 游戏状态显示
- 响应式界面设计

### 文本模式（无界面，高性能）

```bash
# 纯文本对战
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --display-mode text

# 批量对战测试
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --games 100 --display-mode text
```

**文本模式优势**:
- 快速批量测试
- 服务器环境友好
- 无图形界面依赖
- 适合性能评测

### 混合模式（文本 + GUI）

```bash
# 同时显示文本和GUI
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --display-mode both
```

## 🔧 高级功能

### Tromp-Taylor规则演示

```bash
# 演示规则引擎
python demo_tromp_taylor.py

# 测试特定规则场景
python demo_tromp_taylor.py --scenario ko
python demo_tromp_taylor.py --scenario scoring
```


### 模型性能评测

```bash
# 详细的模型性能测试
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --games 50 --display-mode text

# 不同棋盘尺寸测试
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --board-size 9 --games 20
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --board-size 13 --games 10
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --board-size 19 --games 5
```

## 🛠️ 开发指南

### 环境设置

```bash
# 创建虚拟环境
python -m venv gobattle_env
source gobattle_env/bin/activate  # Linux/Mac
# gobattle_env\Scripts\activate  # Windows

# 安装开发依赖
pip install -r requirements.txt
pip install pytest pytest-cov black flake8 mypy
```

### 代码规范

```bash
# 代码格式化
black src/ tests/ *.py

# 代码检查
flake8 src/ tests/ *.py

# 类型检查（可选）
mypy src/

# 运行测试
pytest tests/ --cov=src --cov-report=html
```

### 开发工作流

```bash
# 1. 创建功能分支
git checkout -b feature/new-feature

# 2. 开发和测试
# 编写代码...
pytest tests/test_new_feature.py -v

# 3. 代码质量检查
black src/ tests/
flake8 src/ tests/

# 4. 提交和推送
git add .
git commit -m "Add new feature"
git push origin feature/new-feature
```

### 添加新功能

1. **新模块**: 在`src/`下创建新目录，添加`__init__.py`
2. **新测试**: 在`tests/`下创建对应的测试文件
3. **配置扩展**: 在`src/utils/config.py`中添加新配置项
4. **文档更新**: 更新README和API文档
5. **GUI集成**: 如需GUI，在`src/gui/renderer.py`中添加渲染逻辑

## ❓ 常见问题

### Q: 训练速度很慢怎么办？

A: 可以尝试以下优化：
```bash
# 使用GPU训练（需要CUDA）
python train.py --mode random --num-games 100 --epochs 20

# 减少训练数据量
python train.py --mode random --board-size 9 --num-games 50 --epochs 10

# 使用更小模型
python train.py --mode random --batch-size 16
```

### Q: 模型训练后表现不佳？

A: 建议增加：
```bash
# 增加训练数据量和轮数
python train.py --mode mixed --num-games 500 --epochs 50

# 使用更大棋盘
python train.py --mode mixed --board-size 13 --num-games 300 --epochs 30
```

### Q: 🆕 每次训练都覆盖之前的模型怎么办？

A: 使用版本化训练，完全解决模型覆盖问题：
```bash
# 问题：传统训练会覆盖模型
python train.py --mode random --epochs 10  # 覆盖 models/go_model_random.pth
python train.py --mode random --epochs 15  # ⚠️ 覆盖了之前的模型！

# 解决：使用版本化训练
python train.py --mode random --epochs 10 --versioned  # 保存到独立时间戳目录
python train.py --mode random --epochs 15 --versioned  # ✅ 不会覆盖！
# 两个模型都被保存：
# models/20241118_143022_random/go_model_best_v1_loss_0.234.pth
# models/20241118_145537_random/go_model_best_v2_loss_0.156.pth
```

### Q: 🆕 如何查看所有训练的模型？

A: 版本化训练提供了完整的模型管理：
```bash
# 查看所有训练会话
ls models/
# 20241118_143022_random/  20241118_150845_selfplay/  latest/

# 查看最新模型
ls models/latest/
# go_model_best_v2_loss_0.156.pth -> ../20241118_150845_random/go_model_best_v2_loss_0.156.pth

# 查看训练详情
cat models/20241118_143022_random/metadata.json
# 查看训练配置、性能指标、时间戳等完整信息

# 比较不同版本的性能
python battle.py --model1 models/20241118_143022_random/go_model_best_v1_loss_0.234.onnx \
#                 --model2 models/20241118_150845_random/go_model_best_v2_loss_0.156.onnx \
#                 --games 10 --display-mode text
```

### Q: 导入错误怎么办？

A: 确保在项目根目录运行：
```bash
cd goBattle/
python train.py  # ✅ 正确
python src/train.py  # ❌ 错误

# 检查依赖安装
pip install -r requirements.txt

# 确保模型文件存在
ls models/
# 应该看到: go_model.onnx, go_model_best.pth
```

### Q: ONNX推理失败？

A: 检查以下项：
```bash
# 安装ONNX运行时
pip install onnxruntime

# GPU版本（可选）
pip install onnxruntime-gpu

# 检查模型文件
ls models/
# 确保存在 .onnx 文件
```

### Q: GUI无法显示？

A: 确保满足：
```bash
# 安装GUI依赖
pip install pygame

# 测试pygame
python -m pygame.examples.aliens

# 使用文本模式（无GUI）
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --display-mode text
```

### Q: 模型转换失败？

A: 使用推荐的转换方式：
```bash
# 方式一：训练后手动转换
python train.py --mode random --num-games 50 --epochs 10

# 方式二：Python脚本转换
python -c "
from src.model.utils import export_to_onnx
from src.model.network import GoModel
from src.utils.config import default_config
model = GoModel(default_config.model_config)
export_to_onnx(model, 'models/test.onnx', default_config.board_size)
print('转换完成！')
"
```


### Q: 如何测试不同棋盘大小？

A: 指定棋盘尺寸参数：
```bash
# 9x9 棋盘测试
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --board-size 9

# 13x13 棋盘测试
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --board-size 13

# 19x19 棋盘测试（默认）
python battle.py --model1 models/go_model.onnx --model2 models/go_model.onnx --board-size 19
```

## 🚧 扩展方向

- [ ] **MCTS集成**: 蒙特卡洛树搜索增强决策
- [ ] **人机对弈**: 支持人类与AI对战
- [ ] **SGF支持**: 棋谱导入导出功能
- [ ] **在线对战**: 网络对战功能
- [ ] **复盘分析**: 对局复盘和形势分析
- [ ] **分布式训练**: 多GPU/多机训练支持
- [ ] **模型压缩**: 量化和剪枝优化
- [ ] **🆕 智能模型管理器**: 模型比较、自动选择、性能趋势分析
- [ ] **🆕 训练仪表板**: Web界面实时监控训练进度和模型性能

## 📄 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

本项目设计灵感来源于：
- AlphaGo Zero (DeepMind)
- Leela Zero
- 相关开源围棋AI项目

## 📞 支持

如有问题或建议，请：
1. 查看[常见问题](#-常见问题)
2. 运行测试：`python -m pytest tests/`
3. 提交Issue或Pull Request

## 🔄 更新日志

### v2.0 - 训练系统重构 (2025-01-18)

#### 🐛 关键Bug修复
- **策略损失函数修复**: 修复了使用`CrossEntropyLoss`处理one-hot编码策略向量的关键错误，现在使用正确的`BCEWithLogitsLoss`
- **内存管理优化**: 解决大数据集训练时的内存溢出问题

#### ⚡ 性能优化
- **流式数据生成**: 新增`StreamingDataGenerator`支持分块生成大型数据集，避免内存不足
- **分块数据集**: `ChunkedDataset`支持从磁盘加载大数据集，智能缓存管理
- **设备管理标准化**: 统一GPU/CPU设备管理，自动检测和配置最佳设备

#### 🔧 训练增强
- **多种损失函数**: 支持BCE、KLDiv、Focal Loss（策略）和MSE、BCE、Huber Loss（价值）
- **可配置损失权重**: 灵活调整策略和价值学习的相对重要性
- **梯度裁剪**: 防止梯度爆炸，提升训练稳定性
- **全面错误处理**: 批次级错误恢复，NaN/Inf检测和数据验证

#### 🛡️ 稳定性提升
- **配置验证**: 全面的参数验证，包括GPU内存需求估算
- **错误恢复**: 训练失败批次自动跳过，不影响整体训练进程
- **数据质量检查**: 输入数据维度验证和异常值检测
- **设备兼容性**: 自动检测CUDA可用性，智能回退CPU

#### 📊 内存管理
- **智能内存估算**: 根据模型参数估算GPU内存需求
- **流式处理**: 大型数据集分块处理，支持10000+游戏训练
- **缓存优化**: LRU缓存策略平衡内存使用和性能

#### 🎯 使用建议
```python
# 使用新的损失函数配置
config = {
    'policy_loss': 'focal',  # 适用于类别不平衡
    'value_loss': 'huber',   # 对异常值更鲁棒
    'policy_weight': 1.0,
    'value_weight': 2.0
}

# 大数据集训练
from src.training.dataset import StreamingDataGenerator
generator = StreamingDataGenerator(board_size=9, chunk_size=1000)
generator.generate_large_dataset(5000, 'data/large_dataset')
```

#### ⚠️ 重要提示
- **模型兼容性**: 由于损失函数变更，旧版本模型需要重新训练
- **内存需求**: 建议至少8GB GPU内存训练19x19模型
- **数据格式**: 新版本完全向后兼容现有数据格式

### v2.1 - 版本管理系统简化 (2025-01-18)

#### 🎉 重大变更
- **默认启用版本管理**: 移除`--versioned`参数，所有训练自动使用时间戳目录
- **简化文件命名**: 采用`模式_损失值.pth`格式，如`best_selfplay_0.156.pth`
- **移除符号链接**: 不再创建`latest/`目录，直接使用时间戳目录

#### 🔧 使用体验优化
- **零学习成本**: `python train.py --mode random --epochs 10` 即可使用所有新功能
- **直观文件结构**: `models/20251118_222030/best_selfplay_0.156.pth`
- **自动模型组织**: 每次训练独立保存，永不覆盖

#### 📂 新的目录结构
```
models/
├── 20251118_222030/              # 时间戳目录
│   ├── best_selfplay_0.156.pth   # 简洁文件命名
│   ├── best_selfplay_0.156.onnx  # 对应ONNX文件
│   ├── checkpoints/              # 检查点目录
│   └── metadata.json             # 训练元数据
└── 20251118_143022/              # 上次训练
```

#### ⚠️ 迁移说明
- **命令行变更**: 移除`--versioned`参数，新版本无需额外参数
- **路径变更**: 模型路径从`models/latest/model.onnx`改为`models/时间戳/model.onnx`
- **查找最新**: 使用`ls -lt models/`查看最新训练结果

#### 💡 实用提示
```bash
# 查看最新训练结果
ls -lt models/

# 使用最新模型对战
LATEST_MODEL=$(ls -1t models/ | head -1 | xargs -I {} find models/{} -name "*.onnx" | head -1)
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --games 5
```

---

**Happy Go Battle! 🎯**