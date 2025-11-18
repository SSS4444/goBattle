# 🏁 GoBattle - 围棋AI训练对战平台

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-green.svg)](https://onnxruntime.ai/)
[![Pygame](https://img.shields.io/badge/Pygame-2.0+-yellow.svg)](https://www.pygame.org/)

**GoBattle** 是一个完整的围棋AI训练和对战平台，采用深度学习技术训练智能围棋引擎，支持实时可视化对战。项目基于AlphaGo Zero架构设计，提供从模型训练到实战对弈的全套解决方案。

## 🚀 快速开始

### 一键体验
```bash
# 训练您的第一个围棋AI模型（仅需几分钟）
python train.py --mode random --epochs 10

# 使用最新训练的模型进行AI对战
LATEST_MODEL=$(ls -1t models/ | head -1 | xargs -I {} find models/{} -name "*.onnx" | head -1)
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --games 3
```

### 快速安装
```bash
# 克隆项目
git clone <repository-url>
cd goBattle

# 安装依赖
pip install torch torchvision onnxruntime pygame numpy matplotlib

# 验证安装
python -c "import src; print('GoBattle 安装成功！')"
```

## ✨ 核心功能

### 🧠 智能训练系统
- **多种训练模式**：随机数据训练、自我对弈、混合训练
- **AlphaGo Zero架构**：残差网络 + 策略/价值双头输出
- **自动模型管理**：版本控制、性能跟踪、检查点保存
- **ONNX导出支持**：训练完成后自动生成推理模型

### 🎮 实时对战平台
- **可视化界面**：基于Pygame的专业围棋界面
- **AI vs AI对战**：多个训练模型之间的智能对战
- **实时分析**：显示每一步的置信度和胜率评估
- **灵活配置**：支持不同棋盘尺寸和游戏参数

### 📊 模型管理
- **智能版本控制**：基于时间戳的模型存储
- **性能指标跟踪**：训练损失、准确率、对战胜率
- **模型转换工具**：PyTorch到ONNX的无缝转换
- **批量模型测试**：支持多模型对比和评估

## 🛠️ 环境要求

### 系统要求
- Python 3.8+
- 操作系统：Windows/Linux/macOS
- 内存：4GB+（推荐8GB）
- 存储：2GB+ 可用空间

### 依赖包
```txt
torch>=2.0.0
torchvision>=0.15.0
onnxruntime>=1.15.0
pygame>=2.5.0
numpy>=1.21.0
matplotlib>=3.5.0
```

### 可选依赖
```bash
# GPU加速（推荐）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 开发工具
pip install pytest black flake8 mypy
```

## 📖 使用指南

### 模型训练

#### 1. 随机数据训练（初学者模式）
```bash
# 基础训练
python train.py --mode random --games 500 --epochs 50

# 快速训练（小棋盘）
python train.py --mode random --board-size 9 --epochs 20

# 高级训练（大棋盘）
python train.py --mode random --board-size 19 --games 1000 --epochs 100
```

#### 2. 自我对弈训练（进阶模式）
```bash
# 基础自我对弈
python train.py --mode selfplay --games 200

# 高质量自我对弈
python train.py --mode selfplay --games 500 --temperature 0.3

# 混合温度训练
python train.py --mode selfplay --games 300 --temp-range "0.1,1.0"
```

#### 3. 混合训练（专家模式）
```bash
# 随机+自我对弈
python train.py --mode mixed --epochs 30 --games 300

# 高级混合训练
python train.py --mode mixed --random-ratio 0.3 --selfplay-ratio 0.7
```

#### 4. 模型恢复训练
```bash
# 从检查点恢复
python train.py --resume models/20241118_143022/checkpoints/epoch_10.pth

# 从最佳模型恢复
python train.py --resume models/20241118_143022/model_0.234.pth --epochs 50
```

### AI对战

#### 1. 模型对战
```bash
# 同一模型的自我对战
LATEST_MODEL=$(ls -1t models/ | head -1 | xargs -I {} find models/{} -name "*.onnx" | head -1)
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --games 5

# 不同模型对战
python battle.py --model1 models/20241118_143022/model_0.234.onnx \
                --model2 models/20241118_150845/model_0.156.onnx \
                --games 10
```

#### 2. 可视化对战
```bash
# 实时可视化（带延迟）
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --delay 500 --show-probabilities

# 快速对战模式
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --delay 100 --board-size 9

# 分析模式（显示思考过程）
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --show-analysis --save-gif
```

#### 3. 测试和评估
```bash
# 模型测试（固定步数）
python battle.py --mode test --model $LATEST_MODEL --moves 50

# 胜率统计
python battle.py --model1 $LATEST_MODEL --model2 $LATEST_MODEL --games 100 --stats-only

# 性能基准测试
python battle.py --mode benchmark --model $LATEST_MODEL --iterations 1000
```

### 模型管理

#### 1. 模型转换
```bash
# PyTorch转ONNX
python convert_to_onnx.py --input models/20241118_143022/model_0.234.pth \
                          --output models/20241118_143022/model_0.234.onnx

# 批量转换
find models/ -name "*.pth" -exec python convert_to_onnx.py --input {} --output {}.onnx \;
```

#### 2. 模型比较
```bash
# 查找最佳模型
python scripts/find_best_model.py --metric loss --directory models/

# 模型性能报告
python scripts/model_report.py --model-dir models/20241118_143022/

# 批量评估
python scripts/batch_evaluate.py --model-dir models/ --games 50
```

## 🏗️ 项目架构

### 目录结构
```
goBattle/
├── src/                       # 核心源代码
│   ├── game/                  # 围棋游戏引擎
│   │   ├── engine.py         # GoGame类 - 围棋规则实现
│   │   └── __init__.py
│   ├── model/                 # 神经网络模型
│   │   ├── network.py        # GoModel类 - AlphaGo Zero架构
│   │   ├── inference.py      # ONNXInference类 - 推理引擎
│   │   └── utils.py          # 模型工具函数
│   ├── training/              # 训练模块
│   │   ├── dataset.py        # 数据集处理
│   │   ├── trainer.py        # 训练循环
│   │   └── selfplay.py       # 自我对弈生成
│   ├── gui/                   # 图形界面
│   │   └── renderer.py       # Pygame渲染器
│   └── utils/                 # 工具模块
│       └── config.py         # 配置管理
├── models/                    # 模型存储（自动生成）
├── tests/                     # 测试代码
├── logs/                      # 训练日志
└── scripts/                   # 实用脚本
```

### 核心模块

#### 1. 围棋引擎 (`src/game/engine.py`)
- **GoGame类**：完整的围棋规则实现
- **功能**：落子验证、提子规则、劫争检测、胜负判定
- **接口**：标准化棋盘状态表示，支持神经网络输入

#### 2. 神经网络 (`src/model/network.py`)
- **GoModel类**：AlphaGo Zero架构实现
- **输入**：`(batch, 3, board_size, board_size)`
  - 通道1：当前玩家棋子
  - 通道2：对手棋子
  - 通道3：当前玩家指示器
- **输出**：
  - 策略头：`(batch, board_size^2)` - 落子概率分布
  - 价值头：`(batch, 1)` - 局面评估值

#### 3. 推理引擎 (`src/model/inference.py`)
- **ONNXInference类**：高性能ONNX推理
- **功能**：模型加载、前向传播、温度采样
- **优化**：支持CPU/GPU加速，批量推理

#### 4. 训练系统 (`src/training/`)
- **数据生成**：随机对局、自我对弈、混合模式
- **损失函数**：策略损失 + 价值损失 + L2正则化
- **优化器**：Adam，支持学习率调度

### 数据流程
```
训练流程：
游戏生成 → 数据预处理 → 神经网络训练 → 模型评估 → ONNX导出

推理流程：
棋盘状态 → 输入预处理 → ONNX推理 → 后处理 → 落子选择

对战流程：
双AI推理 → 交替落子 → 状态更新 → 结果统计
```

## 📊 模型规格

### 默认配置
```yaml
# 网络架构
board_size: 19          # 棋盘尺寸
channels: 128           # 卷积通道数
residual_blocks: 5      # 残差块数量
parameters: ~1.84M      # 参数量

# 训练参数
batch_size: 32          # 批次大小
learning_rate: 0.001    # 学习率
epochs: 50              # 训练轮数
temperature: 1.0        # 探索温度
```

### 性能指标
- **训练速度**：5-15分钟（CPU，基础模型）
- **推理速度**：50-100ms/步（CPU），<10ms/步（GPU）
- **内存占用**：~500MB（推理），~2GB（训练）
- **准确率**：97%+（随机数据），持续提升（自我对弈）

### 模型版本
```
models/
├── 20241118_231637/     # 训练时间戳
│   ├── model_0.022.pth  # PyTorch模型
│   ├── model_0.022.onnx # ONNX模型
│   ├── checkpoints/     # 检查点
│   └── metadata.json    # 训练元数据
```

## 🔧 开发指南

### 环境搭建
```bash
# 开发环境
pip install -r requirements-dev.txt

# 代码格式化
black src/ tests/

# 类型检查
mypy src/

# 单元测试
pytest tests/ -v
```

### 代码规范
- **命名规范**：类名驼峰式，函数名下划线分隔
- **文档字符串**：Google风格文档
- **类型注解**：关键函数必须添加类型提示
- **测试覆盖**：核心模块要求90%+测试覆盖

### 贡献指南
1. Fork项目并创建特性分支
2. 添加测试用例
3. 确保所有测试通过
4. 提交Pull Request并描述变更

### 性能优化
- **批量推理**：支持同时处理多个棋盘状态
- **模型量化**：INT8量化减少内存占用
- **缓存机制**：常见局面结果缓存
- **并行计算**：多线程数据生成

## 🐛 常见问题

### Q1: 训练过程很慢怎么办？
**解决方案**：
```bash
# 使用更小的网络
python train.py --channels 64 --residual-blocks 3

# 减少训练数据
python train.py --games 100 --epochs 20

# 使用GPU加速
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Q2: 模型推理结果不理想？
**可能原因**：
- 训练数据不足 → 增加游戏数量
- 网络架构太小 → 增加通道数和残差块
- 学习率不合适 → 调整学习率和调度器
- 温度参数过高 → 降低temperature值

### Q3: ONNX转换失败？
**解决方案**：
```bash
# 确保模型格式正确
python -c "import torch; model = torch.load('model.pth'); print(model)"

# 检查输入维度
python convert_to_onnx.py --input model.pth --output model.onnx --verify
```

### Q4: 对战界面显示异常？
**解决方案**：
```bash
# 安装正确的pygame版本
pip install pygame==2.5.0

# 检查显示设置
python -c "import pygame; pygame.init(); print(pygame.display.Info())"
```

### Q5: 内存不足错误？
**解决方案**：
```bash
# 减小批次大小
python train.py --batch-size 16

# 减少并发线程
export OMP_NUM_THREADS=2

# 使用梯度累积
python train.py --accumulation-steps 4
```

## 📈 高级用法

### 自定义网络架构
```python
# 在config.py中修改
MODEL_CONFIG = {
    'board_size': 19,
    'channels': 256,        # 增加通道数
    'residual_blocks': 8,   # 增加残差块
    'dropout': 0.1,         # 添加dropout
    'use_se': True,         # 使用SE模块
}
```

### 集成其他AI
```python
# 在battle.py中添加自定义AI
class CustomAI:
    def get_move(self, board_state):
        # 您的AI逻辑
        return move

# 使用自定义AI
python battle.py --ai1 custom --ai2 onnx --model2 my_model.onnx
```

### 分布式训练
```bash
# 多GPU训练
python -m torch.distributed.launch --nproc_per_node=2 train.py --distributed

# 数据并行
python train.py --data-parallel --gpu-ids 0,1,2,3
```

## 🔗 相关资源

### 文档资料
- [AlphaGo Zero论文](https://www.nature.com/articles/nature24270)
- [围棋规则介绍](https://www.britgo.org/intro/intro)
- [PyTorch文档](https://pytorch.org/docs/)
- [ONNX Runtime文档](https://onnxruntime.ai/docs/)

### 开源项目
- [AlphaGo Zero实现](https://github.com/tensorflow/minigo)
- [Leela Zero](https://github.com/leela-zero/leela-zero)
- [KataGo](https://github.com/lightvector/KataGo)

## 📄 许可证

本项目采用MIT许可证 - 详见 [LICENSE](LICENSE) 文件

## 🤝 贡献者

感谢所有为GoBattle项目做出贡献的开发者！

## 📞 联系方式

- **Issues**: [GitHub Issues](https://github.com/your-repo/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/discussions)
- **Email**: your-email@example.com

---

**⭐ 如果这个项目对您有帮助，请给我们一个Star！**