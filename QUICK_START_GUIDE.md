# 快速开始指南 (Quick Start Guide)

## 3步快速开始

### 步骤1: 安装依赖

双击运行 `setup.bat` 或者在命令行中运行:

```bash
pip install -r requirements.txt
```

### 步骤2: 训练模型

运行训练脚本：

```bash
python train.py
```

这将：
- 生成100局随机对弈作为训练数据
- 训练一个围棋AI模型
- 自动保存为 `models/go_model.pth` (PyTorch格式)
- 自动导出为 `models/go_model.onnx` (ONNX格式)

训练时间：约5-15分钟（取决于CPU性能）

### 步骤3: 运行对弈平台

双击运行 `run.bat` 或者在命令行中运行：

```bash
python main.py
```

这将启动可视化界面，展示两个AI模型对弈5局。

---

## 一键完成全部流程

运行快速开始脚本：

```bash
python quick_start.py
```

这将自动完成训练、导出和演示对弈的全部流程。

---

## 键盘控制

在对弈界面中：

- **SPACE** - 暂停/继续
- **R** - 重置当前对局
- **Q** - 退出程序

---

## 高级用法

### 对比不同模型

```bash
# 训练第一个模型
python train.py
move models\go_model.onnx models\model_v1.onnx

# 修改train.py中的参数，训练第二个模型
python train.py
move models\go_model.onnx models\model_v2.onnx

# 让两个模型对弈
python main.py --model1 models\model_v1.onnx --model2 models\model_v2.onnx --games 10
```

### 调整对弈速度

```bash
# 快速对弈（200ms延迟）
python main.py --delay 200

# 慢速对弈（1000ms延迟）
python main.py --delay 1000
```

### 使用小棋盘

```bash
# 使用9x9棋盘（对弈更快）
python main.py --board-size 9
```

注意：需要使用相同棋盘大小训练的模型。

---

## 提升模型质量

编辑 `train.py`，修改以下参数：

```python
# 增加训练数据量
num_games = 500  # 从100增加到500

# 增加训练轮数
num_epochs = 50  # 从20增加到50

# 增加模型复杂度
num_residual_blocks = 10  # 从5增加到10
```

然后重新训练：

```bash
python train.py
```

---

## 常见问题

### Q: 提示缺少模块怎么办？

A: 重新运行安装：`pip install -r requirements.txt`

### Q: 训练太慢怎么办？

A: 可以：
- 减小 `num_games` 参数
- 减小 `num_residual_blocks` 参数
- 使用小棋盘（9x9）

### Q: GUI无法显示？

A: 确保安装了pygame：`pip install pygame`

### Q: 想用GPU加速训练？

A: 安装CUDA版本的PyTorch：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `train.py` | 训练脚本 |
| `main.py` | 对弈平台主程序 |
| `go_engine.py` | 围棋规则引擎 |
| `go_model.py` | 神经网络模型定义 |
| `onnx_inference.py` | ONNX推理引擎 |
| `go_gui.py` | GUI可视化界面 |
| `quick_start.py` | 一键启动脚本 |
| `example_usage.py` | API使用示例 |
| `config.py` | 配置文件 |

---

## 更多信息

详细文档请查看 `README.md`
