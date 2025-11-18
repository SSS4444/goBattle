# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GoBattle is a complete Go AI training and battle platform with neural network models and ONNX inference support. It includes a PyTorch-based neural network trainer, ONNX inference engine, and a Pygame-based visual GUI for AI vs AI battles.

## Common Development Commands

### Training Models
```bash
# Train a new model with random data
python train.py

# Train with specific parameters
python train.py --mode random --games 500 --epochs 50

# Resume training from existing model
python train.py --resume models/go_model.pth

# Self-play training (after initial model is trained)
python train.py --mode selfplay --games 200
```

### Running Battles
```bash
# Run AI vs AI battle with default models
python battle.py

# Battle with specific models
python battle.py --model1 models/b1.onnx --model2 models/b2.onnx --games 10

# Custom battle settings
python battle.py --board-size 9 --delay 200 --show-probabilities
```

### Model Conversion
```bash
# Convert PyTorch model to ONNX format
python convert_to_onnx.py --input models/go_model.pth --output models/go_model.onnx
```

### Testing
```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_engine.py

# Run tests with verbose output
python -m pytest tests/ -v

# Run tests using unittest (alternative)
python -m unittest discover tests/
```

### Quick Start
```bash
# One-click setup and demo
python -c "
import sys
sys.path.append('.')
from train import train_random_data
from src.utils.config import default_config
from src.model.utils import export_to_onnx
config = default_config
model = train_random_data(config)
export_to_onnx(model, 'models/quick_start.onnx', config.board_size)
print('Quick start model ready!')
"
```

## Architecture Overview

### Core Modules Structure
```
src/
├── game/
│   ├── engine.py          # Go game rules engine (GoGame class)
│   └── __init__.py
├── model/
│   ├── network.py         # PyTorch neural network (GoModel, ResidualBlock)
│   ├── inference.py       # ONNX inference engine (ONNXInference)
│   └── utils.py          # Model utilities (create_model, save_model, export_to_onnx)
├── training/
│   ├── dataset.py         # Dataset handling and data generation
│   ├── trainer.py         # Training loop and loss computation
│   └── selfplay.py        # Self-play game generation
├── gui/
│   └── renderer.py       # Pygame GUI for battle visualization
└── utils/
    └── config.py         # Configuration management (Config class)
```

### Key Components

**GoGame Engine** (`src/game/engine.py`):
- Implements complete Go rules including captures, ko detection, and scoring
- Supports variable board sizes (9x9, 13x13, 19x19)
- Board state representation for neural network input
- Move validation and game state management

**Neural Network** (`src/model/network.py`):
- AlphaGo Zero inspired architecture with residual blocks
- Dual-head output: policy (move probabilities) and value (position evaluation)
- Input: `(batch, 3, board_size, board_size)` - current player stones, opponent stones, player indicator
- Output: policy `(batch, board_size^2)` and value `(batch, 1)`

**ONNX Inference** (`src/model/inference.py`):
- Loads and runs ONNX models for fast inference
- Temperature-based move selection
- Board state preprocessing and output postprocessing

**Training Pipeline** (`train.py`):
- Supports random data training for initial models
- Self-play generation for improved training data
- Configurable hyperparameters through Config class

### Data Flow

1. **Training**: Games → Dataset → PyTorch Model → ONNX Export
2. **Inference**: Board State → ONNX Engine → Move Selection
3. **Battle**: Two ONNX Engines → GUI → Game Results

### Configuration System

All settings are managed through `src/utils/config.py`:
- Model architecture (channels, residual blocks)
- Training parameters (epochs, batch size, learning rate)
- GUI settings (board size, delays, visualization)
- File paths and model locations

## Development Guidelines

### Model Training Workflow
1. Start with random data training (`train.py --mode random`)
2. Generate initial ONNX model for testing
3. Use self-play training for improvement (`train.py --mode selfplay`)
4. Export to ONNX format after each training phase
5. Test models through battle system

### Testing Strategy
- Unit tests for game engine rules (`tests/test_engine.py`)
- Model architecture and inference tests (`tests/test_network.py`)
- Use both pytest and unittest frameworks
- Test with smaller board sizes (9x9) for faster execution

### File Organization
- Models stored in `models/` directory (`.pth` for PyTorch, `.onnx` for inference)
- Training logs in `logs/` directory
- Configuration centralized in `src/utils/config.py`
- All core functionality in `src/` package structure

### Common Patterns
- Use Config class for all parameter management
- Export models to ONNX after training for battle system
- Board state preprocessing follows specific 3-channel format
- Temperature parameter controls exploration vs exploitation in move selection

## Performance Notes

- Default model: ~2.5M parameters, 5 residual blocks, 128 channels
- Training time: 5-15 minutes on CPU for initial model
- Inference: ~50-100ms per move on CPU, faster with GPU
- ONNX Runtime provides automatic optimization
- Consider reducing residual blocks or training games for faster development cycles

## Common Issues

1. **Model Loading**: Ensure board size matches between model and game
2. **ONNX Export**: Use same board size for training and inference
3. **GUI Dependencies**: Requires pygame installation (`pip install pygame`)
4. **Memory**: Large batch sizes may require reducing for systems with limited RAM
5. **GPU Support**: Install CUDA PyTorch version for GPU acceleration


## Architecture Overvi
* **`leaf/`**: 忽略。