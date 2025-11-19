# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Go (围棋) AI battle platform written in Python, featuring:
- A complete Go game engine with rule implementation
- A neural network model using PyTorch with ResNet architecture (Policy/Value heads)
- SGF game record processing and training pipeline
- ONNX model export and inference
- Pygame-based GUI for AI vs AI battles
- Training system with support for large-scale SGF datasets

## Key Components Architecture

### Core Engine (`go_engine.py`)
- Implements complete Go rules including capture, ko detection, scoring
- Board representation: numpy array with values 0 (empty), 1 (black), 2 (white)
- Critical bug fix: ko detection must happen after stone removal

### Neural Network (`go_model.py`)
- ResNet-based dual-head model (policy + value)
- Input: (batch, 3, 19, 19) - board state representation
- Outputs: policy (361 moves), value (game evaluation)
- Includes dropout for regularization and ONNX export functionality

### Training Pipeline (`train.py`)
- Loads chunked SGF data from `sgf_data_chunks/` directory
- Strict train/validation/test data separation (15:2:2 ratio)
- Early stopping with patience=10
- Memory management with garbage collection
- Supports GPU training but requires `num_workers=0` to avoid deadlocks

### SGF Processing (`sgfprocess.py`)
- Processes massive SGF datasets with 8x data augmentation
- Creates chunked data files (200k samples per chunk)
- Ensures proper data splitting to prevent leakage
- Handles pass moves by skipping them in training data

### Inference & GUI (`onnx_inference.py`, `go_gui.py`, `main.py`)
- ONNX-based model inference for fast AI moves
- Pygame visualization platform for AI battles
- Support for custom model selection and game parameters

## Common Development Commands

### Training
```bash
# Train new model from SGF data
python train.py

# Train with specific number of epochs and games
python train.py --num_epochs 50 --num_games 200
```

### Model Battle/Testing
```bash
# Run AI vs AI battle with default models
python main.py

# Custom battle configuration
python main.py --model1 models/go_model.onnx --model2 models/go_model.onnx --games 10 --board-size 19 --delay 1000

# Test ONNX model inference
python onnx_inference.py
```

### Data Processing
```bash
# Process SGF files (requires SGF data directory)
python sgfprocess.py
```

### Examples and Usage
```bash
# Run usage examples
python example_usage.py
```

## Important Configuration Notes

### Data Requirements
- Training requires processed SGF data in `sgf_data_chunks/train/`, `sgf_data_chunks/val/`, `sgf_data_chunks/test/`
- If no data exists, run `sgfprocess.py` first (requires SGF dataset path configuration)
- Model automatically falls back to random game generation if no SGF data found

### Hardware Considerations
- GPU training supported but requires `num_workers=0` in DataLoader to prevent deadlocks
- Memory management critical - system includes automatic garbage collection
- Large SGF datasets processed in chunks to avoid memory overflow

### Model Architecture
- Default: 128 channels, 5 residual blocks (configurable in `config.py`)
- Input format: 3-channel board representation (current stones, liberties, ko points)
- Policy head: 361 outputs (19×19 board positions)
- Value head: Single output [-1, 1] for position evaluation

### Critical Implementation Details
- Ko detection logic order: stone removal → ko detection
- ONNX export requires matching device placement for model and dummy input
- Pass moves in SGF are skipped in training data (model learns only board moves)
- Data augmentation includes 8x transformations (rotations + flips)

## Development Workflow

1. **Data Preparation**: Run `sgfprocess.py` to process SGF files into training chunks
2. **Model Training**: Use `train.py` to train models with early stopping and validation
3. **Model Export**: Training automatically exports best model to ONNX format
4. **Testing**: Use `main.py` for AI vs AI battles, `onnx_inference.py` for unit testing
5. **Iteration**: Monitor TensorBoard logs in `runs/` directory for training progress