# Models Directory

This directory contains trained Go AI models.

## Files

After training, you will find:
- `go_model.pth` - PyTorch model checkpoint
- `go_model.onnx` - ONNX exported model for inference

## Usage

1. Train a model: `python train.py`
2. Models will be automatically saved here
3. Use them in battles: `python main.py --model1 models/go_model.onnx --model2 models/go_model.onnx`

## Multiple Models

You can train and save multiple versions:
```bash
# After training, rename the model
move models\go_model.onnx models\version1.onnx

# Train again with different parameters
python train.py

# Rename again
move models\go_model.onnx models\version2.onnx

# Compare them
python main.py --model1 models\version1.onnx --model2 models\version2.onnx
```
