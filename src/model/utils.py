"""
模型工具函数

包含模型的创建、保存、加载和导出功能，支持基于时间戳的版本管理。
"""

import os
import json
import torch
from datetime import datetime
from typing import Dict, Any, Optional
from .network import GoModel


def create_model(board_size: int = 19, num_channels: int = 128, num_residual_blocks: int = 10):
    """
    创建围棋模型

    Args:
        board_size: 棋盘大小
        num_channels: 卷积通道数
        num_residual_blocks: 残差块数量

    Returns:
        GoModel: 创建的模型实例
    """
    return GoModel(board_size, num_channels, num_residual_blocks)


def generate_session_id(training_mode: str = "") -> str:
    """
    生成基于时间戳的训练会话ID

    Args:
        training_mode: 训练模式

    Returns:
        str: 会话ID，格式为 YYYYMMDD_HHMMSS_mode
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if training_mode:
        return f"{timestamp}_{training_mode}"
    return timestamp


def generate_model_filename(base_name: str, metrics: Dict[str, float], version: int = 1) -> str:
    """
    生成智能的模型文件名

    Args:
        base_name: 基础名称
        metrics: 性能指标字典
        version: 版本号

    Returns:
        str: 智能文件名，格式如 go_model_best_v2_loss_0.123.pth
    """
    loss = metrics.get('loss', 0.0)
    accuracy = metrics.get('accuracy', 0.0)

    if loss > 0:
        return f"{base_name}_v{version}_loss_{loss:.3f}.pth"
    else:
        return f"{base_name}_v{version}_acc_{accuracy:.3f}.pth"


def create_session_directory(models_dir: str, session_id: str) -> str:
    """
    创建训练会话目录

    Args:
        models_dir: 模型根目录
        session_id: 会话ID

    Returns:
        str: 创建的会话目录路径
    """
    session_dir = os.path.join(models_dir, session_id)
    checkpoints_dir = os.path.join(session_dir, "checkpoints")

    os.makedirs(session_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    return session_dir


def save_metadata(session_dir: str, metadata: Dict[str, Any]):
    """
    保存训练元数据到JSON文件

    Args:
        session_dir: 会话目录
        metadata: 元数据字典
    """
    metadata_path = os.path.join(session_dir, "metadata.json")

    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Metadata saved to {metadata_path}")




def save_model_with_versioning(model: GoModel,
                             models_dir: str,
                             training_mode: str,
                             metadata: Dict[str, Any],
                             metrics: Dict[str, float],
                             version: int = 1,
                             is_final: bool = True) -> Dict[str, str]:
    """
    使用版本管理保存模型

    Args:
        model: 要保存的模型
        models_dir: 模型根目录
        training_mode: 训练模式
        metadata: 训练元数据
        metrics: 性能指标
        version: 版本号
        is_final: 是否为最终模型

    Returns:
        Dict[str, str]: 保存的文件路径字典
    """
    # 从metadata获取会话ID（应该是纯时间戳）
    session_id = metadata.get('session_info', {}).get('session_id')
    if not session_id:
        # 如果没有会话ID，生成新的时间戳
        from datetime import datetime
        session_id = datetime.now().strftime('%Y%m%d_%H%M%S')

    session_dir = create_session_directory(models_dir, session_id)

    # 生成简化的模型文件名
    loss = metrics.get('loss', 0)
    # 统一使用简单的命名格式：model_损失值.pth
    model_filename = f"model_{loss:.3f}.pth"

    model_path = os.path.join(session_dir, model_filename)

    # 增强元数据
    enhanced_metadata = metadata.copy()
    enhanced_metadata.update({
        'file_info': {
            'model_filename': model_filename,
            'model_size_mb': os.path.getsize(model_path) / (1024 * 1024) if os.path.exists(model_path) else 0,
            'session_dir': session_dir,
            'save_time': datetime.now().isoformat()
        },
        'performance_metrics': metrics
    })

    # 保存模型
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'board_size': model.board_size,
        'num_channels': model.num_channels,
        'num_residual_blocks': len(model.residual_blocks),
        'metadata': enhanced_metadata
    }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(checkpoint, model_path)
    print(f"Model saved with versioning to {model_path}")

    # 保存元数据
    save_metadata(session_dir, enhanced_metadata)

    return {
        'model_path': model_path,
        'session_dir': session_dir,
        'model_filename': model_filename
    }


def save_model(model: GoModel, filepath: str, **kwargs):
    """
    保存模型到检查点文件（保持向后兼容）

    Args:
        model: 要保存的模型
        filepath: 保存路径
        **kwargs: 额外要保存的参数（如训练轮次、损失值等）
    """
    # 添加模型参数到保存字典
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'board_size': model.board_size,
        'num_channels': model.num_channels,
        'num_residual_blocks': len(model.residual_blocks),
    }

    # 添加额外参数
    checkpoint.update(kwargs)

    # 确保目录存在
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # 保存模型
    torch.save(checkpoint, filepath)
    print(f"Model saved to {filepath}")


def load_model(checkpoint_path: str, board_size: int = None, num_channels: int = None, num_residual_blocks: int = None):
    """
    从检查点文件加载模型

    Args:
        checkpoint_path: 检查点路径
        board_size: 棋盘大小（可选，会从checkpoint读取）
        num_channels: 通道数（可选，会从checkpoint读取）
        num_residual_blocks: 残差块数量（可选，会从checkpoint读取）

    Returns:
        GoModel: 加载的模型实例
    """
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))

    # 从checkpoint中读取模型参数，如果未提供的话
    if board_size is None:
        board_size = checkpoint.get('board_size', 19)
    if num_channels is None:
        num_channels = checkpoint.get('num_channels', 128)
    if num_residual_blocks is None:
        num_residual_blocks = checkpoint.get('num_residual_blocks', 10)

    print(f"Loading model with parameters: board_size={board_size}, num_channels={num_channels}, num_residual_blocks={num_residual_blocks}")

    model = create_model(board_size, num_channels, num_residual_blocks)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def export_to_onnx_with_versioning(model_path: str,
                                  session_dir: str,
                                  model_filename: str,
                                  board_size: int = None) -> str:
    """
    导出ONNX模型到版本化目录

    Args:
        model_path: PyTorch模型路径
        session_dir: 会话目录
        model_filename: 模型文件名
        board_size: 棋盘大小

    Returns:
        str: ONNX文件路径
    """
    # 加载模型
    model = load_model(model_path)

    # 生成ONNX文件名
    onnx_filename = model_filename.replace('.pth', '.onnx')
    onnx_path = os.path.join(session_dir, onnx_filename)

    model.eval()

    if board_size is None:
        board_size = model.board_size

    # 检查模型设备并确保完全迁移到CPU
    model_device = next(model.parameters()).device
    if model_device != torch.device('cpu'):
        print(f"Moving model from {model_device} to CPU for ONNX export (versioning)...")
        model = model.cpu()
        # 强制清理CUDA缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 验证模型确实在CPU上
    final_device = next(model.parameters()).device
    if final_device != torch.device('cpu'):
        raise RuntimeError(f"Failed to move model to CPU in versioning export. Current device: {final_device}")

    # 创建示例输入（显式指定CPU设备）
    dummy_input = torch.randn(1, 3, board_size, board_size, device='cpu')

    # 确保目录存在
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

    try:
        # 导出模型
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['policy', 'value'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'policy': {0: 'batch_size'},
                'value': {0: 'batch_size'}
            }
        )
        print(f"ONNX model successfully exported to {onnx_path}")
    except Exception as e:
        if "cuda" in str(e).lower() or "device" in str(e).lower():
            raise RuntimeError(f"Device-related error during ONNX versioning export: {e}\n"
                             f"Model device: {next(model.parameters()).device}, "
                             f"Input device: {dummy_input.device}") from e
        else:
            raise e

    return onnx_path


def export_to_onnx(model: GoModel, output_path: str, board_size: int = None):
    """
    导出模型到ONNX格式（保持向后兼容）

    Args:
        model: PyTorch模型
        output_path: 输出路径
        board_size: 棋盘大小（如果为None，使用模型的棋盘大小）
    """
    model.eval()

    if board_size is None:
        board_size = model.board_size

    # 检查模型设备并确保完全迁移到CPU
    model_device = next(model.parameters()).device
    if model_device != torch.device('cpu'):
        print(f"Moving model from {model_device} to CPU for ONNX export...")
        model = model.cpu()
        # 强制清理CUDA缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 验证模型确实在CPU上
    final_device = next(model.parameters()).device
    if final_device != torch.device('cpu'):
        raise RuntimeError(f"Failed to move model to CPU. Current device: {final_device}")

    # 创建示例输入（显式指定CPU设备）
    dummy_input = torch.randn(1, 3, board_size, board_size, device='cpu')

    # 确保目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        # 导出模型
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['policy', 'value'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'policy': {0: 'batch_size'},
                'value': {0: 'batch_size'}
            }
        )
        print(f"Model successfully exported to {output_path}")
    except Exception as e:
        if "cuda" in str(e).lower() or "device" in str(e).lower():
            raise RuntimeError(f"Device-related error during ONNX export: {e}\n"
                             f"Model device: {next(model.parameters()).device}, "
                             f"Input device: {dummy_input.device}") from e
        else:
            raise e