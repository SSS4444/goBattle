"""
设备管理工具

提供统一的设备检测、配置和管理功能。
"""

import torch
from typing import Union, Optional


def get_device(use_gpu: Optional[bool] = None) -> torch.device:
    """
    获取最佳设备

    Args:
        use_gpu: 是否强制使用GPU。None表示自动检测

    Returns:
        torch.device: 选择的设备
    """
    if use_gpu is None:
        # 自动检测
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"自动检测到CUDA，使用GPU: {torch.cuda.get_device_name()}")
        else:
            device = torch.device('cpu')
            print("未检测到CUDA，使用CPU")
    elif use_gpu:
        # 强制使用GPU
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"强制使用GPU: {torch.cuda.get_device_name()}")
        else:
            device = torch.device('cpu')
            print("警告: 请求使用GPU但CUDA不可用，回退到CPU")
    else:
        # 强制使用CPU
        device = torch.device('cpu')
        print("强制使用CPU")

    return device


def configure_device(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """
    配置模型到指定设备

    Args:
        model: PyTorch模型
        device: 目标设备

    Returns:
        配置后的模型
    """
    if next(model.parameters()).device != device:
        print(f"将模型从 {next(model.parameters()).device} 移动到 {device}")
        model = model.to(device)
    return model


def get_device_info(device: Union[torch.device, str]) -> dict:
    """
    获取设备信息

    Args:
        device: 设备对象或设备字符串

    Returns:
        设备信息字典
    """
    if isinstance(device, str):
        device = torch.device(device)

    info = {
        'device': str(device),
        'device_type': device.type,
    }

    if device.type == 'cuda':
        if torch.cuda.is_available():
            info.update({
                'cuda_available': True,
                'cuda_version': torch.version.cuda,
                'device_name': torch.cuda.get_device_name(device),
                'device_memory': torch.cuda.get_device_properties(device).total_memory,
                'multiprocessor_count': torch.cuda.get_device_properties(device).multi_processor_count,
            })
        else:
            info['cuda_available'] = False
    else:
        info.update({
            'cpu_count': torch.get_num_threads() if hasattr(torch, 'get_num_threads') else None,
        })

    return info


def clear_gpu_cache():
    """清理GPU缓存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("已清理GPU缓存")


def validate_device_compatibility(model_device: torch.device, data_device: torch.device) -> bool:
    """
    验证模型和数据设备兼容性

    Args:
        model_device: 模型所在设备
        data_device: 数据所在设备

    Returns:
        是否兼容
    """
    if model_device.type == data_device.type:
        return True

    # CPU和其他设备总是兼容的（PyTorch会自动处理）
    if model_device.type == 'cpu' or data_device.type == 'cpu':
        return True

    print(f"警告: 模型设备 {model_device} 和数据设备 {data_device} 可能不兼容")
    return False


def set_device_environment(device: torch.device):
    """
    设置设备环境变量

    Args:
        device: 目标设备
    """
    import os

    if device.type == 'cuda':
        # 设置CUDA环境变量
        if 'CUDA_VISIBLE_DEVICES' not in os.environ:
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'
            print("设置CUDA_VISIBLE_DEVICES=0")


class DeviceManager:
    """设备管理器类"""

    def __init__(self, use_gpu: Optional[bool] = None):
        self.device = get_device(use_gpu)
        self.device_info = get_device_info(self.device)

        # 设置环境
        set_device_environment(self.device)

    def configure_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """配置模型到设备"""
        return configure_device(model, self.device)

    def move_to_device(self, *tensors) -> Union[torch.Tensor, tuple]:
        """将张量移动到设备"""
        if len(tensors) == 1:
            return tensors[0].to(self.device)
        else:
            return tuple(t.to(self.device) for t in tensors)

    def print_info(self):
        """打印设备信息"""
        print("=== 设备信息 ===")
        print(f"设备类型: {self.device_info['device_type']}")
        print(f"设备: {self.device_info['device']}")

        if self.device_info['device_type'] == 'cuda' and self.device_info.get('cuda_available'):
            print(f"GPU名称: {self.device_info.get('device_name', 'Unknown')}")
            print(f"GPU内存: {self.device_info.get('device_memory', 0) / 1024**3:.1f} GB")
            print(f"处理器数量: {self.device_info.get('multiprocessor_count', 'Unknown')}")
            print(f"CUDA版本: {self.device_info.get('cuda_version', 'Unknown')}")

    def validate_config(self, config_use_gpu: bool) -> bool:
        """验证配置与实际设备的一致性"""
        actual_use_gpu = self.device.type == 'cuda'

        if config_use_gpu != actual_use_gpu:
            print(f"警告: 配置的use_gpu={config_use_gpu} 与实际设备 {self.device} 不一致")
            return False

        return True


# 全局设备管理器实例
_global_device_manager = None


def get_global_device_manager(use_gpu: Optional[bool] = None) -> DeviceManager:
    """获取全局设备管理器"""
    global _global_device_manager
    if _global_device_manager is None:
        _global_device_manager = DeviceManager(use_gpu)
    return _global_device_manager


def reset_global_device_manager():
    """重置全局设备管理器"""
    global _global_device_manager
    _global_device_manager = None