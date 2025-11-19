"""
训练工具模块 (RL专用)

提供强化学习训练所需的训练数据管理、模型检查点、基础监控功能
"""

import os
import json
import torch
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime
import logging


class TrainingDataManager:
    """训练数据管理器"""

    def __init__(self, data_dir: str = "training_data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def save_training_data(self, states: List[np.ndarray], policies: List[np.ndarray],
                          values: List[float], filename: str) -> None:
        """保存训练数据"""
        filepath = os.path.join(self.data_dir, filename)

        try:
            data = {
                'states': states,
                'policies': policies,
                'values': values,
                'timestamp': datetime.now().isoformat(),
                'num_samples': len(states)
            }

            # 使用numpy格式保存以节省空间
            np.savez_compressed(
                filepath,
                states=np.array(states),
                policies=np.array(policies),
                values=np.array(values),
                metadata=json.dumps({
                    'timestamp': data['timestamp'],
                    'num_samples': data['num_samples']
                })
            )

            self.logger.info(f"Saved {len(states)} training samples to {filepath}")

        except Exception as e:
            self.logger.error(f"Failed to save training data: {e}")
            raise

    def load_training_data(self, filename: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """加载训练数据"""
        filepath = os.path.join(self.data_dir, filename)

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Training data file not found: {filepath}")

        try:
            data = np.load(filepath)
            states = data['states']
            policies = data['policies']
            values = data['values']

            self.logger.info(f"Loaded {len(states)} training samples from {filepath}")
            return states, policies, values

        except Exception as e:
            self.logger.error(f"Failed to load training data: {e}")
            raise

    def get_data_files(self) -> List[str]:
        """获取所有训练数据文件列表"""
        if not os.path.exists(self.data_dir):
            return []

        files = [f for f in os.listdir(self.data_dir) if f.endswith('.npz')]
        files.sort()  # 按文件名排序
        return files

    def merge_data_files(self, input_files: List[str], output_file: str) -> None:
        """合并多个训练数据文件"""
        all_states, all_policies, all_values = [], [], []

        for filename in input_files:
            states, policies, values = self.load_training_data(filename)
            all_states.extend(states)
            all_policies.extend(policies)
            all_values.extend(values)

        self.save_training_data(all_states, all_policies, all_values, output_file)
        self.logger.info(f"Merged {len(input_files)} files into {output_file}")


class ModelCheckpoint:
    """模型检查点管理器"""

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def save_checkpoint(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                       epoch: int, loss: float, metadata: Optional[Dict] = None,
                       filename: Optional[str] = None) -> str:
        """保存模型检查点"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"checkpoint_epoch_{epoch}_{timestamp}.pth"

        filepath = os.path.join(self.checkpoint_dir, filename)

        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'loss': loss,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }

        try:
            torch.save(checkpoint, filepath)
            self.logger.info(f"Saved checkpoint to {filepath}")
            return filepath

        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")
            raise

    def load_checkpoint(self, filepath: str, model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None) -> Dict:
        """加载模型检查点"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")

        try:
            checkpoint = torch.load(filepath, map_location='cpu')

            model.load_state_dict(checkpoint['model_state_dict'])

            if optimizer is not None and 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            self.logger.info(f"Loaded checkpoint from {filepath}")
            return checkpoint

        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")
            raise

    def get_latest_checkpoint(self) -> Optional[str]:
        """获取最新的检查点文件"""
        if not os.path.exists(self.checkpoint_dir):
            return None

        files = [f for f in os.listdir(self.checkpoint_dir) if f.endswith('.pth')]
        if not files:
            return None

        # 按修改时间排序，返回最新的
        files.sort(key=lambda f: os.path.getmtime(os.path.join(self.checkpoint_dir, f)))
        return os.path.join(self.checkpoint_dir, files[-1])

    def cleanup_old_checkpoints(self, keep_latest: int = 5) -> None:
        """清理旧的检查点文件"""
        files = [f for f in os.listdir(self.checkpoint_dir) if f.endswith('.pth')]

        if len(files) <= keep_latest:
            return

        # 按修改时间排序
        files.sort(key=lambda f: os.path.getmtime(os.path.join(self.checkpoint_dir, f)))

        # 删除旧的文件
        for filename in files[:-keep_latest]:
            filepath = os.path.join(self.checkpoint_dir, filename)
            try:
                os.remove(filepath)
                self.logger.info(f"Removed old checkpoint: {filename}")
            except Exception as e:
                self.logger.warning(f"Failed to remove checkpoint {filename}: {e}")


class TrainingMonitor:
    """训练监控器"""

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.metrics_history = []
        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        """设置日志记录器"""
        logger = logging.getLogger(f"{__name__}_monitor")
        logger.setLevel(logging.INFO)

        # 清除已有的处理器
        logger.handlers.clear()

        # 文件处理器
        log_file = os.path.join(self.log_dir, f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)

        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # 格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        return logger

    def log_epoch(self, epoch: int, metrics: Dict[str, float]) -> None:
        """记录epoch指标"""
        metrics['epoch'] = epoch
        metrics['timestamp'] = datetime.now().isoformat()

        self.metrics_history.append(metrics)

        # 记录日志
        metric_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items() if k != 'timestamp'])
        self.logger.info(f"Epoch {epoch} - {metric_str}")

    def log_loss_components(self, epoch: int, total_loss: float, policy_loss: float,
                           value_loss: float, learning_rate: float) -> None:
        """记录损失组件"""
        metrics = {
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'value_loss': value_loss,
            'learning_rate': learning_rate
        }
        self.log_epoch(epoch, metrics)

    def save_metrics(self, filename: Optional[str] = None) -> None:
        """保存指标历史"""
        if filename is None:
            filename = f"training_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        filepath = os.path.join(self.log_dir, filename)

        try:
            with open(filepath, 'w') as f:
                json.dump(self.metrics_history, f, indent=2)

            self.logger.info(f"Saved training metrics to {filepath}")

        except Exception as e:
            self.logger.error(f"Failed to save metrics: {e}")

    def get_best_epoch(self, metric: str = 'total_loss', mode: str = 'min') -> Optional[int]:
        """获取最佳epoch"""
        if not self.metrics_history:
            return None

        best_epoch = None
        best_value = float('inf') if mode == 'min' else float('-inf')

        for metrics in self.metrics_history:
            if metric in metrics:
                value = metrics[metric]
                if (mode == 'min' and value < best_value) or (mode == 'max' and value > best_value):
                    best_value = value
                    best_epoch = metrics['epoch']

        return best_epoch

    def get_metrics_summary(self) -> Dict[str, Any]:
        """获取指标摘要"""
        if not self.metrics_history:
            return {'error': 'No metrics available'}

        latest_metrics = self.metrics_history[-1]

        # 计算各项指标的改进情况
        if len(self.metrics_history) > 1:
            previous_metrics = self.metrics_history[-2]
            improvements = {}

            for key in ['total_loss', 'policy_loss', 'value_loss']:
                if key in latest_metrics and key in previous_metrics:
                    improvement = previous_metrics[key] - latest_metrics[key]
                    improvements[key + '_improvement'] = improvement

            latest_metrics.update(improvements)

        return latest_metrics


class EarlyStopping:
    """早停机制"""

    def __init__(self, patience: int = 10, min_delta: float = 0.0,
                 restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None
        self.early_stop = False

    def __call__(self, val_loss: float, model: torch.nn.Module) -> bool:
        """检查是否应该早停"""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best_weights and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)
                return True

        return False

    