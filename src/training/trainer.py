"""
围棋模型训练器

包含模型训练的核心逻辑，支持版本管理和元数据记录。
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datetime import datetime
from typing import Dict, Any, Optional

# 本地模块
from ..model.network import GoModel
from ..model.utils import save_model_with_versioning, export_to_onnx_with_versioning


class Trainer:
    """围棋模型训练器"""

    def __init__(self, model: GoModel, config: Dict[str, Any] = None):
        """
        初始化训练器

        Args:
            model: 要训练的模型
            config: 训练配置
        """
        self.model = model
        self.config = config or {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 训练参数
        self.learning_rate = self.config.get('learning_rate', 0.001)

        # 将模型移到设备
        self.model.to(self.device)

        # 优化器
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # 损失函数
        self.policy_loss_fn = nn.CrossEntropyLoss()
        self.value_loss_fn = nn.MSELoss()

        # 训练元数据初始化
        self.training_metadata = self._initialize_metadata()

    def _initialize_metadata(self) -> Dict[str, Any]:
        """初始化训练元数据"""
        return {
            'session_info': {
                'start_time': datetime.now().isoformat(),
                'device': str(self.device),
                'model_parameters': sum(p.numel() for p in self.model.parameters()),
                'training_mode': self.config.get('training_mode', 'unknown')
            },
            'model_config': {
                'board_size': self.model.board_size,
                'num_channels': self.model.num_channels,
                'num_residual_blocks': len(self.model.residual_blocks),
            },
            'training_config': {
                'learning_rate': self.learning_rate,
                'optimizer': 'Adam',
                'batch_size': self.config.get('batch_size', 32),
                'epochs': self.config.get('epochs', 10),
                'num_games': self.config.get('num_games', 100)
            },
            'version_history': []
        }

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        训练一个epoch

        Args:
            train_loader: 训练数据加载器

        Returns:
            epoch_metrics: 本epoch的指标
        """
        self.model.train()
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        for batch_idx, (states, target_policies, target_values) in enumerate(train_loader):
            states = states.to(self.device)
            target_policies = target_policies.to(self.device)
            target_values = target_values.to(self.device)

            # 前向传播
            policy_logits, pred_values = self.model(states)

            # 计算损失
            policy_loss = self.policy_loss_fn(policy_logits, target_policies)
            value_loss = self.value_loss_fn(pred_values, target_values)
            loss = policy_loss + value_loss

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 累计损失
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1

            # 定期打印进度
            if (batch_idx + 1) % 10 == 0:
                print(f"Batch [{batch_idx+1}/{len(train_loader)}], "
                      f"Loss: {loss.item():.4f}, Policy Loss: {policy_loss.item():.4f}, "
                      f"Value Loss: {value_loss.item():.4f}")

        # 计算平均损失
        avg_loss = total_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        avg_value_loss = total_value_loss / num_batches

        return {
            'loss': avg_loss,
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss
        }

    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        验证模型

        Args:
            val_loader: 验证数据加载器

        Returns:
            val_metrics: 验证指标
        """
        self.model.eval()
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for states, target_policies, target_values in val_loader:
                states = states.to(self.device)
                target_policies = target_policies.to(self.device)
                target_values = target_values.to(self.device)

                # 前向传播
                policy_logits, pred_values = self.model(states)

                # 计算损失
                policy_loss = self.policy_loss_fn(policy_logits, target_policies)
                value_loss = self.value_loss_fn(pred_values, target_values)
                loss = policy_loss + value_loss

                # 累计损失
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                num_batches += 1

        # 计算平均损失
        avg_loss = total_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        avg_value_loss = total_value_loss / num_batches

        return {
            'loss': avg_loss,
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss
        }

    def train(self, train_loader: DataLoader, val_loader: DataLoader = None,
              num_epochs: int = 10, save_path: str = None) -> Dict[str, list]:
        """
        完整训练流程（保持向后兼容）

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器（可选）
            num_epochs: 训练轮数
            save_path: 模型保存路径（可选）

        Returns:
            history: 训练历史
        """
        print(f"Starting training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters())}")

        history = {
            'train_loss': [],
            'train_policy_loss': [],
            'train_value_loss': [],
            'val_loss': [],
            'val_policy_loss': [],
            'val_value_loss': []
        }

        for epoch in range(num_epochs):
            print(f"\nEpoch [{epoch+1}/{num_epochs}]")

            # 训练
            train_metrics = self.train_epoch(train_loader)
            history['train_loss'].append(train_metrics['loss'])
            history['train_policy_loss'].append(train_metrics['policy_loss'])
            history['train_value_loss'].append(train_metrics['value_loss'])

            # 验证
            if val_loader:
                val_metrics = self.validate(val_loader)
                history['val_loss'].append(val_metrics['loss'])
                history['val_policy_loss'].append(val_metrics['policy_loss'])
                history['val_value_loss'].append(val_metrics['value_loss'])

                print(f"Train Loss: {train_metrics['loss']:.4f}, "
                      f"Val Loss: {val_metrics['loss']:.4f}")
            else:
                print(f"Train Loss: {train_metrics['loss']:.4f}")

            # 保存检查点
            if save_path and (epoch + 1) % 5 == 0:
                checkpoint_path = f"{save_path}_epoch_{epoch+1}.pth"
                self.save_checkpoint(checkpoint_path, epoch, train_metrics)

        print("\nTraining completed!")
        return history

    def train_with_versioning(self, train_loader: DataLoader, val_loader: DataLoader = None,
                             models_dir: str = "models", training_mode: str = "training",
                             num_epochs: int = 10, export_onnx: bool = True) -> Dict[str, Any]:
        """
        带版本管理的完整训练流程

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器（可选）
            models_dir: 模型保存目录
            training_mode: 训练模式
            num_epochs: 训练轮数
            export_onnx: 是否导出ONNX模型

        Returns:
            Dict: 包含训练历史和保存信息的字典
        """
        print(f"Starting versioned training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters())}")

        # 更新元数据
        self.training_metadata['session_info']['training_mode'] = training_mode
        self.training_metadata['training_config']['epochs'] = num_epochs

        history = {
            'train_loss': [],
            'train_policy_loss': [],
            'train_value_loss': [],
            'val_loss': [],
            'val_policy_loss': [],
            'val_value_loss': []
        }

        best_loss = float('inf')
        best_epoch = 0

        for epoch in range(num_epochs):
            print(f"\nEpoch [{epoch+1}/{num_epochs}]")

            # 训练
            train_metrics = self.train_epoch(train_loader)
            history['train_loss'].append(train_metrics['loss'])
            history['train_policy_loss'].append(train_metrics['policy_loss'])
            history['train_value_loss'].append(train_metrics['value_loss'])

            # 记录版本历史
            version_record = {
                'epoch': epoch + 1,
                'timestamp': datetime.now().isoformat(),
                'train_metrics': train_metrics
            }

            # 验证
            if val_loader:
                val_metrics = self.validate(val_loader)
                history['val_loss'].append(val_metrics['loss'])
                history['val_policy_loss'].append(val_metrics['policy_loss'])
                history['val_value_loss'].append(val_metrics['value_loss'])
                version_record['val_metrics'] = val_metrics

                print(f"Train Loss: {train_metrics['loss']:.4f}, "
                      f"Val Loss: {val_metrics['loss']:.4f}")

                # 更新最佳损失
                if val_metrics['loss'] < best_loss:
                    best_loss = val_metrics['loss']
                    best_epoch = epoch + 1
            else:
                print(f"Train Loss: {train_metrics['loss']:.4f}")
                if train_metrics['loss'] < best_loss:
                    best_loss = train_metrics['loss']
                    best_epoch = epoch + 1

            self.training_metadata['version_history'].append(version_record)

            # 保存检查点到会话目录
            if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
                session_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{training_mode}"
                session_dir = f"{models_dir}/{session_id}"
                checkpoint_dir = f"{session_dir}/checkpoints"
                os.makedirs(checkpoint_dir, exist_ok=True)
                checkpoint_path = f"{checkpoint_dir}/epoch_{epoch+1}.pth"
                self.save_checkpoint(checkpoint_path, epoch, train_metrics)

        # 完成训练元数据
        self.training_metadata['session_info']['end_time'] = datetime.now().isoformat()
        self.training_metadata['session_info']['total_epochs'] = num_epochs
        self.training_metadata['session_info']['best_epoch'] = best_epoch
        self.training_metadata['session_info']['best_loss'] = best_loss

        # 计算最终性能指标
        final_metrics = {
            'loss': best_loss,
            'accuracy': 1.0 - best_loss if best_loss < 1.0 else 0.0,  # 简单估算
            'epoch': best_epoch
        }

        # 保存最终模型
        version = len(self.training_metadata['version_history']) // 5 + 1  # 每5个epoch一个版本
        save_result = save_model_with_versioning(
            model=self.model,
            models_dir=models_dir,
            training_mode=training_mode,
            metadata=self.training_metadata,
            metrics=final_metrics,
            version=version,
            is_final=True
        )

        print(f"\nTraining completed!")
        print(f"Best loss: {best_loss:.4f} at epoch {best_epoch}")
        print(f"Model saved to: {save_result['model_path']}")

        # 导出ONNX模型
        onnx_path = None
        if export_onnx:
            try:
                onnx_path = export_to_onnx_with_versioning(
                    model_path=save_result['model_path'],
                    session_dir=save_result['session_dir'],
                    model_filename=save_result['model_filename']
                )
            except Exception as e:
                print(f"Warning: ONNX export failed: {e}")

        return {
            'history': history,
            'save_result': save_result,
            'onnx_path': onnx_path,
            'best_loss': best_loss,
            'best_epoch': best_epoch,
            'metadata': self.training_metadata
        }

    def save_checkpoint(self, filepath: str, epoch: int, metrics: Dict[str, float]):
        """
        保存训练检查点

        Args:
            filepath: 保存路径
            epoch: 当前epoch
            metrics: 训练指标
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """
        加载训练检查点

        Args:
            filepath: 检查点路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        print(f"Checkpoint loaded from {filepath}")
        print(f"Epoch: {checkpoint['epoch']}, Metrics: {checkpoint['metrics']}")