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
from ..utils.device import DeviceManager
from ..utils.logger import Logger


class Trainer:
    """围棋模型训练器"""

    def __init__(self, model: GoModel, config: Dict[str, Any] = None, session_id: str = None, logger: Optional[Logger] = None):
        """
        初始化训练器

        Args:
            model: 要训练的模型
            config: 训练配置
            session_id: 外部传入的会话ID，如果为None则自动生成
            logger: TensorBoard日志记录器，可选
        """
        self.model = model
        self.config = config or {}

        # 使用外部传入的session_id或生成新的
        if session_id:
            self.session_id = session_id
            training_mode = self.config.get('training_mode', 'training')
            self.session_id_full = f"{self.session_id}_{training_mode}"
        else:
            # 生成统一的会话ID（训练开始时间戳）
            from datetime import datetime
            training_mode = self.config.get('training_mode', 'training')
            self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.session_id_full = f"{self.session_id}_{training_mode}"

        # 设备管理
        use_gpu = self.config.get('use_gpu', None) if isinstance(config, dict) else None
        if isinstance(config, dict) and 'train_config' in config:
            use_gpu = config['train_config'].get('use_gpu', None)

        self.device_manager = DeviceManager(use_gpu)
        self.device = self.device_manager.device

        # TensorBoard日志记录器
        self.logger = logger

        # 将模型配置到设备
        self.model = self.device_manager.configure_model(self.model)

        # 训练参数
        self.learning_rate = self.config.get('learning_rate', 0.001)

        # 优化器
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # 损失函数配置
        policy_loss_type = self.config.get('policy_loss', 'bce')
        value_loss_type = self.config.get('value_loss', 'mse')

        # 策略损失函数
        if policy_loss_type == 'bce':
            self.policy_loss_fn = nn.BCEWithLogitsLoss()
            print("使用 BCEWithLogitsLoss 作为策略损失函数")
        elif policy_loss_type == 'kldiv':
            self.policy_loss_fn = nn.KLDivLoss(reduction='batchmean')
            print("使用 KLDivLoss 作为策略损失函数")
        elif policy_loss_type == 'focal':
            self.policy_loss_fn = self._create_focal_loss()
            print("使用 Focal Loss 作为策略损失函数")
        elif policy_loss_type == 'alphazero':
            self.policy_loss_fn = self._create_alphazero_policy_loss()
            print("使用 AlphaZero Policy Loss (Cross-Entropy) 作为策略损失函数")
        else:
            self.policy_loss_fn = nn.BCEWithLogitsLoss()
            print(f"未知的策略损失类型 {policy_loss_type}，使用默认的 BCEWithLogitsLoss")

        # 价值损失函数
        if value_loss_type == 'mse':
            self.value_loss_fn = nn.MSELoss()
            print("使用 MSE 作为价值损失函数")
        elif value_loss_type == 'bce':
            self.value_loss_fn = nn.BCEWithLogitsLoss()
            print("使用 BCEWithLogitsLoss 作为价值损失函数")
        elif value_loss_type == 'huber':
            self.value_loss_fn = nn.HuberLoss()
            print("使用 Huber Loss 作为价值损失函数")
        else:
            self.value_loss_fn = nn.MSELoss()
            print(f"未知的价值损失类型 {value_loss_type}，使用默认的 MSE")

        # 损失权重
        self.policy_weight = self.config.get('policy_weight', 1.0)
        self.value_weight = self.config.get('value_weight', 1.0)
        self.reg_weight = self.config.get('reg_weight', 1e-4)  # L2 regularization weight for AlphaZero
        print(f"策略损失权重: {self.policy_weight}, 价值损失权重: {self.value_weight}")

        if self.config.get('loss_type') == 'alphazero':
            print(f"AlphaZero L2正则化权重: {self.reg_weight}")

        # 训练元数据初始化
        self.training_metadata = self._initialize_metadata()

    def _create_focal_loss(self, alpha: float = 1.0, gamma: float = 2.0):
        """创建 Focal Loss 用于处理类别不平衡"""
        class FocalLoss(nn.Module):
            def __init__(self, alpha=1.0, gamma=2.0):
                super().__init__()
                self.alpha = alpha
                self.gamma = gamma
                self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

            def forward(self, inputs, targets):
                bce_loss = self.bce_loss(inputs, targets)
                pt = torch.exp(-bce_loss)
                focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
                return focal_loss.mean()

        return FocalLoss(alpha, gamma)

    def _create_alphazero_policy_loss(self):
        """创建 AlphaZero 策略损失 (Cross-Entropy)"""
        class AlphaZeroPolicyLoss(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, policy_logits, target_policies):
                # AlphaZero uses cross-entropy: -∑πₐ·log(pₐ)
                # where πₐ are target probabilities (MCTS visit counts)
                # and pₐ are model probabilities (softmax of logits)
                log_probs = torch.log_softmax(policy_logits, dim=1)
                # Cross-entropy: -∑target * log(prediction)
                cross_entropy = -(target_policies * log_probs).sum(dim=1)
                return cross_entropy.mean()

        return AlphaZeroPolicyLoss()

    def _compute_loss(self, policy_logits: torch.Tensor, target_policies: torch.Tensor,
                     pred_values: torch.Tensor, target_values: torch.Tensor) -> tuple:
        """
        计算加权损失 (支持AlphaZero损失)

        Args:
            policy_logits: 策略预测
            target_policies: 策略目标
            pred_values: 价值预测
            target_values: 价值目标

        Returns:
            policy_loss, value_loss, total_loss (包含AlphaZero的正则化项)
        """
        # 策略损失
        if isinstance(self.policy_loss_fn, nn.KLDivLoss):
            # KLDivLoss需要log概率和目标概率
            log_probs = torch.log_softmax(policy_logits, dim=1)
            policy_loss = self.policy_loss_fn(log_probs, target_policies)
        else:
            policy_loss = self.policy_loss_fn(policy_logits, target_policies)

        # 价值损失
        if isinstance(self.value_loss_fn, nn.BCEWithLogitsLoss):
            # 将±1的目标值转换为0/1用于BCE
            target_values_bce = (target_values + 1.0) / 2.0
            value_loss = self.value_loss_fn(pred_values, target_values_bce)
        else:
            value_loss = self.value_loss_fn(pred_values, target_values)

        # AlphaZero正则化项: L2正则化
        reg_loss = 0.0
        if self.config.get('loss_type') == 'alphazero' and self.reg_weight > 0:
            l2_reg = torch.tensor(0.0, device=self.device)
            for param in self.model.parameters():
                l2_reg += torch.norm(param, p=2)
            reg_loss = self.reg_weight * l2_reg

        # 加权总损失 (AlphaZero: L(θ) = L_Policy + c₁·L_Value + c₂·L_Reg)
        total_loss = (self.policy_weight * policy_loss +
                     self.value_weight * value_loss +
                     reg_loss)

        return policy_loss, value_loss, total_loss

    def _initialize_metadata(self) -> Dict[str, Any]:
        """初始化训练元数据"""
        return {
            'session_info': {
                'session_id': self.session_id,  # 使用纯时间戳作为会话ID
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
        failed_batches = 0

        try:
            for batch_idx, (states, target_policies, target_values) in enumerate(train_loader):
                try:
                    states, target_policies, target_values = self.device_manager.move_to_device(
                        states, target_policies, target_values
                    )

                    # 验证输入数据
                    if states.dim() != 4:
                        raise ValueError(f"期望4D输入，得到{states.dim()}D")
                    if target_policies.dim() != 2:
                        raise ValueError(f"期望2D策略目标，得到{target_policies.dim()}D")

                    # 前向传播
                    policy_logits, pred_values = self.model(states)

                    # 检查模型输出
                    if torch.isnan(policy_logits).any() or torch.isnan(pred_values).any():
                        print(f"警告: 批次 {batch_idx+1} 包含NaN输出，跳过此批次")
                        failed_batches += 1
                        continue

                    # 计算损失
                    policy_loss, value_loss, loss = self._compute_loss(
                        policy_logits, target_policies, pred_values, target_values
                    )

                    # 检查损失值
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"警告: 批次 {batch_idx+1} 损失异常，跳过此批次")
                        failed_batches += 1
                        continue

                    # 反向传播
                    self.optimizer.zero_grad()
                    loss.backward()

                    # 梯度裁剪防止梯度爆炸
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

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

                        # TensorBoard日志记录
                        if self.logger:
                            step = batch_idx + 1
                            self.logger.log_scalar("Loss/Total_Loss_Batch", loss.item(), step)
                            self.logger.log_scalar("Loss/Policy_Loss_Batch", policy_loss.item(), step)
                            self.logger.log_scalar("Loss/Value_Loss_Batch", value_loss.item(), step)

                except RuntimeError as e:
                    print(f"错误: 批次 {batch_idx+1} 训练失败 - {str(e)}")
                    failed_batches += 1
                    continue
                except Exception as e:
                    print(f"未知错误: 批次 {batch_idx+1} - {str(e)}")
                    failed_batches += 1
                    continue

        except Exception as e:
            print(f"严重错误: epoch训练失败 - {str(e)}")
            raise

        if failed_batches > 0:
            print(f"警告: 本epoch有 {failed_batches} 个批次训练失败")

        if num_batches == 0:
            raise RuntimeError("本epoch没有任何成功训练的批次")

        # 计算平均损失
        avg_loss = total_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        avg_value_loss = total_value_loss / num_batches

        # TensorBoard日志记录 - 周期级别
        if self.logger:
            self.logger.log_scalar("Loss/Total_Loss_Epoch", avg_loss)
            self.logger.log_scalar("Loss/Policy_Loss_Epoch", avg_policy_loss)
            self.logger.log_scalar("Loss/Value_Loss_Epoch", avg_value_loss)
            self.logger.log_scalar("Training/Successful_Batches", num_batches)
            self.logger.log_scalar("Training/Failed_Batches", failed_batches)

        return {
            'loss': avg_loss,
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss,
            'successful_batches': num_batches,
            'failed_batches': failed_batches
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
        failed_batches = 0

        try:
            with torch.no_grad():
                for batch_idx, (states, target_policies, target_values) in enumerate(val_loader):
                    try:
                        states, target_policies, target_values = self.device_manager.move_to_device(
                            states, target_policies, target_values
                        )

                        # 验证输入数据
                        if states.dim() != 4:
                            raise ValueError(f"期望4D输入，得到{states.dim()}D")

                        # 前向传播
                        policy_logits, pred_values = self.model(states)

                        # 检查模型输出
                        if torch.isnan(policy_logits).any() or torch.isnan(pred_values).any():
                            print(f"警告: 验证批次 {batch_idx+1} 包含NaN输出，跳过")
                            failed_batches += 1
                            continue

                        # 计算损失
                        policy_loss, value_loss, loss = self._compute_loss(
                            policy_logits, target_policies, pred_values, target_values
                        )

                        # 检查损失值
                        if torch.isnan(loss) or torch.isinf(loss):
                            print(f"警告: 验证批次 {batch_idx+1} 损失异常，跳过")
                            failed_batches += 1
                            continue

                        # 累计损失
                        total_loss += loss.item()
                        total_policy_loss += policy_loss.item()
                        total_value_loss += value_loss.item()
                        num_batches += 1

                    except Exception as e:
                        print(f"错误: 验证批次 {batch_idx+1} 失败 - {str(e)}")
                        failed_batches += 1
                        continue

        except Exception as e:
            print(f"严重错误: 验证失败 - {str(e)}")
            raise

        if failed_batches > 0:
            print(f"警告: 验证中有 {failed_batches} 个批次失败")

        if num_batches == 0:
            raise RuntimeError("验证没有任何成功处理的批次")

        # 计算平均损失
        avg_loss = total_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        avg_value_loss = total_value_loss / num_batches

        return {
            'loss': avg_loss,
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss,
            'successful_batches': num_batches,
            'failed_batches': failed_batches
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

            # TensorBoard日志记录 - 学习率和超参数
            if self.logger:
                current_lr = self.optimizer.param_groups[0]['lr']
                self.logger.log_scalar("Hyperparam/Learning_Rate", current_lr, epoch + 1)
                self.logger.log_scalar("Training/Epoch", epoch + 1, epoch + 1)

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
                session_dir = f"{models_dir}/{self.session_id}"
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