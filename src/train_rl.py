"""
AlphaZero RL训练脚本
使用MCTS生成的自我对弈数据进行强化学习训练
"""

import os
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time
from datetime import datetime
from evolution_manager import EvolutionManager
from go_model import GoModel


class RLTrainer:
    """AlphaZero RL训练器"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self.manager = EvolutionManager()

        print(f"🚀 RL Trainer initialized")
        print(f"   Device: {self.device}")
        print(f"   Best model: {self.manager.get_current_best_model()}")

    def load_model(self, model_path: str = None):
        """加载模型"""
        if model_path is None:
            model_path = self.manager.get_current_best_model()

        print(f"📁 Loading model from: {model_path}")

        try:
            # 尝试加载完整的模型
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

            if isinstance(checkpoint, dict):
                # 如果是checkpoint格式，尝试提取模型
                if 'model' in checkpoint:
                    model = checkpoint['model']
                elif 'state_dict' in checkpoint:
                    # 需要重新创建模型并加载权重
                    model = self._create_model()
                    model.load_state_dict(checkpoint['state_dict'])
                else:
                    # 假设整个字典就是state_dict
                    model = self._create_model()
                    model.load_state_dict(checkpoint)
            else:
                # 直接是模型对象
                model = checkpoint

            model = model.to(self.device)
            model.eval()

            print(f"   ✅ Model loaded successfully!")
            print(f"   Model type: {type(model)}")

            # 打印模型参数数量
            total_params = sum(p.numel() for p in model.parameters())
            print(f"   Total parameters: {total_params:,}")

            return model

        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            print(f"   Trying to create a new model...")

            # 创建新模型作为fallback
            model = self._create_model()
            model = model.to(self.device)
            model.eval()

            print(f"   ✅ Created new model as fallback")
            return model

    def _create_model(self):
        """创建新模型"""
        from go_model import create_model

        # 创建模型（使用默认参数）
        model = create_model(
            board_size=19,
            num_channels=128,
            num_residual_blocks=5
        )

        return model

    def load_training_data(self, data_path: str = None):
        """加载训练数据"""
        if data_path is None:
            data_path = self.manager.get_current_data_path()

        print(f"📊 Loading training data from: {data_path}")

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Training data not found: {data_path}")

        data = np.load(data_path)
        states = torch.tensor(data['states'], dtype=torch.float32)
        policies = torch.tensor(data['policies'], dtype=torch.float32)
        values = torch.tensor(data['values'], dtype=torch.float32)

        print(f"   Data shapes: states={states.shape}, policies={policies.shape}, values={values.shape}")

        # 调整states维度 (从 (N, 1, 3, 19, 19) 到 (N, 3, 19, 19))
        if states.dim() == 5 and states.shape[1] == 1:
            states = states.squeeze(1)
            print(f"   Reshaped states to: {states.shape}")

        return states, policies, values

    def create_data_loader(self, states, policies, values):
        """创建数据加载器"""
        dataset = TensorDataset(states, policies, values)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.get('batch_size', 32),
            shuffle=True,
            num_workers=0,  # 避免多进程问题
            pin_memory=True if self.device.type == 'cuda' else False
        )
        return dataloader

    def train_one_epoch(self, model, dataloader, optimizer, epoch):
        """训练一个epoch"""
        model.train()
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        for batch_idx, (states, mcts_probs, winners) in enumerate(dataloader):
            # 移动数据到设备
            states = states.to(self.device)
            mcts_probs = mcts_probs.to(self.device)
            winners = winners.to(self.device)

            # 前向传播
            policy_logits, value_pred = model(states)

            # 计算损失
            # Value Loss: MSE (预测胜率 vs 实际胜负)
            value_loss = F.mse_loss(value_pred.squeeze(-1), winners)

            # Policy Loss: KL散度 (预测概率 vs MCTS概率)
            # 使用 log_softmax + sum * target 是标准的 KL 散度实现
            log_policy = F.log_softmax(policy_logits, dim=1)

            # 确保策略维度匹配
            if log_policy.shape[1] != mcts_probs.shape[1]:
                print(f"⚠️  Dimension mismatch: policy_logits={log_policy.shape}, mcts_probs={mcts_probs.shape}")
                # 调整维度
                min_size = min(log_policy.shape[1], mcts_probs.shape[1])
                log_policy = log_policy[:, :min_size]
                mcts_probs = mcts_probs[:, :min_size]

            policy_loss = -torch.sum(mcts_probs * log_policy, dim=1).mean()

            # 总损失 (通常 1:1 权重，但可调整)
            value_weight = self.config.get('value_weight', 1.0)
            policy_weight = self.config.get('policy_weight', 1.0)
            loss = value_weight * value_loss + policy_weight * policy_loss

            # 反向传播
            optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪（防止梯度爆炸）
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.get('grad_clip'))

            optimizer.step()

            # 统计
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1

            # 打印进度
            if batch_idx % 10 == 0:
                print(f"   Epoch {epoch}, Batch {batch_idx}/{len(dataloader)}: "
                      f"Loss={loss.item():.4f}, Policy={policy_loss.item():.4f}, Value={value_loss.item():.4f}")

        avg_loss = total_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        avg_value_loss = total_value_loss / num_batches

        return avg_loss, avg_policy_loss, avg_value_loss

    def validate_model(self, model, dataloader):
        """验证模型"""
        model.eval()
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for states, mcts_probs, winners in dataloader:
                states = states.to(self.device)
                mcts_probs = mcts_probs.to(self.device)
                winners = winners.to(self.device)

                policy_logits, value_pred = model(states)

                # 计算损失
                value_loss = F.mse_loss(value_pred.squeeze(-1), winners)
                log_policy = F.log_softmax(policy_logits, dim=1)

                # 确保维度匹配
                if log_policy.shape[1] != mcts_probs.shape[1]:
                    min_size = min(log_policy.shape[1], mcts_probs.shape[1])
                    log_policy = log_policy[:, :min_size]
                    mcts_probs = mcts_probs[:, :min_size]

                policy_loss = -torch.sum(mcts_probs * log_policy, dim=1).mean()
                loss = self.config.get('value_weight', 1.0) * value_loss + self.config.get('policy_weight', 1.0) * policy_loss

                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        avg_value_loss = total_value_loss / num_batches

        return avg_loss, avg_policy_loss, avg_value_loss

    def train(self):
        """主训练函数"""
        print("🎯 Starting RL Training...")

        # 1. 加载模型和数据
        model = self.load_model()
        states, policies, values = self.load_training_data()

        # 2. 创建数据加载器
        train_size = int(0.9 * len(states))  # 90%训练，10%验证
        train_states = states[:train_size]
        train_policies = policies[:train_size]
        train_values = values[:train_size]

        val_states = states[train_size:]
        val_policies = policies[train_size:]
        val_values = values[train_size:]

        train_loader = self.create_data_loader(train_states, train_policies, train_values)
        val_loader = self.create_data_loader(val_states, val_policies, val_values)

        print(f"   Training samples: {len(train_states)}")
        print(f"   Validation samples: {len(val_states)}")

        # 3. 设置优化器
        learning_rate = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 1e-4)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        # 4. 训练循环
        num_epochs = self.config.get('num_epochs', 5)
        best_val_loss = float('inf')
        patience = self.config.get('patience', 3)
        patience_counter = 0

        print(f"   Training for {num_epochs} epochs...")

        for epoch in range(num_epochs):
            print(f"\n📚 Epoch {epoch + 1}/{num_epochs}")

            # 训练
            start_time = time.time()
            train_loss, train_policy_loss, train_value_loss = self.train_one_epoch(
                model, train_loader, optimizer, epoch + 1
            )
            train_time = time.time() - start_time

            # 验证
            val_loss, val_policy_loss, val_value_loss = self.validate_model(model, val_loader)

            # 打印结果
            print(f"   ⏱️  Train time: {train_time:.2f}s")
            print(f"   📊 Train Loss: {train_loss:.4f} (Policy: {train_policy_loss:.4f}, Value: {train_value_loss:.4f})")
            print(f"   📊 Val Loss: {val_loss:.4f} (Policy: {val_policy_loss:.4f}, Value: {val_value_loss:.4f})")

            # 保存检查点
            self.manager.save_training_checkpoint(
                epoch + 1, val_loss,
                {
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'train_policy_loss': train_policy_loss,
                    'val_policy_loss': val_policy_loss,
                    'train_value_loss': train_value_loss,
                    'val_value_loss': val_value_loss,
                    'learning_rate': learning_rate
                }
            )

            # 早停检查
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                # 保存最佳模型
                candidate_path = os.path.join("models", "candidate.pth")
                torch.save(model, candidate_path)
                print(f"   💾 New best model saved to {candidate_path}")

            else:
                patience_counter += 1
                print(f"   ⏸️  No improvement for {patience_counter} epochs")

            if patience_counter >= patience:
                print(f"   🛑 Early stopping triggered after {patience} epochs without improvement")
                break

        print("\n✅ RL Training completed!")

        # 5. 完成训练，更新进化管理器状态
        candidate_path = os.path.join("models", "candidate.pth")
        if os.path.exists(candidate_path):
            training_metrics = {
                'final_val_loss': best_val_loss,
                'num_epochs': epoch + 1,
                'learning_rate': learning_rate,
                'batch_size': self.config.get('batch_size', 32)
            }

            self.manager.complete_training(candidate_path, training_metrics)
            return candidate_path
        else:
            print("❌ No trained model found!")
            return None


def main():
    """主函数"""
    print("🚀 AlphaZero RL Training Pipeline")
    print("=" * 50)

    # 训练配置
    config = {
        'learning_rate': 0.0001,  # 降低学习率防止梯度爆炸
        'weight_decay': 1e-4,
        'batch_size': 16,  # 减小批次大小
        'num_epochs': 5,  # RL通常只训练几轮
        'value_weight': 1.0,
        'policy_weight': 1.0,
        'grad_clip': 0.5,  # 更严格的梯度裁剪
        'patience': 3,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    print("⚙️  Training Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")

    try:
        # 创建训练器并开始训练
        trainer = RLTrainer(config)
        candidate_model_path = trainer.train()

        if candidate_model_path:
            print(f"\n🎉 Training successful! Candidate model: {candidate_model_path}")
            print("   Ready for arena evaluation!")
        else:
            print("\n❌ Training failed!")

    except Exception as e:
        print(f"\n❌ Training error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()