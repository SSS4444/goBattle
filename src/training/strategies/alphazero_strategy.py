"""
AlphaZero training strategy implementation.
Implements MCTS-based self-play, data collection, and training loop.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Any, List, Tuple, Optional
import threading
import queue
import time
from collections import deque
import copy

from .base_strategy import TrainingStrategy
from ...mcts import MCTSTree, BatchedMCTSEngine
from ...game.engine import GoGame


class AlphaZeroDataset(Dataset):
    """Dataset for AlphaZero training data."""

    def __init__(self, data: List[Tuple[torch.Tensor, np.ndarray, float]]):
        """
        Initialize AlphaZero dataset.

        Args:
            data: List of (state, mcts_policy, value) tuples
        """
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        state, mcts_policy, value = self.data[idx]
        return state, torch.tensor(mcts_policy, dtype=torch.float32), torch.tensor(value, dtype=torch.float32)

    def add_data(self, new_data: List[Tuple[torch.Tensor, np.ndarray, float]]):
        """Add new data to dataset."""
        self.data.extend(new_data)

    def clear(self):
        """Clear all data."""
        self.data.clear()


class ReplayBuffer:
    """Replay buffer for AlphaZero training data."""

    def __init__(self, max_size: int = 100000):
        """
        Initialize replay buffer.

        Args:
            max_size: Maximum number of positions to store
        """
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)

    def add(self, state: torch.Tensor, mcts_policy: np.ndarray, value: float):
        """Add experience to buffer."""
        self.buffer.append((state, mcts_policy, value))

    def add_batch(self, batch: List[Tuple[torch.Tensor, np.ndarray, float]]):
        """Add batch of experiences to buffer."""
        for experience in batch:
            self.buffer.append(experience)

    def sample(self, batch_size: int) -> List[Tuple[torch.Tensor, np.ndarray, float]]:
        """Sample batch of experiences."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]

    def __len__(self):
        return len(self.buffer)

    def clear(self):
        """Clear buffer."""
        self.buffer.clear()


class AlphaZeroStrategy(TrainingStrategy):
    """
    AlphaZero training strategy with MCTS-based self-play.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device, config: Any):
        """
        Initialize AlphaZero strategy.

        Args:
            model: Neural network model
            device: Device to run on
            config: Configuration with AlphaZero parameters
        """
        super().__init__(model, device, config)

        # AlphaZero parameters
        self.mcts_simulations = config.get('mcts_simulations', 800)
        self.c_puct = config.get('c_puct', 1.0)
        self.dirichlet_alpha = config.get('dirichlet_alpha', 0.3)
        self.dirichlet_frac = config.get('dirichlet_frac', 0.25)
        self.temperature_threshold = config.get('temperature_threshold', 30)
        self.batch_size = config.get('batch_size', 32)
        self.num_games = config.get('num_games', 100)
        self.replay_buffer_size = config.get('replay_buffer_size', 100000)

        # Training parameters
        self.num_epochs = config.get('epochs', 10)
        self.checkpoint_freq = config.get('checkpoint_freq', 10)

        # Data collection
        self.replay_buffer = ReplayBuffer(max_size=self.replay_buffer_size)
        self.current_dataset = None

        # MCTS engine
        self.mcts_engine = MCTSTree(
            model=self.model,
            device=self.device,
            c_puct=self.c_puct,
            num_simulations=self.mcts_simulations,
            dirichlet_alpha=self.dirichlet_alpha,
            dirichlet_frac=self.dirichlet_frac
        )

        # Statistics
        self.games_played = 0
        self.positions_collected = 0

    def collect_data(self, num_games: int) -> List[Tuple[torch.Tensor, np.ndarray, float]]:
        """
        Collect training data through MCTS self-play.

        Args:
            num_games: Number of games to play

        Returns:
            List of (state, mcts_policy, value) tuples
        """
        print(f"开始收集 {num_games} 局 MCTS 自对弈数据...")
        collected_data = []

        for game_idx in range(num_games):
            game_data = self._play_selfplay_game()
            collected_data.extend(game_data)
            self.games_played += 1

            if (game_idx + 1) % 10 == 0:
                print(f"完成 {game_idx + 1}/{num_games} 局游戏，收集了 {len(collected_data)} 个位置")

        print(f"数据收集完成: {len(collected_data)} 个位置来自 {num_games} 局游戏")
        self.positions_collected += len(collected_data)

        return collected_data

    def _play_selfplay_game(self) -> List[Tuple[torch.Tensor, np.ndarray, float]]:
        """
        Play one self-play game using MCTS.

        Returns:
            List of (state, mcts_policy, value) tuples
        """
        game = GoGame(board_size=self.config.get('board_size', 19))
        game_data = []
        move_count = 0

        while not game.is_game_over():
            # Determine temperature
            temperature = 1.0 if move_count < self.temperature_threshold else 0.1

            # Get current state
            state_tensor = torch.FloatTensor(game.get_board_state())

            # MCTS search
            mcts_policy, value_estimate = self.mcts_engine.search(game, temperature)

            # Store position data
            game_data.append((state_tensor.clone(), mcts_policy.copy(), value_estimate))

            # Select move based on MCTS policy
            if temperature == 0:
                action_idx = np.argmax(mcts_policy)
            else:
                action_idx = np.random.choice(len(mcts_policy), p=mcts_policy)

            # Convert flat index to coordinates
            if action_idx == game.board_size * game.board_size:  # Pass move
                row, col = -1, -1
            else:
                row = action_idx // game.board_size
                col = action_idx % game.board_size

            # Make move
            if not game.make_move(row, col):
                # Invalid move - should not happen with proper MCTS
                print(f"警告: MCTS 选择了非法动作 ({row}, {col})")
                break

            move_count += 1

        # Determine game outcome
        winner = game.get_winner()
        final_value = 1.0 if winner == game.current_player else -1.0

        # Assign final values to all positions (flip for alternating players)
        final_data = []
        for i, (state, policy, _) in enumerate(game_data):
            # Alternate value based on player to move
            if i % 2 == 0:
                position_value = final_value
            else:
                position_value = -final_value

            final_data.append((state, policy, position_value))

        return final_data

    def train_epoch(self, optimizer: torch.optim.Optimizer,
                   loss_fn: torch.nn.Module) -> Dict[str, float]:
        """
        Train for one epoch using replay buffer.

        Args:
            optimizer: Optimizer for model parameters
            loss_fn: Loss function (should be AlphaZeroLoss)

        Returns:
            Dictionary of training metrics
        """
        if len(self.replay_buffer) == 0:
            print("重放缓冲区为空，跳过训练")
            return {'total_loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}

        self.model.train()
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        # Create data loader from replay buffer
        batch_size = min(self.batch_size, len(self.replay_buffer))
        num_batches_per_epoch = len(self.replay_buffer) // batch_size

        for batch_idx in range(num_batches_per_epoch):
            # Sample batch from replay buffer
            batch_data = self.replay_buffer.sample(batch_size)

            # Prepare batch tensors
            states = torch.stack([data[0] for data in batch_data])
            target_policies = torch.stack([data[1] for data in batch_data])
            target_values = torch.tensor([data[2] for data in batch_data], dtype=torch.float32)

            # Move to device
            states = states.to(self.device)
            target_policies = target_policies.to(self.device)
            target_values = target_values.to(self.device).unsqueeze(1)

            # Forward pass
            optimizer.zero_grad()
            policy_logits, pred_values = self.model(states)

            # Compute loss
            policy_loss, value_loss, total_loss_batch = self._compute_alphazero_loss(
                policy_logits, target_policies, pred_values, target_values, loss_fn
            )

            # Backward pass
            total_loss_batch.backward()
            optimizer.step()

            # Accumulate metrics
            total_loss += total_loss_batch.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1

        # Average metrics
        if num_batches > 0:
            avg_total_loss = total_loss / num_batches
            avg_policy_loss = total_policy_loss / num_batches
            avg_value_loss = total_value_loss / num_batches
        else:
            avg_total_loss = avg_policy_loss = avg_value_loss = 0.0

        return {
            'total_loss': avg_total_loss,
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss
        }

    def _compute_alphazero_loss(self, policy_logits: torch.Tensor, target_policies: torch.Tensor,
                               pred_values: torch.Tensor, target_values: torch.Tensor,
                               loss_fn: torch.nn.Module) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute AlphaZero loss: L(θ) = L_Policy + c₁·L_Value + c₂·L_Reg

        Args:
            policy_logits: Policy predictions
            target_policies: MCTS policy targets
            pred_values: Value predictions
            target_values: Game outcome targets
            loss_fn: Loss function module

        Returns:
            Tuple of (policy_loss, value_loss, total_loss)
        """
        # Policy loss (cross-entropy)
        log_probs = torch.log_softmax(policy_logits, dim=1)
        policy_loss = -(target_policies * log_probs).sum(dim=1).mean()

        # Value loss (MSE)
        value_loss = F.mse_loss(pred_values, target_values)

        # Total loss with configurable weights
        total_loss = (self.config.get('policy_weight', 1.0) * policy_loss +
                     self.config.get('value_weight', 1.0) * value_loss)

        return policy_loss, value_loss, total_loss

    def get_dataset(self) -> Dataset:
        """Get current dataset from replay buffer."""
        if len(self.replay_buffer) == 0:
            # Return empty dataset
            return AlphaZeroDataset([])

        # Convert replay buffer to dataset
        all_data = list(self.replay_buffer.buffer)
        return AlphaZeroDataset(all_data)

    def on_training_start(self):
        """Called at training start."""
        print("AlphaZero训练开始")
        print(f"MCTS模拟次数: {self.mcts_simulations}")
        print(f"重放缓冲区大小: {self.replay_buffer_size}")
        print(f"温度阈值: {self.temperature_threshold}")

    def on_epoch_start(self):
        """Called at epoch start."""
        # Collect new self-play data
        print(f"第 {self.current_epoch + 1} 轮: 收集自对弈数据...")
        new_data = self.collect_data(self.num_games)

        # Add to replay buffer
        self.replay_buffer.add_batch(new_data)
        print(f"重放缓冲区大小: {len(self.replay_buffer)}")

    def get_state_dict(self) -> Dict[str, Any]:
        """Get state for checkpointing."""
        state = super().get_state_dict()
        state.update({
            'replay_buffer_size': len(self.replay_buffer),
            'games_played': self.games_played,
            'positions_collected': self.positions_collected
        })
        return state

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Load state from checkpoint."""
        super().load_state_dict(state_dict)
        self.games_played = state_dict.get('games_played', 0)
        self.positions_collected = state_dict.get('positions_collected', 0)