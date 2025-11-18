"""
围棋训练数据集模块

包含数据集类和数据生成功能。
"""

import numpy as np
import torch
from torch.utils.data import Dataset
import random
from typing import List, Tuple

# 本地模块
from ..game.engine import GoGame


class GoDataset(Dataset):
    """围棋训练数据集"""

    def __init__(self, states: List[np.ndarray], policies: List[np.ndarray], values: List[float]):
        """
        初始化数据集

        Args:
            states: 棋盘状态列表
            policies: 策略标签列表
            values: 价值标签列表
        """
        self.states = states
        self.policies = policies
        self.values = values

        # 数据验证
        assert len(states) == len(policies) == len(values), "Data length mismatch"

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        state = torch.FloatTensor(self.states[idx])
        policy = torch.FloatTensor(self.policies[idx])
        value = torch.FloatTensor([self.values[idx]])
        return state, policy, value


def generate_random_game_data(num_games: int = 100, board_size: int = 19) -> Tuple[List, List, List]:
    """
    生成随机对弈数据（用于初始训练）

    Args:
        num_games: 生成游戏数量
        board_size: 棋盘大小

    Returns:
        states: 棋盘状态列表
        policies: 策略标签列表
        values: 价值标签列表
    """
    states = []
    policies = []
    values = []

    for game_idx in range(num_games):
        game = GoGame(board_size)
        game_states = []
        game_moves = []

        # 进行一局随机对弈
        max_moves = 200
        for move_count in range(max_moves):
            if game.is_game_over():
                break

            # 获取合法落子
            valid_moves = game.get_valid_moves(game.current_player)
            if not valid_moves:
                break

            # 随机选择一个落子
            move = random.choice(valid_moves)

            # 记录状态和落子
            state = game.get_board_state()
            game_states.append(state)
            game_moves.append(move)

            # 落子
            game.make_move(move[0], move[1])

        # 计算最终得分
        black_score, white_score = game.simple_score()
        game_result = 1.0 if black_score > white_score else -1.0

        # 为每个状态生成训练数据
        for i, (state, move) in enumerate(zip(game_states, game_moves)):
            # 策略标签：选择的落子为1，其他为0
            policy = np.zeros(board_size * board_size, dtype=np.float32)
            if move != (-1, -1):  # 不是pass
                move_idx = move[0] * board_size + move[1]
                policy[move_idx] = 1.0

            # 价值标签：交替符号（黑方为正，白方为负）
            value = game_result if (i % 2 == 0) else -game_result

            states.append(state)
            policies.append(policy)
            values.append(value)

        if (game_idx + 1) % 10 == 0:
            print(f"Generated {game_idx + 1}/{num_games} games")

    return states, policies, values


def split_dataset(states: List, policies: List, values: List,train_ratio: float = 0.8) -> Tuple[GoDataset, GoDataset]:
    """
    分割数据集为训练集和验证集

    Args:
        states: 棋盘状态列表
        policies: 策略标签列表
        values: 价值标签列表
        train_ratio: 训练集比例

    Returns:
        train_dataset: 训练数据集
        val_dataset: 验证数据集
    """
    total_samples = len(states)
    train_size = int(total_samples * train_ratio)

    # 随机打乱数据
    indices = list(range(total_samples))
    random.shuffle(indices)

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_states = [states[i] for i in train_indices]
    train_policies = [policies[i] for i in train_indices]
    train_values = [values[i] for i in train_indices]

    val_states = [states[i] for i in val_indices]
    val_policies = [policies[i] for i in val_indices]
    val_values = [values[i] for i in val_indices]

    train_dataset = GoDataset(train_states, train_policies, train_values)
    val_dataset = GoDataset(val_states, val_policies, val_values)

    return train_dataset, val_dataset