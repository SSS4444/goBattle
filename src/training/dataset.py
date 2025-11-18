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


class StreamingDataGenerator:
    """流式数据生成器，用于大数据集生成时节省内存"""

    def __init__(self, board_size: int = 19, chunk_size: int = 1000):
        """
        初始化流式数据生成器

        Args:
            board_size: 棋盘大小
            chunk_size: 每个批次生成的游戏数量
        """
        self.board_size = board_size
        self.chunk_size = chunk_size
        self.total_generated = 0

    def generate_chunk(self, num_games: int) -> Tuple[List, List, List]:
        """
        生成一个数据块

        Args:
            num_games: 本次生成的游戏数量

        Returns:
            states, policies, values: 生成的数据块
        """
        states, policies, values = generate_random_game_data(
            num_games, self.board_size
        )
        self.total_generated += num_games
        return states, policies, values

    def save_chunk_to_file(self, states: List, policies: List, values: List,
                          chunk_dir: str, chunk_idx: int):
        """
        保存数据块到文件

        Args:
            states, policies, values: 数据块
            chunk_dir: 保存目录
            chunk_idx: 块索引
        """
        import os
        import numpy as np

        os.makedirs(chunk_dir, exist_ok=True)

        # 保存为numpy格式
        states_file = os.path.join(chunk_dir, f'states_{chunk_idx:04d}.npy')
        policies_file = os.path.join(chunk_dir, f'policies_{chunk_idx:04d}.npy')
        values_file = os.path.join(chunk_dir, f'values_{chunk_idx:04d}.npy')

        np.save(states_file, np.array(states))
        np.save(policies_file, np.array(policies))
        np.save(values_file, np.array(values))

        print(f"Saved chunk {chunk_idx} ({len(states)} samples) to {chunk_dir}")

    def load_chunk_from_file(self, chunk_dir: str, chunk_idx: int) -> Tuple[List, List, List]:
        """
        从文件加载数据块

        Args:
            chunk_dir: 数据目录
            chunk_idx: 块索引

        Returns:
            states, policies, values: 加载的数据块
        """
        import os
        import numpy as np

        states_file = os.path.join(chunk_dir, f'states_{chunk_idx:04d}.npy')
        policies_file = os.path.join(chunk_dir, f'policies_{chunk_idx:04d}.npy')
        values_file = os.path.join(chunk_dir, f'values_{chunk_idx:04d}.npy')

        states = np.load(states_file).tolist()
        policies = np.load(policies_file).tolist()
        values = np.load(values_file).tolist()

        return states, policies, values

    def generate_large_dataset(self, total_games: int, save_dir: str,
                              progress_callback: callable = None) -> int:
        """
        生成大型数据集并分块保存

        Args:
            total_games: 总游戏数量
            save_dir: 保存目录
            progress_callback: 进度回调函数

        Returns:
            int: 生成的块数量
        """
        chunks_generated = 0
        games_generated = 0

        while games_generated < total_games:
            # 确定本批次的游戏数量
            chunk_games = min(self.chunk_size, total_games - games_generated)

            # 生成数据块
            states, policies, values = self.generate_chunk(chunk_games)
            self.save_chunk_to_file(states, policies, values, save_dir, chunks_generated)

            chunks_generated += 1
            games_generated += chunk_games

            # 进度回调
            if progress_callback:
                progress_callback(games_generated, total_games)

        return chunks_generated


class ChunkedDataset(Dataset):
    """分块数据集，支持从磁盘加载大数据集"""

    def __init__(self, data_dir: str, cache_size: int = 2):
        """
        初始化分块数据集

        Args:
            data_dir: 数据块目录
            cache_size: 内存中缓存的数据块数量
        """
        import os
        import numpy as np

        self.data_dir = data_dir
        self.cache_size = cache_size

        # 扫描数据块
        self.chunk_files = []
        for file in os.listdir(data_dir):
            if file.startswith('states_') and file.endswith('.npy'):
                chunk_idx = int(file.split('_')[1].split('.')[0])
                self.chunk_files.append(chunk_idx)

        self.chunk_files.sort()
        print(f"找到 {len(self.chunk_files)} 个数据块")

        # 加载第一个块以获取样本总数
        if self.chunk_files:
            first_chunk = self._load_chunk(0)
            self.samples_per_chunk = len(first_chunk[0])
            self.total_samples = self.samples_per_chunk * len(self.chunk_files)
        else:
            raise ValueError(f"在 {data_dir} 中未找到数据块")

        # 数据缓存
        self.chunk_cache = {}

    def _load_chunk(self, chunk_idx: int) -> Tuple[List, List, List]:
        """加载指定索引的数据块"""
        if chunk_idx in self.chunk_cache:
            return self.chunk_cache[chunk_idx]

        # 加载新块
        states = np.load(os.path.join(self.data_dir, f'states_{chunk_idx:04d}.npy'))
        policies = np.load(os.path.join(self.data_dir, f'policies_{chunk_idx:04d}.npy'))
        values = np.load(os.path.join(self.data_dir, f'values_{chunk_idx:04d}.npy'))

        chunk_data = (states.tolist(), policies.tolist(), values.tolist())

        # 缓存管理
        if len(self.chunk_cache) >= self.cache_size:
            # 移除最旧的块（简单LRU）
            oldest_key = next(iter(self.chunk_cache))
            del self.chunk_cache[oldest_key]

        self.chunk_cache[chunk_idx] = chunk_data
        return chunk_data

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        chunk_idx = idx // self.samples_per_chunk
        sample_idx = idx % self.samples_per_chunk

        states, policies, values = self._load_chunk(chunk_idx)

        state = torch.FloatTensor(states[sample_idx])
        policy = torch.FloatTensor(policies[sample_idx])
        value = torch.FloatTensor([values[sample_idx]])

        return state, policy, value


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