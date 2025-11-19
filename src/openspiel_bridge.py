"""
OpenSpiel Bridge Module
连接 OpenSpiel C++ 引擎与 PyTorch 模型的桥接代码
优化版本：使用向量化状态编码 + 缓存机制
"""

import pyspiel
import numpy as np
import torch
from typing import Tuple, List, Dict
import re
from functools import lru_cache


class StateCache:
    """状态缓存类，避免重复的状态转换计算"""

    def __init__(self, max_size: int = 10000):
        self.cache: Dict[str, torch.Tensor] = {}
        self.max_size = max_size
        self.hits = 0
        self.misses = 0

    def get(self, state_key: str) -> torch.Tensor:
        """获取缓存的状态tensor"""
        if state_key in self.cache:
            self.hits += 1
            return self.cache[state_key].clone()  # 返回副本避免修改原缓存
        self.misses += 1
        return None

    def put(self, state_key: str, tensor: torch.Tensor):
        """缓存状态tensor"""
        if len(self.cache) >= self.max_size:
            # 删除最旧的缓存项（简单的LRU）
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        self.cache[state_key] = tensor.clone()

    def get_stats(self) -> Tuple[int, int]:
        """获取缓存统计信息"""
        return self.hits, self.misses

    def clear(self):
        """清空缓存"""
        self.cache.clear()
        self.hits = 0
        self.misses = 0


# 全局状态缓存实例
_state_cache = StateCache(max_size=10000)


def state_to_tensor_vectorized(state: pyspiel.State) -> torch.Tensor:
    """
    向量化状态转换：避免字符串解析，直接使用OpenSpiel原生接口

    优化策略：
    1. 使用状态哈希进行缓存
    2. 向量化操作替代逐个字符解析
    3. 预计算常用特征

    Args:
        state: OpenSpiel 游戏状态

    Returns:
        torch.Tensor: 形状为 (1, 3, 19, 19) 的 tensor
    """
    # 生成状态缓存键
    state_key = f"{state.history_str()}_{state.current_player()}"

    # 尝试从缓存获取
    cached_tensor = _state_cache.get(state_key)
    if cached_tensor is not None:
        return cached_tensor

    # 创建tensor
    tensor = np.zeros((3, 19, 19), dtype=np.float32)
    current_player = state.current_player()  # 0=黑, 1=白

    # 使用OpenSpiel的observation_tensor接口（如果可用）
    try:
        # 尝试获取观察张量（这比字符串解析快得多）
        obs_tensor = state.observation_tensor()
        if len(obs_tensor) >= 361:  # 19x19 = 361
            # 假设观察张量的前361个元素是棋盘状态
            board = np.array(obs_tensor[:361]).reshape(19, 19)

            # 向量化处理棋盘状态
            black_stones = (board == 1)  # 黑子位置
            white_stones = (board == 2)  # 白子位置

            if current_player == 0:  # 当前玩家是黑方
                tensor[0] = black_stones.astype(np.float32)  # 我方棋子
                tensor[1] = white_stones.astype(np.float32)  # 对方棋子
            else:  # 当前玩家是白方
                tensor[0] = white_stones.astype(np.float32)  # 我方棋子
                tensor[1] = black_stones.astype(np.float32)  # 对方棋子
        else:
            # fallback到字符串解析
            tensor = _fallback_string_parsing(state, tensor, current_player)
    except (AttributeError, ValueError, IndexError):
        # 如果observation_tensor不可用，使用优化的字符串解析
        tensor = _fallback_string_parsing(state, tensor, current_player)

    # 第3通道：当前玩家指示器
    tensor[2, :, :] = 1 if current_player == 0 else 0

    # 转换为torch tensor并缓存
    result_tensor = torch.from_numpy(tensor).unsqueeze(0)
    _state_cache.put(state_key, result_tensor)

    return result_tensor


def _fallback_string_parsing(state: pyspiel.State, tensor: np.ndarray, current_player: int) -> np.ndarray:
    """
    优化的字符串解析fallback方法

    Args:
        state: OpenSpiel 游戏状态
        tensor: 预分配的tensor数组
        current_player: 当前玩家

    Returns:
        np.ndarray: 填充后的tensor数组
    """
    board_str = state.to_string()

    # 优化：使用正则表达式提取棋盘行
    board_pattern = r'([.ox]{19,})'  # 匹配包含19个以上棋盘字符的行
    board_lines = re.findall(board_pattern, board_str)

    # 向量化解析棋盘
    for i, line in enumerate(board_lines[:19]):  # 最多19行
        line_chars = np.array(list(line[:19]))  # 转换为numpy数组进行向量化操作

        # 向量化查找棋子位置
        black_mask = (line_chars == 'x')
        white_mask = (line_chars == 'o')

        if current_player == 0:  # 当前玩家是黑方
            tensor[0, i, black_mask] = 1  # 我方棋子
            tensor[1, i, white_mask] = 1  # 对方棋子
        else:  # 当前玩家是白方
            tensor[0, i, white_mask] = 1  # 我方棋子
            tensor[1, i, black_mask] = 1  # 对方棋子

    return tensor


def state_to_tensor_via_string(state: pyspiel.State) -> torch.Tensor:
    """
    优化版状态转换函数：优先使用向量化方法，字符串解析作为fallback

    Args:
        state: OpenSpiel 游戏状态

    Returns:
        torch.Tensor: 形状为 (1, 3, 19, 19) 的 tensor
    """
    return state_to_tensor_vectorized(state)


def map_policy_to_openspiel(policy, state: pyspiel.State) -> Tuple[np.ndarray, float]:
    """
    优化版policy映射：支持362维模型输出，直接使用模型输出避免维度转换

    Args:
        policy: 模型输出的policy tensor或numpy array (362维或361维)
        state: OpenSpiel游戏状态

    Returns:
        Tuple[np.ndarray, float]: (映射后的policy分布, value)
    """
    # 处理不同类型的输入
    if hasattr(policy, 'cpu'):  # torch tensor
        policy_np = policy.squeeze().cpu().numpy()
    else:  # numpy array
        policy_np = np.array(policy).squeeze()

    # 获取合法动作
    legal_actions = state.legal_actions()

    # 支持两种输入维度：362维（模型已包含Pass）或361维（需要添加Pass）
    if policy_np.shape[-1] == 362:
        # 模型已输出362维，直接使用
        full_policy = policy_np.copy()
    elif policy_np.shape[-1] == 361:
        # 模型输出361维，需要添加Pass维度
        full_policy = np.zeros(362)
        full_policy[:361] = policy_np
        # 给Pass动作一个小的概率
        if 361 in legal_actions:
            full_policy[361] = 0.001
    else:
        raise ValueError(f"Unexpected policy dimension: {policy_np.shape[-1]}, expected 361 or 362")

    # 应用合法动作掩码
    legal_mask = np.zeros(362)
    for action in legal_actions:
        if 0 <= action <= 361:  # 确保动作在有效范围内
            legal_mask[action] = 1.0

    full_policy = full_policy * legal_mask

    # 重新归一化
    if full_policy.sum() > 0:
        full_policy = full_policy / full_policy.sum()
    else:
        # 如果没有合法动作（理论上不应该发生），均匀分布
        for action in legal_actions:
            if 0 <= action <= 361:
                full_policy[action] = 1.0 / len(legal_actions)

    return full_policy, 0.0  # value将在模型推理时获取


def openspiel_action_to_board_coords(action: int, board_size: int = 19) -> Tuple[int, int]:
    """
    将OpenSpiel动作转换为棋盘坐标

    Args:
        action: OpenSpiel动作ID (0-360为棋盘位置，361为Pass)
        board_size: 棋盘大小

    Returns:
        Tuple[int, int]: (row, col) 坐标，如果是Pass则返回(-1, -1)
    """
    if action == 361:  # Pass
        return -1, -1

    row = action // board_size
    col = action % board_size
    return row, col


def board_coords_to_openspiel_action(row: int, col: int, board_size: int = 19) -> int:
    """
    将棋盘坐标转换为OpenSpiel动作

    Args:
        row, col: 棋盘坐标
        board_size: 棋盘大小

    Returns:
        int: OpenSpiel动作ID (361表示Pass)
    """
    if row == -1 and col == -1:  # Pass
        return 361

    return row * board_size + col


def create_openspiel_go_game(board_size: int = 19, komi: float = 7.5) -> pyspiel.Game:
    """
    创建OpenSpiel围棋游戏

    Args:
        board_size: 棋盘大小
        komi: 贴目

    Returns:
        pyspiel.Game: OpenSpiel游戏对象
    """
    return pyspiel.load_game(f"go(board_size={board_size},komi={komi})")


class OpenSpielStateWrapper:
    """
    OpenSpiel状态包装器，提供与原GoEngine类似的接口
    """

    def __init__(self, state: pyspiel.State):
        self.state = state
        self.board_size = 19

    def get_board_tensor(self) -> torch.Tensor:
        """获取棋盘的tensor表示"""
        return state_to_tensor_via_string(self.state)

    def get_legal_moves(self) -> List[int]:
        """获取合法动作列表"""
        return self.state.legal_actions()

    def is_game_over(self) -> bool:
        """判断游戏是否结束"""
        return self.state.is_terminal()

    def make_move(self, action: int) -> 'OpenSpielStateWrapper':
        """执行动作，返回新的状态"""
        new_state = self.state.clone()
        new_state.apply_action(action)
        return OpenSpielStateWrapper(new_state)

    def get_current_player(self) -> int:
        """获取当前玩家 (0=黑, 1=白)"""
        return self.state.current_player()

    def get_score(self) -> Tuple[float, float]:
        """获取得分 (黑方得分, 白方得分)"""
        if self.state.is_terminal():
            returns = self.state.returns()
            return returns[0], returns[1]  # 黑方, 白方
        return 0.0, 0.0  # 游戏未结束

    def to_string(self) -> str:
        """获取状态的字符串表示"""
        return self.state.to_string()


def get_cache_stats() -> Tuple[int, int]:
    """获取状态缓存的统计信息"""
    return _state_cache.get_stats()


def clear_cache():
    """清空状态缓存"""
    _state_cache.clear()


