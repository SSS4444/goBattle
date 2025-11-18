"""
自我对弈生成器

使用模型进行自我对弈来生成训练数据。
"""

from typing import Dict
import numpy as np
import torch
from typing import List, Tuple
import random

# 本地模块
from ..game.engine import GoGame
from ..model.network import GoModel
from ..utils.device import DeviceManager


class SelfPlayGenerator:
    """自我对弈数据生成器"""

    def __init__(self, model: GoModel, board_size: int = 19, temperature: float = 1.0):
        """
        初始化自我对弈生成器

        Args:
            model: 围棋模型
            board_size: 棋盘大小
            temperature: 默认温度参数
        """
        self.model = model
        self.board_size = board_size
        self.temperature = temperature

        # 使用模型当前的设备，确保一致性
        model_device = next(model.parameters()).device
        self.device_manager = DeviceManager(use_gpu=(model_device.type == 'cuda'))
        self.device = self.device_manager.device

    def generate_game(self, temperature: float = 1.0, max_moves: int = 200) -> Tuple[List, List, float]:
        """
        生成一局自我对弈数据

        Args:
            temperature: 温度参数（控制探索程度）
            max_moves: 最大手数

        Returns:
            states: 棋盘状态列表
            policies: 策略标签列表
            result: 游戏结果 (1.0表示黑胜，-1.0表示白胜)
        """
        self.model.eval()
        game = GoGame(self.board_size)

        states = []
        policies = []

        for move_count in range(max_moves):
            if game.is_game_over():
                break

            # 获取当前状态
            state = game.get_board_state()
            states.append(state)

            # 使用模型预测
            policy = self.get_model_policy(game, temperature)
            policies.append(policy)

            # 采样一个落子
            move = self.sample_move(policy)

            # 落子
            if not game.make_move(move[0], move[1]):
                break

        # 计算最终得分
        black_score, white_score = game.simple_score()
        result = 1.0 if black_score > white_score else -1.0

        return states, policies, result

    def get_model_policy(self, game: GoGame, temperature: float) -> np.ndarray:
        """
        获取模型预测的策略

        Args:
            game: 围棋游戏实例
            temperature: 温度参数

        Returns:
            policy: 落子概率分布
        """
        # 获取当前状态
        state = game.get_board_state()

        # 使用模型预测
        with torch.no_grad():
            state_tensor = self.device_manager.move_to_device(torch.FloatTensor(state).unsqueeze(0))[0]
            policy_logits, _ = self.model(state_tensor)
            policy_probs = torch.softmax(policy_logits / temperature, dim=1).cpu().numpy()[0]

        # 屏蔽非法落子
        valid_moves = game.get_valid_moves(game.current_player)
        legal_mask = np.zeros(self.board_size * self.board_size, dtype=np.float32)
        for move in valid_moves:
            if move != (-1, -1):
                move_idx = move[0] * self.board_size + move[1]
                legal_mask[move_idx] = 1.0

        policy_probs = policy_probs * legal_mask
        policy_sum = policy_probs.sum()

        if policy_sum > 0:
            policy_probs = policy_probs / policy_sum
        else:
            # 如果所有位置都不合法，均匀分布
            policy_probs = legal_mask
            if policy_probs.sum() > 0:
                policy_probs = policy_probs / policy_probs.sum()

        return policy_probs

    def sample_move(self, policy: np.ndarray) -> Tuple[int, int]:
        """
        根据策略采样一个落子

        Args:
            policy: 落子概率分布

        Returns:
            move: (row, col) 或 (-1, -1) 表示pass
        """
        # 检查是否有合法落子
        if policy.sum() == 0:
            return (-1, -1)  # pass

        # 采样一个落子
        move_idx = np.random.choice(self.board_size * self.board_size, p=policy)
        move = (move_idx // self.board_size, move_idx % self.board_size)
        return move

    def generate_data(self, num_games: int = 100, temperature: float = 1.0,
                     progress_callback=None) -> Tuple[List, List, List]:
        """
        生成自我对弈数据

        Args:
            num_games: 对弈局数
            temperature: 温度参数
            progress_callback: 进度回调函数

        Returns:
            states: 所有棋盘状态
            policies: 所有策略标签
            values: 所有价值标签
        """
        all_states = []
        all_policies = []
        all_values = []

        for game_idx in range(num_games):
            # 生成一局游戏
            states, policies, result = self.generate_game(temperature)

            # 为每个状态生成价值标签（交替符号）
            for i, (state, policy) in enumerate(zip(states, policies)):
                value = result if (i % 2 == 0) else -result

                all_states.append(state)
                all_policies.append(policy)
                all_values.append(value)

            # 进度回调
            if progress_callback:
                progress_callback(game_idx + 1, num_games)

            # 定期打印进度
            elif (game_idx + 1) % 10 == 0:
                print(f"Self-play: {game_idx + 1}/{num_games} games completed")

        return all_states, all_policies, all_values

    def evaluate_against_random(self, num_games: int = 20) -> Dict[str, int]:
        """
        评估模型对抗随机策略的性能

        Args:
            num_games: 对弈局数

        Returns:
            results: 对战结果统计
        """
        wins = 0
        losses = 0
        draws = 0

        for game_idx in range(num_games):
            game = GoGame(self.board_size)
            is_model_first = game_idx % 2 == 0  # 交替先后手

            max_moves = 200
            for move_count in range(max_moves):
                if game.is_game_over():
                    break

                if game.current_player == (1 if is_model_first else 2):
                    # 模型回合
                    policy = self.get_model_policy(game, temperature=0.1)  # 低温度，更确定
                    move = self.sample_move(policy)
                else:
                    # 随机策略回合
                    valid_moves = game.get_valid_moves(game.current_player)
                    move = random.choice(valid_moves)

                if not game.make_move(move[0], move[1]):
                    break

            # 计算结果
            black_score, white_score = game.simple_score()
            if is_model_first:  # 模型执黑
                if black_score > white_score:
                    wins += 1
                elif black_score < white_score:
                    losses += 1
                else:
                    draws += 1
            else:  # 模型执白
                if white_score > black_score:
                    wins += 1
                elif white_score < black_score:
                    losses += 1
                else:
                    draws += 1

        results = {
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'win_rate': wins / num_games
        }

        print(f"Evaluation vs Random: {wins}W {losses}L {draws}D (Win rate: {results['win_rate']:.2%})")
        return results