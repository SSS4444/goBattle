"""
MCTS Self-Play Module
使用OpenSpiel MCTS进行高质量自我对弈，生成训练数据
"""

import pyspiel
import numpy as np
import torch
import random
import os  # Added for path validation
from typing import List, Tuple, Dict, Any
from openspiel_bridge import (
    state_to_tensor_via_string,
    openspiel_action_to_board_coords,
    board_coords_to_openspiel_action,
    create_openspiel_go_game
)
from neural_evaluator import OpenSpielNeuralEvaluator, create_evaluator_from_model


class MCTSSelfPlay:
    """
    MCTS自我对弈类，生成高质量训练数据
    """

    def __init__(self,
                 model_path: str,
                 board_size: int = 19,
                 komi: float = 7.5,
                 mcts_simulations: int = 800,
                 exploration_fraction: float = 0.0,
                 dirichlet_alpha: float = 0.03,
                 uct_c: float = 1.5,
                 device: str = 'cpu'):
        """
        初始化MCTS自我对弈
        """
        self.board_size = board_size
        self.komi = komi
        self.mcts_simulations = mcts_simulations
        self.exploration_fraction = exploration_fraction
        self.dirichlet_alpha = dirichlet_alpha
        self.uct_c = uct_c
        self.random_seed = 42  # 固定种子确保可重现性

        # --- 修复 1: 严格检查 model_path 类型 ---
        if not isinstance(model_path, str):
            raise TypeError(f"Critical Error: model_path must be a string (file path), but got {type(model_path)}. "
                            f"Check your run_rl_training.py to ensure you are passing a path, not a dict.")

        if not os.path.exists(model_path) and device != 'cpu':
             # 仅在非初始随机模型情况下警告，如果你有特定的"random"关键词逻辑，请保留
             print(f"Warning: Model path {model_path} does not exist. Ensure this is intended (e.g. first generation).")

        # 创建OpenSpiel游戏
        self.game = create_openspiel_go_game(board_size, komi)

        # 加载神经网络评估器
        # 确保 neural_evaluator.py 中的 OpenSpielNeuralEvaluator 继承自 pyspiel.Evaluator
        self.evaluator = create_evaluator_from_model(model_path, device)

        # --- 修复 2: 修正 MCTSBot 初始化 ---
        # OpenSpiel 的 C++ 绑定对参数类型非常敏感。
        # 1. 使用位置参数而不是关键字参数 (kwargs) 以避免绑定解析错误。
        # 2. 显式转换 float/int 类型。
        # 3. 移除 child_selection_policy，使用 C++ 默认值 (UCT) 以避免 Enum 类型不匹配。

        print(f"Initializing MCTSBot with: uct_c={uct_c}, sims={mcts_simulations}")

        try:
            self.mcts_bot = pyspiel.MCTSBot(
                self.game,                     # game
                self.evaluator,                # evaluator
                float(uct_c),                  # uct_c (explicit float)
                int(mcts_simulations),         # max_simulations (explicit int)
                1024,                          # max_memory_mb
                False,                         # solve
                int(self.random_seed),         # seed
                False                          # verbose
                # child_selection_policy removed to use default
            )
        except TypeError as e:
            print("❌ MCTSBot initialization failed. Please check neural_evaluator.py:")
            print("1. Ensure 'OpenSpielNeuralEvaluator' class inherits from 'pyspiel.Evaluator'")
            print("2. Ensure '__init__' calls 'pyspiel.Evaluator.__init__(self)'")
            raise e

    def play_game(self, temperature_schedule: Dict[int, float] = None) -> List[Tuple[torch.Tensor, np.ndarray, float]]:
        """
        进行一局自我对弈
        """
        if temperature_schedule is None:
            temperature_schedule = {0: 1.0, 10: 0.5, 20: 0.1}  # 默认温度调度

        state = self.game.new_initial_state()
        game_data = []
        move_count = 0

        while not state.is_terminal():
            # 获取当前温度
            temperature = self._get_temperature(move_count, temperature_schedule)

            # MCTS搜索
            # 注意: 确保 evaluator 的 evaluate 方法返回正确的 (value, policy) 形状
            mcts_root = self.mcts_bot.mcts_search(state)

            # 获取MCTS策略（361维，传递move_count用于Dirichlet噪声）
            mcts_policy = self._extract_mcts_policy(mcts_root, state, temperature, move_count)

            # 转换状态为tensor
            state_tensor = state_to_tensor_via_string(state)

            # 存储训练数据
            game_data.append((state_tensor, mcts_policy, 0.0))  # value稍后填充

            # 根据策略选择动作（只考虑棋盘位置，排除Pass）
            # OpenSpiel Go 中，Pass = board_size * board_size (即 361)
            legal_actions = [a for a in state.legal_actions() if 0 <= a <= 360]

            if len(legal_actions) == 0:
                # 只有 Pass 合法 (action 361)
                if 361 in state.legal_actions():
                    action = 361
                else:
                    # 理论上不应发生，除非游戏结束逻辑有误
                    break
            else:
                # 从合法动作中采样
                legal_policy = np.array([mcts_policy[action] for action in legal_actions])

                # 防御性编程：防止全0概率
                if legal_policy.sum() <= 1e-8:
                    legal_policy = np.ones_like(legal_policy) / len(legal_policy)
                else:
                    legal_policy = legal_policy / legal_policy.sum()

                action_idx = np.random.choice(len(legal_actions), p=legal_policy)
                action = legal_actions[action_idx]

            # 执行动作
            state.apply_action(action)
            move_count += 1

        # 游戏结束，填充价值
        game_result = self._get_game_result(state)

        final_game_data = []
        for i in range(len(game_data)):
            # OpenSpiel Go: Black=0, White=1.
            # Returns: [black_return, white_return] usually.
            # For Go, usually +1 for win, -1 for loss.

            # current_player returns the player who is ABOUT TO move at this state
            # But for training data (s, pi, v), 'v' is usually the value for the player whose turn it is at state 's'.

            # 简单处理：如果是轮到黑棋走(i%2==0)，价值就是game_result。
            # 如果是轮到白棋走(i%2==1)，价值就是 -game_result。
            player_value = game_result if i % 2 == 0 else -game_result
            state_tensor, mcts_policy, _ = game_data[i]
            final_game_data.append((state_tensor, mcts_policy, player_value))

        return final_game_data

    def _get_temperature(self, move_count: int, temperature_schedule: Dict[int, float]) -> float:
        """根据调度获取当前温度"""
        sorted_moves = sorted(temperature_schedule.keys())
        for i, move in enumerate(sorted_moves):
            if move_count < move:
                if i == 0:
                    return temperature_schedule[move]
                else:
                    prev_move = sorted_moves[i-1]
                    return temperature_schedule[prev_move]
        return temperature_schedule[sorted_moves[-1]]

    def _extract_mcts_policy(self, mcts_root: pyspiel.SearchNode,
                           state: pyspiel.State,
                           temperature: float,
                           move_count: int = 0) -> np.ndarray:
        """
        从MCTS搜索树中提取策略
        """
        action_counts = np.zeros(361)

        # 遍历子节点
        for action, child in mcts_root.children.items():
            if 0 <= action <= 360:  # 排除Pass动作
                action_counts[action] = child.explore_count

        # 确保至少有一个动作被访问过
        if action_counts.sum() == 0:
            legal_actions = [a for a in state.legal_actions() if 0 <= a <= 360]
            for action in legal_actions:
                action_counts[action] = 1.0

        # 添加Dirichlet噪声（前25%的游戏步数）
        exploration_threshold = 30 # Go一般前30手加噪声即可，或按总步数比例

        if move_count < exploration_threshold and self.exploration_fraction > 0:
            legal_actions = [a for a in state.legal_actions() if 0 <= a <= 360]
            if len(legal_actions) > 0:
                noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_actions))

                current_sum = action_counts.sum()
                # 重新分配概率质量
                # 注意：这里逻辑稍作修正，直接对概率加噪声更标准，但对counts加也可以
                for i, action in enumerate(legal_actions):
                    # 将原本的 count 转换为概率
                    p_orig = action_counts[action] / current_sum
                    p_noise = noise[i]
                    # 混合
                    p_new = (1 - 0.25) * p_orig + 0.25 * p_noise
                    # 还原回 counts (为了后面应用 temperature)
                    action_counts[action] = p_new * current_sum

        # 应用温度
        if temperature == 0: # Argmax
            best_action = np.argmax(action_counts)
            policy = np.zeros(361)
            policy[best_action] = 1.0
        else:
            # 加上 1e-8 防止除零或 log(0)
            if temperature != 1.0:
                action_counts = action_counts ** (1.0 / temperature)

            policy = action_counts / (action_counts.sum() + 1e-8)

        # 最终掩码处理
        legal_actions = [a for a in state.legal_actions() if 0 <= a <= 360]
        legal_mask = np.zeros(361)
        for action in legal_actions:
            legal_mask[action] = 1.0

        policy = policy * legal_mask
        p_sum = policy.sum()

        if p_sum > 0:
            policy = policy / p_sum
        else:
            # 均匀分布兜底
            if len(legal_actions) > 0:
                for action in legal_actions:
                    policy[action] = 1.0 / len(legal_actions)

        return policy

    def _get_game_result(self, terminal_state: pyspiel.State) -> float:
        """
        获取游戏结果
        """
        returns = terminal_state.returns()
        # 假设 OpenSpiel 返回 [black_score, white_score]
        # 或是 [win/loss, loss/win]
        return returns[0]


class MCTSDataGenerator:
    """
    MCTS数据生成器，批量生成自我对弈数据
    """

    def __init__(self, model_path: str, config: Dict[str, Any]):
        """
        初始化数据生成器
        """
        self.config = config

        # 在这里也做一次检查，确保传入 MCTSSelfPlay 的 model_path 是正确的
        if not isinstance(model_path, str):
             raise ValueError(f"MCTSDataGenerator received invalid model_path: {type(model_path)}. Expected str.")

        self.self_play = MCTSSelfPlay(
            model_path=model_path,
            board_size=config.get('board_size', 19),
            komi=config.get('komi', 7.5),
            mcts_simulations=config.get('mcts_simulations', 800),
            exploration_fraction=config.get('exploration_fraction', 0.25), # 修正默认值为 0.25
            dirichlet_alpha=config.get('dirichlet_alpha', 0.03),
            uct_c=config.get('uct_c', 1.5),
            device=config.get('device', 'cpu')
        )

    def generate_batch(self, num_games: int) -> Tuple[List[torch.Tensor], List[np.ndarray], List[float]]:
        """
        批量生成训练数据
        """
        all_states = []
        all_policies = []
        all_values = []

        for game_idx in range(num_games):
            # 简单的进度指示
            if game_idx % 1 == 0:
                print(f"  Generating game {game_idx + 1}/{num_games}", end='\r')

            game_data = self.self_play.play_game()

            for state_tensor, mcts_policy, game_value in game_data:
                all_states.append(state_tensor)
                all_policies.append(mcts_policy)
                all_values.append(game_value)

        print("") # Newline after loop
        return all_states, all_policies, all_values

    def save_training_data(self, states: List[torch.Tensor],
                          policies: List[np.ndarray],
                          values: List[float],
                          output_path: str):
        """
        保存训练数据
        """
        # 转换为numpy数组
        # 注意：states 是 list of tensors，先 stack 再转 cpu numpy
        states_np = torch.stack(states).cpu().numpy()
        policies_np = np.array(policies, dtype=np.float32)
        values_np = np.array(values, dtype=np.float32)

        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 保存为npz文件
        np.savez_compressed(
            output_path,
            states=states_np,
            policies=policies_np,
            values=values_np
        )
        print(f"✅ Saved {len(states)} training examples to {output_path}")


