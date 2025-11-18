"""
ONNX推理引擎

用于加载和运行ONNX格式的围棋模型。
"""

import numpy as np
from typing import Tuple

# 标准库
import os

# 第三方库
import onnxruntime as ort

# 本地模块
from ..game.engine import GoGame


class ONNXInference:
    """ONNX围棋AI推理引擎"""

    def __init__(self, model_path: str, board_size: int = 19):
        """
        初始化ONNX推理引擎

        Args:
            model_path: ONNX模型路径
            board_size: 棋盘大小
        """
        self.board_size = board_size
        self.model_path = model_path

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX model not found at {model_path}")

        # 加载ONNX模型
        print(f"Loading ONNX model from {model_path}...")
        self.session = ort.InferenceSession(model_path)

        # 获取输入输出名称
        self.input_name = self.session.get_inputs()[0].name
        self.policy_output_name = self.session.get_outputs()[0].name
        self.value_output_name = self.session.get_outputs()[1].name

        print(f"Model loaded successfully!")
        print(f"Input: {self.input_name}")
        print(f"Outputs: {self.policy_output_name}, {self.value_output_name}")

    def predict(self, board_state: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        预测落子策略和局面价值

        Args:
            board_state: 棋盘状态 (3, board_size, board_size)

        Returns:
            policy: 落子概率分布 (board_size * board_size,)
            value: 局面价值 [-1, 1]
        """
        # 确保输入形状正确
        if board_state.ndim == 3:
            board_state = np.expand_dims(board_state, 0)  # 添加batch维度

        # 转换为float32
        board_state = board_state.astype(np.float32)

        # 运行推理
        outputs = self.session.run(
            [self.policy_output_name, self.value_output_name],
            {self.input_name: board_state}
        )

        policy_logits = outputs[0][0]  # (board_size * board_size,)
        value = outputs[1][0][0]  # scalar

        # 将logits转换为概率
        policy = self.softmax(policy_logits)

        return policy, value

    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """Softmax函数"""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    def select_move(self, game: GoGame, temperature: float = 0.1) -> Tuple[int, int]:
        """
        选择落子位置

        Args:
            game: 围棋游戏实例
            temperature: 温度参数（越小越确定性，越大越随机）

        Returns:
            move: (row, col) 或 (-1, -1) 表示pass
        """
        # 获取棋盘状态
        board_state = game.get_board_state()

        # 预测
        policy, value = self.predict(board_state)

        # 获取合法落子
        valid_moves = game.get_valid_moves(game.current_player)

        # 屏蔽非法落子
        legal_mask = np.zeros(self.board_size * self.board_size, dtype=np.float32)
        for move in valid_moves:
            if move != (-1, -1):
                move_idx = move[0] * self.board_size + move[1]
                legal_mask[move_idx] = 1.0

        # 应用合法性屏蔽
        policy = policy * legal_mask
        policy_sum = policy.sum()

        if policy_sum > 0:
            policy = policy / policy_sum

            # 应用温度
            if temperature != 1.0:
                policy = np.power(policy, 1.0 / temperature)
                policy = policy / policy.sum()

            # 选择概率最高的落子（贪婪策略）
            if temperature < 0.01:
                move_idx = np.argmax(policy)
            else:
                # 按概率采样
                move_idx = np.random.choice(self.board_size * self.board_size, p=policy)

            move = (move_idx // self.board_size, move_idx % self.board_size)
        else:
            # 没有合法落子，pass
            move = (-1, -1)

        return move

    def get_move_probabilities(self, game: GoGame) -> np.ndarray:
        """
        获取所有位置的落子概率（用于可视化）

        Args:
            game: 围棋游戏实例

        Returns:
            probabilities: (board_size, board_size) 每个位置的概率
        """
        board_state = game.get_board_state()
        policy, _ = self.predict(board_state)

        # 获取合法落子
        valid_moves = game.get_valid_moves(game.current_player)

        # 屏蔽非法落子
        legal_mask = np.zeros(self.board_size * self.board_size, dtype=np.float32)
        for move in valid_moves:
            if move != (-1, -1):
                move_idx = move[0] * self.board_size + move[1]
                legal_mask[move_idx] = 1.0

        policy = policy * legal_mask
        policy_sum = policy.sum()
        if policy_sum > 0:
            policy = policy / policy_sum

        # 重塑为棋盘形状
        probabilities = policy.reshape(self.board_size, self.board_size)
        return probabilities


def test_onnx_inference(model_path: str):
    """
    测试ONNX模型

    Args:
        model_path: ONNX模型路径
    """
    print("Testing ONNX inference...")

    try:
        # 创建推理引擎
        inference = ONNXInference(model_path)

        # 创建围棋游戏
        game = GoGame()

        # 测试几步落子
        for i in range(5):
            print(f"\n--- Move {i+1} ---")
            print(f"Current player: {'Black' if game.current_player == 1 else 'White'}")

            # 选择落子
            move = inference.select_move(game, temperature=0.5)
            print(f"Selected move: {move}")

            # 执行落子
            if not game.make_move(move[0], move[1]):
                print("Invalid move!")
                break

            # 显示棋盘
            print("\nBoard:")
            symbols = {0: '.', 1: 'X', 2: 'O'}
            for row in range(game.board_size):
                print(' '.join(symbols[game.board[row, col]] for col in range(game.board_size)))

        print("\nONNX inference test completed!")
        return True

    except Exception as e:
        print(f"Error during ONNX inference test: {e}")
        return False


if __name__ == '__main__':
    # 测试模型
    test_onnx_inference('models/go_model.onnx')