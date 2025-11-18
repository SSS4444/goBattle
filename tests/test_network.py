"""
神经网络模型测试
"""

import unittest
import torch
import numpy as np

# 本地模块
from src.model.network import GoModel
from src.model.utils import create_model


class TestGoModel(unittest.TestCase):
    """围棋神经网络模型测试类"""

    def setUp(self):
        """测试前准备"""
        self.board_size = 9  # 使用小棋盘加快测试
        self.model = create_model(self.board_size, num_channels=8, num_residual_blocks=2)

    def test_model_creation(self):
        """测试模型创建"""
        self.assertIsInstance(self.model, GoModel)
        self.assertEqual(self.model.board_size, self.board_size)
        self.assertEqual(self.model.num_channels, 8)

    def test_model_forward(self):
        """测试前向传播"""
        # 创建随机输入
        batch_size = 4
        input_tensor = torch.randn(batch_size, 3, self.board_size, self.board_size)

        # 前向传播
        policy_logits, value = self.model(input_tensor)

        # 检查输出形状
        expected_policy_shape = (batch_size, self.board_size * self.board_size)
        expected_value_shape = (batch_size, 1)

        self.assertEqual(policy_logits.shape, expected_policy_shape)
        self.assertEqual(value.shape, expected_value_shape)

    def test_model_predict(self):
        """测试预测"""
        # 创建随机输入
        board_state = np.random.randn(3, self.board_size, self.board_size).astype(np.float32)

        # 预测
        policy, value = self.model.predict(board_state)

        # 检查输出
        self.assertEqual(policy.shape, (self.board_size * self.board_size,))
        self.assertIsInstance(value, float)

        # 检查策略概率和为1
        self.assertAlmostEqual(policy.sum(), 1.0, places=5)

    def test_value_range(self):
        """测试价值输出范围"""
        # 创建随机输入
        board_state = np.random.randn(3, self.board_size, self.board_size).astype(np.float32)

        # 预测
        _, value = self.model.predict(board_state)

        # 价值应该在[-1, 1]范围内
        self.assertGreaterEqual(value, -1.0)
        self.assertLessEqual(value, 1.0)

    def test_different_board_sizes(self):
        """测试不同棋盘大小"""
        for board_size in [9, 13, 19]:
            model = create_model(board_size)
            input_tensor = torch.randn(1, 3, board_size, board_size)
            policy_logits, value = model(input_tensor)

            expected_policy_size = board_size * board_size
            self.assertEqual(policy_logits.shape[1], expected_policy_size)


if __name__ == '__main__':
    unittest.main()