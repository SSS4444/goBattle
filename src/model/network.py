"""
围棋神经网络模型（基于PyTorch）

采用类似AlphaGo Zero的架构：卷积神经网络 + 残差块
输入: (batch, 3, 19, 19) - 棋盘状态
输出:
  - policy: (batch, 361) - 落子概率（19x19个位置）
  - value: (batch, 1) - 局面评估值 [-1, 1]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, channels: int):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class GoModel(nn.Module):
    """围棋神经网络模型"""

    def __init__(self, board_size: int = 19, num_channels: int = 128, num_residual_blocks: int = 10):
        super(GoModel, self).__init__()
        self.board_size = board_size
        self.num_channels = num_channels

        # 初始卷积层
        self.conv_input = nn.Conv2d(3, num_channels, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(num_channels)

        # 残差块
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_residual_blocks)
        ])

        # 策略头 (Policy Head)
        self.policy_conv = nn.Conv2d(num_channels, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_size * board_size, board_size * board_size)

        # 价值头 (Value Head)
        self.value_conv = nn.Conv2d(num_channels, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_size * board_size, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x):
        """
        前向传播
        Args:
            x: (batch, 3, board_size, board_size) - 棋盘状态
        Returns:
            policy: (batch, board_size * board_size) - 落子概率logits
            value: (batch, 1) - 局面评估值
        """
        # 初始卷积
        out = F.relu(self.bn_input(self.conv_input(x)))

        # 残差块
        for block in self.residual_blocks:
            out = block(out)

        # 策略头
        policy = F.relu(self.policy_bn(self.policy_conv(out)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_fc(policy)  # 输出logits，不使用softmax

        # 价值头
        value = F.relu(self.value_bn(self.value_conv(out)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value

    def predict(self, board_state):
        """
        预测单个棋盘状态
        Args:
            board_state: (3, board_size, board_size) - 棋盘状态
        Returns:
            policy: (board_size * board_size,) - 落子概率
            value: float - 局面评估值
        """
        self.eval()
        with torch.no_grad():
            if isinstance(board_state, np.ndarray):
                board_state = torch.FloatTensor(board_state)

            board_state = board_state.unsqueeze(0)  # 添加batch维度
            policy_logits, value = self.forward(board_state)

            policy = F.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()
            value = value.item()

        return policy, value