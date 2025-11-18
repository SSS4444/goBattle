"""
围棋游戏引擎测试
"""

import unittest
import numpy as np

# 本地模块
from src.game.engine import GoGame


class TestGoGame(unittest.TestCase):
    """围棋游戏引擎测试类"""

    def setUp(self):
        """测试前准备"""
        self.game = GoGame(board_size=9)  # 使用9x9棋盘加快测试

    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(self.game.board_size, 9)
        self.assertEqual(self.game.current_player, 1)  # 黑方先行
        self.assertEqual(len(self.game.history), 0)
        self.assertEqual(self.game.pass_count, 0)
        # Tromp-Taylor规则使用Zobrist哈希
        self.assertTrue(self.game.use_zobrist)
        self.assertTrue(isinstance(self.game.zobrist_hash, (int, np.uint64)))  # 可能是uint64

    def test_reset(self):
        """测试重置"""
        # 进行一些操作
        self.game.make_move(0, 0)
        self.game.make_move(1, 1)

        # 重置
        self.game.reset()

        # 检查重置后的状态
        self.assertEqual(self.game.current_player, 1)
        self.assertEqual(len(self.game.history), 0)
        self.assertEqual(self.game.pass_count, 0)
        self.assertTrue(np.all(self.game.board == 0))
        # Zobrist哈希应该重置
        if self.game.use_zobrist:
            self.assertTrue(isinstance(self.game.zobrist_hash, (int, np.uint64)))
            self.assertEqual(len(self.game.hash_history), 1)  # 初始状态

    def test_valid_move(self):
        """测试合法落子检查"""
        # 空位置应该合法
        self.assertTrue(self.game.is_valid_move(0, 0, 1))

        # 落子后应该不再合法
        self.game.make_move(0, 0)
        self.assertFalse(self.game.is_valid_move(0, 0, 2))

        # 超出边界的位置不合法
        self.assertFalse(self.game.is_valid_move(-1, 0, 1))
        self.assertFalse(self.game.is_valid_move(9, 0, 1))
        self.assertFalse(self.game.is_valid_move(0, -1, 1))
        self.assertFalse(self.game.is_valid_move(0, 9, 1))

    def test_make_move(self):
        """测试落子"""
        # 正常落子
        self.assertTrue(self.game.make_move(0, 0))
        self.assertEqual(self.game.board[0, 0], 1)  # 黑子
        self.assertEqual(self.game.current_player, 2)  # 切换到白方

        # 尝试在已有棋子的位置落子
        self.assertFalse(self.game.make_move(0, 0))

    def test_pass(self):
        """测试虚手"""
        initial_player = self.game.current_player
        initial_pass_count = self.game.pass_count

        # 虚手
        self.assertTrue(self.game.make_move(-1, -1))
        self.assertEqual(self.game.pass_count, initial_pass_count + 1)
        self.assertEqual(self.game.current_player, 3 - initial_player)

    def test_game_over(self):
        """测试游戏结束判断"""
        self.assertFalse(self.game.is_game_over())

        # 双方连续虚手
        self.game.make_move(-1, -1)
        self.game.make_move(-1, -1)

        self.assertTrue(self.game.is_game_over())

    def test_get_board_state(self):
        """测试获取棋盘状态"""
        state = self.game.get_board_state()
        self.assertEqual(state.shape, (3, 9, 9))

        # 初始状态：黑方为当前玩家，棋盘为空
        self.assertEqual(self.game.current_player, 1)  # 黑方
        state = self.game.get_board_state()
        # 通道2应该全为1
        self.assertTrue(np.all(state[2] == 1.0))
        # 初始棋盘为空，通道0和通道1应该全为0
        self.assertTrue(np.all(state[0] == 0.0))
        self.assertTrue(np.all(state[1] == 0.0))

        # 黑方落子后，当前玩家变为白方
        self.game.make_move(0, 0)  # 黑子
        self.assertEqual(self.game.current_player, 2)  # 白方
        state = self.game.get_board_state()
        # 棋盘上有黑子，但现在当前玩家是白方
        # 所以黑子应该在通道1（对手棋子）
        self.assertEqual(state[1, 0, 0], 1.0)  # 黑子在通道1
        # 通道0应该全为0（当前玩家白方还没有落子）
        self.assertEqual(state[0, 0, 0], 0.0)  # 通道0无白子
        # 验证棋盘状态
        self.assertEqual(self.game.board[0, 0], 1)  # 棋盘(0,0)位置是黑子

    def test_copy(self):
        """测试复制游戏状态"""
        # 进行一些操作
        self.game.make_move(0, 0)
        self.game.make_move(1, 1)

        # 复制
        copied_game = self.game.copy()

        # 检查复制是否正确
        self.assertTrue(np.array_equal(self.game.board, copied_game.board))
        self.assertEqual(self.game.current_player, copied_game.current_player)
        self.assertEqual(len(self.game.history), len(copied_game.history))

        # 检查Zobrist哈希是否正确复制（如果启用）
        if self.game.use_zobrist:
            self.assertEqual(self.game.zobrist_hash, copied_game.zobrist_hash)
            self.assertEqual(len(self.game.hash_history), len(copied_game.hash_history))

        # 修改原游戏不应影响复制的游戏
        self.game.make_move(2, 2)
        self.assertNotEqual(self.game.board[2, 2], copied_game.board[2, 2])

    def test_score_calculation(self):
        """测试计分（Tromp-Taylor规则）"""
        black_score, white_score = self.game.calculate_score()
        # 空棋盘：黑方得分为0，白方有贴目7.5
        self.assertEqual(black_score, 0.0)  # 空棋盘黑方得分为0
        self.assertEqual(white_score, 7.5)  # 白方有贴目

        # 放置一个黑子后验证
        self.game.make_move(0, 0)  # 黑方落子
        black_score, white_score = self.game.calculate_score()
        # 现在黑方应该有至少1分（棋子数）
        # 注意：面积计分可能包含领地，所以我们检查是否有黑子
        self.assertGreaterEqual(black_score, 1.0)  # 黑方应该至少有1个棋子的分数
        self.assertEqual(white_score, 7.5)  # 白方仍然只有贴目


if __name__ == '__main__':
    unittest.main()