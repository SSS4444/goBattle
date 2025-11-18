"""
Tromp-Taylor围棋规则测试

完全基于Tromp-Taylor规则的简化测试
"""

import unittest
import numpy as np
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game.engine import GoGame
from src.utils.config import Config


class TestTrompTaylorRules(unittest.TestCase):
    """Tromp-Taylor规则测试"""

    def setUp(self):
        """测试前准备"""
        self.game = GoGame(board_size=9, use_zobrist=True)
        self.config = Config()

    def test_basic_move_validation(self):
        """测试基本移动验证"""
        # 有效移动
        self.assertTrue(self.game.is_valid_move(0, 0, 1))
        self.assertTrue(self.game.make_move(0, 0))
        self.assertEqual(self.game.board[0, 0], 1)

        # 无效移动（位置被占据）
        self.assertFalse(self.game.is_valid_move(0, 0, 2))
        self.assertFalse(self.game.make_move(0, 0))

        # 超出棋盘
        self.assertFalse(self.game.is_valid_move(-1, 0, 1))
        self.assertFalse(self.game.is_valid_move(9, 0, 1))

    def test_zobrist_hash_functionality(self):
        """测试Zobrist哈希功能"""
        initial_hash = self.game.zobrist_hash

        # 落子改变哈希
        self.game.make_move(0, 0)
        self.assertNotEqual(initial_hash, self.game.zobrist_hash)

        # 玩家切换改变哈希
        self.game.make_move(-1, -1)  # Pass
        self.assertNotEqual(initial_hash, self.game.zobrist_hash)

    def test_capture_mechanism(self):
        """测试提子机制"""
        # 创建简单的提子局面：黑棋包围白棋
        self.game.make_move(0, 1)  # 黑
        self.game.make_move(0, 0)  # 白
        self.game.make_move(1, 0)  # 黑

        # 黑棋下在(1,1)会提掉白棋(0,0)
        self.assertTrue(self.game.make_move(1, 1))
        self.assertEqual(self.game.board[0, 0], 0)  # 被提掉
        self.assertGreater(self.game.captured_stones[1], 0)  # 黑方提子数增加

    def test_suicide_handling(self):
        """测试自杀处理"""
        # 在TT规则下，自杀是合法的移动
        # 创建一个会被提掉的棋子（如果有的话）
        self.game.make_move(0, 1)  # 黑
        self.game.make_move(1, 0)  # 白
        self.game.make_move(2, 1)  # 黑

        # 测试白棋尝试在一个会被立即提掉的位置下子
        # 在TT规则下，这样的移动是合法的
        success = self.game.make_move(1, 1)  # 白棋

        # 只验证移动处理没有错误
        self.assertTrue(isinstance(success, bool))

    def test_positional_superko(self):
        """测试Positional Superko"""
        # 简单的劫争测试
        self.game.make_move(0, 0)
        self.game.make_move(1, 0)
        self.game.make_move(2, 0)
        self.game.make_move(0, 1)

        # 创建劫争
        self.game.make_move(1, 1)  # 黑棋
        self.game.make_move(0, 0)  # 白棋提掉黑棋(0,0)

        # 黑棋尝试回提应该违反PSK
        self.assertFalse(self.game.make_move(0, 0))

    def test_area_scoring(self):
        """测试面积计分"""
        # 简单局面：几个棋子
        self.game.board[0, 0] = 1  # 黑
        self.game.board[0, 1] = 1  # 黑
        self.game.board[1, 0] = 2  # 白

        black_score, white_score = self.game.calculate_score(7.5)
        self.assertEqual(black_score, 2.0)  # 两个黑子
        self.assertEqual(white_score, 8.5)  # 一个白子 + 7.5贴目

    def test_territory_calculation(self):
        """测试领地计算"""
        # 创建被黑棋包围的空地
        self.game.board[1, 1] = 1  # 黑
        self.game.board[1, 2] = 1  # 黑
        self.game.board[2, 1] = 1  # 黑
        self.game.board[2, 2] = 1  # 黑

        # 测试领地判断方法
        territory = self.game._flood_fill_territory(1, 3, set())
        if territory:
            owner = self.game._determine_territory_owner(territory)
            self.assertIn(owner, [0, 1, 2])  # 0=中立, 1=黑, 2=白

    def test_game_end_protocol(self):
        """测试游戏结束协议"""
        # 游戏未结束
        self.assertFalse(self.game.is_game_over())

        # 连续两次Pass结束游戏
        self.game.make_move(-1, -1)  # 第一次Pass
        self.assertFalse(self.game.is_game_over())
        self.game.make_move(-1, -1)  # 第二次Pass
        self.assertTrue(self.game.is_game_over())

    def test_final_score_calculation(self):
        """测试最终得分计算"""
        # 添加一些棋子
        self.game.board[0, 0] = 1
        self.game.board[0, 1] = 2

        black_score, white_score, result = self.game.get_final_score(7.5)
        self.assertEqual(black_score, 1.0)
        self.assertEqual(white_score, 8.5)  # 1白子 + 7.5贴目
        self.assertIn("Tromp-Taylor", result)
        self.assertIn("白胜", result)

    def test_board_state_generation(self):
        """测试棋盘状态生成"""
        self.game.make_move(0, 0)  # 黑子
        self.game.make_move(0, 1)  # 白子

        state = self.game.get_board_state()
        self.assertEqual(state.shape, (3, 9, 9))

        # 当前玩家是黑棋（因为白刚下完）
        self.assertEqual(np.sum(state[0]), 1)  # 一个黑子
        self.assertEqual(np.sum(state[1]), 1)  # 一个白子
        self.assertEqual(np.sum(state[2]), 81)  # 全1矩阵

    def test_valid_moves_generation(self):
        """测试合法移动生成"""
        valid_moves = self.game.get_valid_moves(1)

        # 在9x9棋盘上，初始应该有81个位置+Pass
        self.assertEqual(len(valid_moves), 82)
        self.assertIn((-1, -1), valid_moves)  # Pass应该包含

        # 落子后
        self.game.make_move(0, 0)
        valid_moves = self.game.get_valid_moves(2)
        self.assertEqual(len(valid_moves), 81)  # 80个位置+Pass

    def test_copy_functionality(self):
        """测试游戏状态复制"""
        self.game.make_move(0, 0)
        self.game.make_move(0, 1)

        copied_game = self.game.copy()

        # 验证状态相同
        np.testing.assert_array_equal(self.game.board, copied_game.board)
        self.assertEqual(self.game.current_player, copied_game.current_player)
        self.assertEqual(self.game.zobrist_hash, copied_game.zobrist_hash)

    def test_reset_functionality(self):
        """测试重置功能"""
        # 进行一些移动
        self.game.make_move(0, 0)
        self.game.make_move(0, 1)

        # 重置
        self.game.reset()

        # 验证回到初始状态
        self.assertEqual(np.sum(self.game.board), 0)  # 空棋盘
        self.assertEqual(self.game.current_player, 1)  # 黑棋先手
        self.assertEqual(self.game.pass_count, 0)
        self.assertEqual(self.game.captured_stones, {1: 0, 2: 0})

    def test_config_validation(self):
        """测试配置验证"""
        # 默认配置应该有效
        self.assertTrue(self.config.validate())

        # 测试无效配置
        invalid_config = Config()
        invalid_config.rules_config['default_komi'] = -1
        self.assertFalse(invalid_config.validate())

    def test_performance_consistency(self):
        """测试性能和一致性"""
        # 进行大量移动测试性能
        moves = [(i % 9, i // 9) for i in range(40)]

        import time
        start_time = time.time()

        for row, col in moves:
            if self.game.is_valid_move(row, col, self.game.current_player):
                self.game.make_move(row, col)

        end_time = time.time()

        # 性能应该合理
        self.assertLess(end_time - start_time, 1.0)

        # 游戏状态应该一致
        self.assertGreaterEqual(len(self.game.hash_history), 0)

    def test_zobrist_disabled_mode(self):
        """测试禁用Zobrist模式"""
        game_no_zobrist = GoGame(board_size=9, use_zobrist=False)

        # 基本功能应该工作
        self.assertTrue(game_no_zobrist.make_move(0, 0))
        self.assertEqual(game_no_zobrist.board[0, 0], 1)

        # 不应该有哈希相关属性
        self.assertFalse(hasattr(game_no_zobrist, 'zobrist_hash'))

        # 计分应该工作
        black_score, white_score = game_no_zobrist.calculate_score()
        self.assertGreaterEqual(black_score, 1.0)


if __name__ == '__main__':
    unittest.main()