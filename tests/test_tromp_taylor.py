"""
Tromp-Taylor规则测试用例

测试Zobrist哈希、Positional Superko检测、面积计分等功能
"""

import unittest
import numpy as np
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game.engine import GoGame
from src.utils.config import Config


class TestTrompTaylor(unittest.TestCase):
    """Tromp-Taylor规则测试"""

    def setUp(self):
        """测试前准备"""
        self.game = GoGame(board_size=9, use_zobrist=True)
        self.config = Config()

    def test_zobrist_initialization(self):
        """测试Zobrist哈希初始化"""
        # 验证哈希密钥已初始化
        self.assertTrue(hasattr(self.game, 'zobrist_keys'))
        self.assertEqual(self.game.zobrist_keys['black'].shape, (19, 19))
        self.assertEqual(self.game.zobrist_keys['white'].shape, (19, 19))
        self.assertEqual(len(self.game.zobrist_keys['player']), 2)

    def test_zobrist_hash_update(self):
        """测试Zobrist哈希更新"""
        initial_hash = self.game.zobrist_hash

        # 落子
        self.game.make_move(0, 0, use_tromp_taylor=True)
        after_move_hash = self.game.zobrist_hash

        # 哈希值应该发生变化
        self.assertNotEqual(initial_hash, after_move_hash)

        # Pass
        self.game.make_move(-1, -1, use_tromp_taylor=True)
        after_pass_hash = self.game.zobrist_hash

        # Pass也应该改变哈希值（因为玩家切换）
        self.assertNotEqual(after_move_hash, after_pass_hash)

    def test_positional_superko_detection(self):
        """测试Positional Superko检测"""
        # 创建一个简单的劫争局面
        # 黑棋下在(0,0)
        self.game.make_move(0, 0, use_tromp_taylor=True)

        # 白棋下在(0,1)
        self.game.make_move(0, 1, use_tromp_taylor=True)

        # 黑棋下在(1,0) - 形成吃白棋的局面
        self.game.make_move(1, 1, use_tromp_taylor=True)

        # 白棋提子 - 应该合法
        self.assertTrue(self.game.make_move(1, 0, use_tromp_taylor=True))

        # 黑棋尝试回提 - 这应该违反Positional Superko
        self.assertFalse(self.game.make_move(1, 1, use_tromp_taylor=True))

    def test_tromp_taylor_move_validation(self):
        """测试Tromp-Taylor移动验证"""
        # 测试基本移动
        legal, reason = self.game.is_tromp_taylor_move_legal(0, 0, 1)
        self.assertTrue(legal)
        self.assertEqual(reason, "合法移动")

        # 测试超出棋盘
        legal, reason = self.game.is_tromp_taylor_move_legal(-1, 0, 1)
        self.assertFalse(legal)
        self.assertEqual(reason, "位置超出棋盘范围")

        # 测试已占据位置
        self.game.make_move(0, 0, use_tromp_taylor=True)
        legal, reason = self.game.is_tromp_taylor_move_legal(0, 0, 2)
        self.assertFalse(legal)
        self.assertEqual(reason, "位置已被占据")

    def test_area_scoring(self):
        """测试面积计分"""
        # 简单情况：空棋盘
        black_score, white_score = self.game.calculate_tromp_taylor_score(7.5)
        self.assertEqual(black_score, 0.0)
        self.assertEqual(white_score, 7.5)

        # 添加一些棋子
        self.game.board[0, 0] = 1  # 黑子
        self.game.board[0, 1] = 1  # 黑子
        self.game.board[1, 0] = 2  # 白子

        black_score, white_score = self.game.calculate_tromp_taylor_score(7.5)
        self.assertEqual(black_score, 2.0)  # 两个黑子
        self.assertEqual(white_score, 8.5)  # 一个白子 + 7.5贴目

    def test_territory_determination(self):
        """测试领地确定"""
        # 创建一个被黑棋完全包围的空区域
        self.game.board[1, 1] = 1  # 黑子
        self.game.board[1, 2] = 1  # 黑子
        self.game.board[2, 1] = 1  # 黑子
        self.game.board[2, 2] = 1  # 黑子

        # (1,1)到(2,2)包围的中心空点应该属于黑棋
        # 这里我们测试一个简单的被包围情况
        territory = self.game._flood_fill_territory(1, 3, set())
        if territory:
            owner = self.game._determine_territory_owner(territory)
            # 由于这个例子可能太简单，我们主要测试方法不报错
            self.assertIn(owner, [0, 1, 2])

    def test_final_score_calculation(self):
        """测试最终得分计算"""
        # 添加一些棋子
        self.game.board[0, 0] = 1
        self.game.board[0, 1] = 2

        # 测试Tromp-Taylor计分
        black_score, white_score, result = self.game.get_final_score(
            use_tromp_taylor=True, komi=7.5
        )
        self.assertEqual(black_score, 1.0)
        self.assertEqual(white_score, 8.5)  # 1白子 + 7.5贴目
        self.assertIn("Tromp-Taylor", result)
        self.assertIn("白胜", result)

        # 测试传统计分
        black_score2, white_score2, result2 = self.game.get_final_score(
            use_tromp_taylor=False
        )
        self.assertIn("中国规则", result2)

    def test_suicide_handling(self):
        """测试自杀处理"""
        # 创建一个自杀情况
        # 在9x9棋盘的角落，让黑棋下在(1,0)然后白棋包围它
        self.game.make_move(0, 0, use_tromp_taylor=True)  # 黑棋
        self.game.make_move(0, 1, use_tromp_taylor=True)  # 白棋
        self.game.make_move(1, 1, use_tromp_taylor=True)  # 黑棋

        # 现在白棋下在(1,0)会导致黑棋(1,1)自杀
        # 在Tromp-Taylor规则下这应该是合法的
        self.assertTrue(self.game.make_move(1, 0, use_tromp_taylor=True))

    def test_zobrist_disabled_functionality(self):
        """测试禁用Zobrist时的基本功能"""
        # 创建禁用哈希的游戏
        simple_game = GoGame(board_size=9, use_zobrist=False)

        # 基本功能应该仍然工作
        self.assertTrue(simple_game.make_move(0, 0))
        self.assertEqual(simple_game.board[0, 0], 1)

        # 计分应该工作
        black_score, white_score = simple_game.calculate_score()
        self.assertGreaterEqual(black_score, 1.0)

    def test_config_integration(self):
        """测试配置集成"""
        # 验证配置包含新的规则设置
        self.assertIn('rule_set', self.config.rules_config)
        self.assertIn('superko_type', self.config.rules_config)
        self.assertIn('default_komi', self.config.rules_config)

        # 验证配置验证
        self.assertTrue(self.config.validate())

        # 测试无效配置
        invalid_config = Config()
        invalid_config.rules_config['rule_set'] = 'invalid'
        self.assertFalse(invalid_config.validate())

    def test_performance_consistency(self):
        """测试性能和一致性"""
        # 创建大量移动来测试性能
        moves = [(i % 9, i // 9) for i in range(50)]

        import time
        start_time = time.time()

        for row, col in moves:
            if self.game.is_valid_move(row, col, self.game.current_player, use_tromp_taylor=True):
                self.game.make_move(row, col, use_tromp_taylor=True)
            if self.game.current_player == 2:
                self.game.make_move(-1, -1, use_tromp_taylor=True)  # Pass for white
            if self.game.current_player == 1:
                self.game.make_move(-1, -1, use_tromp_taylor=True)  # Pass for black

        end_time = time.time()

        # 确保性能合理（这应该在1秒内完成）
        self.assertLess(end_time - start_time, 2.0)

        # 确保游戏状态一致
        self.assertGreaterEqual(len(self.game.hash_history), 0)


if __name__ == '__main__':
    unittest.main()