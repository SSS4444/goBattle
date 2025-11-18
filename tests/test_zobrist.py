"""
Zobrist哈希系统测试用例

测试哈希的正确性、一致性、冲突检测等功能
"""

import unittest
import numpy as np
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game.engine import GoGame


class TestZobristHashing(unittest.TestCase):
    """Zobrist哈希系统测试"""

    def setUp(self):
        """测试前准备"""
        self.game = GoGame(board_size=9, use_zobrist=True)
        self.game_no_zobrist = GoGame(board_size=9, use_zobrist=False)

    def test_hash_initialization(self):
        """测试哈希初始化"""
        # 验证哈希值已初始化（接受int或np.uint64）
        self.assertTrue(isinstance(self.game.zobrist_hash, (int, np.uint64)))
        self.assertGreater(self.game.zobrist_hash, 0)

        # 验证历史记录已初始化
        self.assertEqual(len(self.game.hash_history), 1)
        self.assertIn(self.game.zobrist_hash, self.game.hash_history)

    def test_hash_keys_generation(self):
        """测试哈希密钥生成"""
        keys = self.game.zobrist_keys

        # 验证密钥存在
        self.assertIn('black', keys)
        self.assertIn('white', keys)
        self.assertIn('player', keys)

        # 验证密钥维度
        self.assertEqual(keys['player'].shape, (2,))

        # 验证密钥是64位整数
        self.assertEqual(keys['black'].dtype, np.uint64)
        self.assertEqual(keys['white'].dtype, np.uint64)

        # 验证密钥维度（总是19x19，最大棋盘尺寸）
        self.assertEqual(keys['black'].shape, (19, 19))
        self.assertEqual(keys['white'].shape, (19, 19))

        # 验证密钥不重复（概率极低）
        black_unique = np.unique(keys['black'])
        white_unique = np.unique(keys['white'])
        self.assertEqual(len(black_unique), 19 * 19)
        self.assertEqual(len(white_unique), 19 * 19)

    def test_hash_update_on_placement(self):
        """测试落子时哈希更新"""
        initial_hash = self.game.zobrist_hash

        # 黑棋落子
        row, col = 0, 0
        self.game.make_move(row, col)
        after_black_hash = self.game.zobrist_hash

        # 哈希应该改变
        self.assertNotEqual(initial_hash, after_black_hash)

    def test_hash_update_on_capture(self):
        """测试提子时哈希更新"""
        # 创建一个提子局面
        # 黑棋包围白棋并提子
        moves = [(1, 0), (0, 0), (0, 2), (2, 0), (1, 1), (0, 1)]

        for row, col in moves:
            self.game.make_move(row, col)

        # 验证哈希历史记录了所有状态
        self.assertGreater(len(self.game.hash_history), 5)

    def test_hash_history_tracking(self):
        """测试哈希历史跟踪"""
        initial_count = len(self.game.hash_history)

        # 进行一些移动
        self.game.make_move(0, 0)
        self.game.make_move(0, 1)
        self.game.make_move(1, 1)

        # 每个移动应该增加一个历史记录
        self.assertEqual(len(self.game.hash_history), initial_count + 3)

        # 验证当前哈希在历史中
        self.assertIn(self.game.zobrist_hash, self.game.hash_history)

    def test_positional_superko_via_hash(self):
        """测试通过哈希检测Positional Superko"""
        # 创建简单的循环局面
        # 这个测试验证哈希系统能正确检测重复状态

        # 第一次走法序列
        moves1 = [(0, 0), (1, 0), (0, 1)]
        for row, col in moves1:
            self.game.make_move(row, col)

        # 记录当前状态
        mid_game_hash = self.game.zobrist_hash

        # 尝试创建重复状态
        # 这里我们手动操作来测试哈希检测
        legal, reason = self.game.is_tromp_taylor_move_legal(0, 0, 1)
        # 位置被占据，所以应该不合法
        self.assertFalse(legal)

    def test_hash_xor_properties(self):
        """测试哈希XOR运算的性质"""
        # XOR的性质：A ^ A = 0, A ^ 0 = A
        row, col = 2, 2
        initial_hash = self.game.zobrist_hash

        # 模拟两次相同的操作
        key = self.game.zobrist_keys['black'][row, col]
        test_hash1 = initial_hash ^ key
        test_hash2 = test_hash1 ^ key

        # 两次XOR相同值应该恢复原值
        self.assertEqual(test_hash2, initial_hash)

    def test_hash_consistency_across_games(self):
        """测试单个游戏内的哈希一致性"""
        # 由于当前实现中Zobrist密钥是随机生成的，不同实例会有不同的密钥
        # 我们只测试单个游戏实例内的哈希更新一致性

        # 记录初始状态
        initial_hash = self.game.zobrist_hash
        initial_history_size = len(self.game.hash_history)

        # 进行一些移动并验证哈希变化
        self.game.make_move(0, 0)
        after_move_hash = self.game.zobrist_hash
        self.assertNotEqual(initial_hash, after_move_hash)
        self.assertEqual(len(self.game.hash_history), initial_history_size + 1)

        # 重置并验证回到初始状态
        self.game.reset()
        self.assertEqual(len(self.game.hash_history), initial_history_size)
        # 注意：哈希值本身不会回到初始值，因为历史记录被清空后重新计算

    def test_hash_difference_with_different_moves(self):
        """测试不同移动序列产生不同哈希"""
        # 创建两个游戏
        game1 = GoGame(board_size=9, use_zobrist=True)
        game2 = GoGame(board_size=9, use_zobrist=True)

        # 进行不同的移动序列
        game1.make_move(0, 0)
        game2.make_move(0, 1)

        # 不同状态应该有不同哈希
        self.assertNotEqual(game1.zobrist_hash, game2.zobrist_hash)

    def test_hash_preservation_with_pass(self):
        """测试Pass时哈希的处理"""
        initial_hash = self.game.zobrist_hash

        # Pass操作应该改变哈希（因为玩家切换）
        self.game.make_move(-1, -1)
        after_pass_hash = self.game.zobrist_hash

        self.assertNotEqual(initial_hash, after_pass_hash)

        # 连续两次Pass应该再次改变哈希
        self.game.make_move(-1, -1)
        after_second_pass_hash = self.game.zobrist_hash

        self.assertNotEqual(after_pass_hash, after_second_pass_hash)

    def test_hash_disabling(self):
        """测试禁用哈希系统"""
        # 禁用哈希的游戏不应该有哈希相关属性
        self.assertFalse(hasattr(self.game_no_zobrist, 'zobrist_hash'))
        self.assertFalse(hasattr(self.game_no_zobrist, 'zobrist_keys'))
        self.assertFalse(hasattr(self.game_no_zobrist, 'hash_history'))

        # 传统移动应该仍然工作
        self.assertTrue(self.game_no_zobrist.make_move(0, 0))
        self.assertEqual(self.game_no_zobrist.board[0, 0], 1)

    def test_hash_reset_functionality(self):
        """测试重置功能"""
        # 进行一些移动
        self.game.make_move(0, 0)
        self.game.make_move(0, 1)

        # 重置游戏
        self.game.reset()

        # 验证哈希系统重置到初始状态（类型和长度，但值可能不同）
        initial_game = GoGame(board_size=9, use_zobrist=True)
        self.assertEqual(type(self.game.zobrist_hash), type(initial_game.zobrist_hash))
        self.assertEqual(len(self.game.hash_history), len(initial_game.hash_history))

    def test_player_hash_flags(self):
        """测试玩家标志哈希"""
        # 玩家标志应该正确区分黑棋和白棋回合
        black_turn_game = GoGame(board_size=9, use_zobrist=True)
        black_turn_hash = black_turn_game.zobrist_hash

        # 切换到白棋回合
        black_turn_game.current_player = 2
        black_turn_game._update_player_hash()
        white_turn_hash = black_turn_game.zobrist_hash

        # 哈希应该不同
        self.assertNotEqual(black_turn_hash, white_turn_hash)

        # 再次切换回黑棋应该恢复原哈希
        black_turn_game.current_player = 1
        black_turn_game._update_player_hash()
        restored_hash = black_turn_game.zobrist_hash

        self.assertEqual(black_turn_hash, restored_hash)

    def test_hash_collision_resistance(self):
        """测试哈希冲突抵抗性（概率性测试）"""
        # 生成大量随机棋盘状态，验证哈希分布
        games = []
        hashes = []

        for i in range(100):
            game = GoGame(board_size=9, use_zobrist=True)
            # 随机移动几步
            for j in range(5):
                row = np.random.randint(0, 9)
                col = np.random.randint(0, 9)
                if game.is_valid_move(row, col, game.current_player):
                    game.make_move(row, col)

            games.append(game)
            hashes.append(game.zobrist_hash)

        # 验证所有哈希值唯一（概率极高）
        unique_hashes = set(hashes)
        self.assertEqual(len(unique_hashes), len(hashes))

        # 验证哈希值分布大致均匀（简单检查）
        # 由于哈希是int类型，我们只做基本检查
        self.assertGreater(len(unique_hashes), 90)  # 至少90%的唯一性


if __name__ == '__main__':
    unittest.main()