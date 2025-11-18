"""
围棋游戏引擎

实现围棋的基本规则，包括落子、提子、打劫等。
支持Tromp-Taylor规则和Zobrist哈希优化。
"""

import numpy as np
import random
from typing import Tuple, Set, Optional, List, Dict


class GoGame:
    """围棋游戏引擎"""

    def __init__(self, board_size: int = 19, use_zobrist: bool = True):
        self.board_size = board_size
        self.board = np.zeros((board_size, board_size), dtype=np.int8)  # 0: 空, 1: 黑, 2: 白
        self.current_player = 1  # 1: 黑, 2: 白
        self.captured_stones = {1: 0, 2: 0}  # 提子数
        self.pass_count = 0  # 连续pass次数

        # 历史状态（用于向后兼容）
        self.history = []

        # Zobrist哈希系统（仅在启用时创建）
        self.use_zobrist = use_zobrist
        if self.use_zobrist:
            self.zobrist_hash = 0
            self.hash_history = set()  # 用于Positional Superko检测
            self._init_zobrist_keys()
            self.zobrist_hash = self._calculate_initial_hash()
            self.hash_history.add(self.zobrist_hash)

        # 群组管理 (用于增量更新)
        self.groups = {}  # (row, col) -> group_id
        self.group_data = {}  # group_id -> {'stones': set, 'liberties': set, 'color': int}
        self.next_group_id = 1

    def reset(self):
        """重置棋盘"""
        self.board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        self.current_player = 1
        self.history = []
        self.captured_stones = {1: 0, 2: 0}
        self.pass_count = 0

        # 重置群组管理
        self.groups.clear()
        self.group_data.clear()
        self.next_group_id = 1

        # 重置Zobrist哈希系统（如果启用）
        if self.use_zobrist:
            self.zobrist_hash = self._calculate_initial_hash()
            self.hash_history.clear()
            self.hash_history.add(self.zobrist_hash)

    def copy(self):
        """复制当前状态"""
        new_game = GoGame(self.board_size, use_zobrist=self.use_zobrist)
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.history = self.history.copy()
        new_game.captured_stones = self.captured_stones.copy()
        new_game.pass_count = self.pass_count

        # 复制Zobrist相关状态（仅在启用时）
        if self.use_zobrist:
            new_game.zobrist_hash = self.zobrist_hash
            new_game.hash_history = self.hash_history.copy()
            new_game.zobrist_keys = self.zobrist_keys  # 共享密钥

        # 复制群组信息
        new_game.groups = self.groups.copy()
        new_game.group_data = {}
        for group_id, data in self.group_data.items():
            new_game.group_data[group_id] = {
                'stones': data['stones'].copy(),
                'liberties': data['liberties'].copy(),
                'color': data['color']
            }
        new_game.next_group_id = self.next_group_id

        return new_game

    def get_neighbors(self, row: int, col: int) -> List[Tuple[int, int]]:
        """获取邻居位置"""
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            r, c = row + dr, col + dc
            if 0 <= r < self.board_size and 0 <= c < self.board_size:
                neighbors.append((r, c))
        return neighbors

    def get_group(self, row: int, col: int) -> Set[Tuple[int, int]]:
        """获取连通的棋子组"""
        if self.board[row, col] == 0:
            return set()

        color = self.board[row, col]
        group = set()
        stack = [(row, col)]

        while stack:
            r, c = stack.pop()
            if (r, c) in group:
                continue
            group.add((r, c))

            for nr, nc in self.get_neighbors(r, c):
                if self.board[nr, nc] == color and (nr, nc) not in group:
                    stack.append((nr, nc))

        return group


    def simple_score(self) -> Tuple[float, float]:
        """
        简单计分（中国规则）
        返回: (黑方得分, 白方得分)
        """
        black_score = 0
        white_score = 7.5  # 贴目

        # 计算棋子数和地
        visited = set()
        for r in range(self.board_size):
            for c in range(self.board_size):
                if (r, c) in visited:
                    continue

                if self.board[r, c] == 1:
                    black_score += 1
                    visited.add((r, c))
                elif self.board[r, c] == 2:
                    white_score += 1
                    visited.add((r, c))
                else:
                    # 计算空点属于谁
                    territory = self.get_territory(r, c)
                    visited.update(territory)
                    owner = self.get_territory_owner(territory)
                    if owner == 1:
                        black_score += len(territory)
                    elif owner == 2:
                        white_score += len(territory)

        return black_score, white_score


    def get_liberties(self, group: Set[Tuple[int, int]]) -> int:
        """计算棋子组的气"""
        liberties = set()
        for r, c in group:
            for nr, nc in self.get_neighbors(r, c):
                if self.board[nr, nc] == 0:
                    liberties.add((nr, nc))
        return len(liberties)

    def remove_group(self, group: Set[Tuple[int, int]]):
        """提子"""
        for r, c in group:
            self.board[r, c] = 0

    def is_valid_move(self, row: int, col: int, player: int) -> bool:
        """
        检查落子是否合法（Tromp-Taylor规则）

        Args:
            row, col: 落子位置
            player: 玩家 (1=黑, 2=白)

        Returns:
            bool: 是否合法
        """
        # 基本检查
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            return False

        if self.board[row, col] != 0:
            return False

        # 使用Tromp-Taylor规则验证
        if self.use_zobrist:
            legal, reason = self.is_tromp_taylor_move_legal(row, col, player)
            return legal
        else:
            # 简化的验证：仅检查基本合法性
            return True

    def make_move(self, row: int, col: int) -> bool:
        """
        落子（Tromp-Taylor规则）

        Args:
            row, col: 落子位置 (-1, -1 表示Pass)

        Returns:
            bool: 是否成功落子
        """
        if row == -1 and col == -1:  # Pass
            self.pass_count += 1
            self.current_player = 3 - self.current_player
            self.add_to_history()
            if self.use_zobrist:
                self._update_player_hash()
            return True

        self.pass_count = 0

        # 检查移动合法性
        if not self.is_valid_move(row, col, self.current_player):
            return False

        # 执行Tromp-Taylor四步流程
        player = self.current_player

        # 步骤1: 落子
        self.board[row, col] = player
        if self.use_zobrist:
            self._update_zobrist_hash(row, col, player, 'place')

        # 步骤2: 提取对手无气的棋子
        opponent = 3 - player
        captured_groups = []
        for nr, nc in self.get_neighbors(row, col):
            if self.board[nr, nc] == opponent:
                group = self.get_group(nr, nc)
                if self.get_liberties(group) == 0:
                    captured_groups.append(group)

        # 提子
        for group in captured_groups:
            for r, c in group:
                self.board[r, c] = 0
                if self.use_zobrist:
                    self._update_zobrist_hash(r, c, opponent, 'remove')
                self.captured_stones[player] += 1

        # 步骤3: 自清（移除无气的己方棋子）
        my_group = self.get_group(row, col)
        if self.get_liberties(my_group) == 0:
            # 自杀：移除己方棋子
            for r, c in my_group:
                self.board[r, c] = 0
                if self.use_zobrist:
                    self._update_zobrist_hash(r, c, player, 'remove')
                self.captured_stones[opponent] += 1

        # 步骤4: 更新状态
        if self.use_zobrist:
            self._update_player_hash()
        self.current_player = 3 - self.current_player
        self.add_to_history()

        return True

    def is_game_over(self) -> bool:
        """判断游戏是否结束（双方连续pass）"""
        return self.pass_count >= 2

    def get_valid_moves(self, player: int) -> List[Tuple[int, int]]:
        """获取所有合法落子位置"""
        valid_moves = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.is_valid_move(r, c, player):
                    valid_moves.append((r, c))
        valid_moves.append((-1, -1))  # Pass
        return valid_moves

    def get_board_state(self) -> np.ndarray:
        """
        获取棋盘状态，用于神经网络输入
        返回形状: (3, board_size, board_size)
        通道0: 当前玩家的棋子
        通道1: 对手的棋子
        通道2: 全1矩阵（表示当前玩家）
        """
        state = np.zeros((3, self.board_size, self.board_size), dtype=np.float32)
        state[0] = (self.board == self.current_player).astype(np.float32)
        state[1] = (self.board == (3 - self.current_player)).astype(np.float32)
        state[2] = np.ones((self.board_size, self.board_size), dtype=np.float32)
        return state

    def calculate_score(self, komi: float = 7.5) -> Tuple[float, float]:
        """
        Tromp-Taylor规则面积计分

        Args:
            komi: 贴目数量

        Returns:
            Tuple[float, float]: (黑方得分, 白方得分)
        """
        black_area = 0
        white_area = 0

        # 1. 计算棋盘上的棋子数量（面积计分的核心）
        black_area += np.sum(self.board == 1)
        white_area += np.sum(self.board == 2)

        # 2. 计算空白区域的归属（不移除死子）
        visited = set()
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.board[r, c] == 0 and (r, c) not in visited:
                    # 找到连通的空白区域
                    territory = self._flood_fill_territory(r, c, visited)
                    if not territory:
                        continue

                    # 判断空地归属
                    owner = self._determine_territory_owner(territory)
                    if owner == 1:
                        black_area += len(territory)
                    elif owner == 2:
                        white_area += len(territory)
                    # 中立点（公气）不计入任何一方

        # 3. 应用贴目
        white_area += komi

        return float(black_area), float(white_area)

    def get_territory(self, row: int, col: int) -> Set[Tuple[int, int]]:
        """获取连通的空白区域"""
        if self.board[row, col] != 0:
            return set()

        territory = set()
        stack = [(row, col)]

        while stack:
            r, c = stack.pop()
            if (r, c) in territory or self.board[r, c] != 0:
                continue
            territory.add((r, c))

            for nr, nc in self.get_neighbors(r, c):
                if self.board[nr, nc] == 0 and (nr, nc) not in territory:
                    stack.append((nr, nc))

        return territory

    def get_territory_owner(self, territory: Set[Tuple[int, int]]) -> int:
        """判断领地属于谁 (1: 黑, 2: 白, 0: 未定)"""
        adjacent_colors = set()
        for r, c in territory:
            for nr, nc in self.get_neighbors(r, c):
                if self.board[nr, nc] != 0:
                    adjacent_colors.add(self.board[nr, nc])

        if len(adjacent_colors) == 1:
            return list(adjacent_colors)[0]
        return 0  # 未定

    def _flood_fill_territory(self, start_row: int, start_col: int, visited: Set[Tuple[int, int]]) -> Set[Tuple[int, int]]:
        """
        洪水填充算法获取连通空白区域

        Args:
            start_row, start_col: 起始坐标
            visited: 已访问位置集合

        Returns:
            Set[Tuple[int, int]]: 连通的空白位置集合
        """
        if self.board[start_row, start_col] != 0:
            return set()

        territory = set()
        stack = [(start_row, start_col)]

        while stack:
            r, c = stack.pop()
            if (r, c) in visited or self.board[r, c] != 0:
                continue

            territory.add((r, c))
            visited.add((r, c))

            # 添加相邻的空白位置
            for nr, nc in self.get_neighbors(r, c):
                if self.board[nr, nc] == 0 and (nr, nc) not in visited:
                    stack.append((nr, nc))

        return territory

    def _determine_territory_owner(self, territory: Set[Tuple[int, int]]) -> int:
        """
        确定空白区域的归属（Tromp-Taylor规则）

        Args:
            territory: 空白位置集合

        Returns:
            int: 1=黑方, 2=白方, 0=中立
        """
        adjacent_colors = set()
        for r, c in territory:
            for nr, nc in self.get_neighbors(r, c):
                if self.board[nr, nc] in [1, 2]:
                    adjacent_colors.add(self.board[nr, nc])

        # 只有被一种颜色包围的空地才属于该颜色
        if len(adjacent_colors) == 1:
            return list(adjacent_colors)[0]
        return 0  # 中立点（公气）

    def get_final_score(self, komi: float = 7.5) -> Tuple[float, float, str]:
        """
        获取最终得分（Tromp-Taylor规则）

        Args:
            komi: 贴目数量

        Returns:
            Tuple[float, float, str]: (黑方得分, 白方得分, 结果描述)
        """
        black_score, white_score = self.calculate_score(komi)

        if black_score > white_score:
            result = f"黑胜 {black_score - white_score:.1f}目"
        elif white_score > black_score:
            result = f"白胜 {white_score - black_score:.1f}目"
        else:
            result = "平局"

        return black_score, white_score, f"Tromp-Taylor - {result}"

    # ========== Zobrist哈希系统 ==========

    def _init_zobrist_keys(self):
        """初始化Zobrist哈希密钥"""
        if hasattr(self, 'zobrist_keys'):
            return  # 避免重复初始化

        # 为19x19棋盘生成密钥，支持不同尺寸的棋盘
        max_size = 19
        self.zobrist_keys = {
            'black': np.zeros((max_size, max_size), dtype=np.uint64),
            'white': np.zeros((max_size, max_size), dtype=np.uint64),
            'player': np.array([np.random.randint(1, 2**64-1, dtype=np.uint64) for _ in range(2)])
        }

        # 为每个位置生成随机64位密钥
        for i in range(max_size):
            for j in range(max_size):
                self.zobrist_keys['black'][i, j] = np.random.randint(1, 2**64-1, dtype=np.uint64)
                self.zobrist_keys['white'][i, j] = np.random.randint(1, 2**64-1, dtype=np.uint64)

    def _calculate_initial_hash(self) -> int:
        """计算初始空棋盘的哈希值"""
        h = 0
        # 添加当前玩家标志
        h ^= self.zobrist_keys['player'][self.current_player - 1]
        return h

    def _update_zobrist_hash(self, row: int, col: int, color: int, action: str):
        """
        更新Zobrist哈希值

        Args:
            row, col: 位置坐标
            color: 棋子颜色 (1=黑, 2=白)
            action: 'place' 或 'remove'
        """
        if not self.use_zobrist:
            return

        if action == 'place':
            if color == 1:
                self.zobrist_hash ^= self.zobrist_keys['black'][row, col]
            else:
                self.zobrist_hash ^= self.zobrist_keys['white'][row, col]
        elif action == 'remove':
            if color == 1:
                self.zobrist_hash ^= self.zobrist_keys['black'][row, col]
            else:
                self.zobrist_hash ^= self.zobrist_keys['white'][row, col]

    def _update_player_hash(self):
        """更新当前玩家的哈希标志"""
        if not self.use_zobrist:
            return

        # 移除当前玩家标志
        self.zobrist_hash ^= self.zobrist_keys['player'][self.current_player - 1]
        # 添加下一个玩家标志
        self.zobrist_hash ^= self.zobrist_keys['player'][2 - self.current_player]

    def is_positional_superko_violation(self) -> bool:
        """
        检查当前棋盘状态是否违反Positional Superko规则

        Returns:
            bool: True表示违反PSK，False表示不违反
        """
        if not self.use_zobrist:
            return False

        return self.zobrist_hash in self.hash_history

    def add_to_history(self):
        """添加当前状态到历史记录"""
        # 保持向后兼容
        self.history.append(self.board.copy())

        # 添加哈希到历史记录（用于PSK检测，仅在启用时）
        if self.use_zobrist:
            self.hash_history.add(self.zobrist_hash)

    # ========== Tromp-Taylor规则支持 ==========

    def is_tromp_taylor_move_legal(self, row: int, col: int, player: int) -> Tuple[bool, str]:
        """
        根据Tromp-Taylor规则检查移动合法性

        Returns:
            Tuple[bool, str]: (是否合法, 原因描述)
        """
        # 1. 基本检查
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            return False, "位置超出棋盘范围"

        if self.board[row, col] != 0:
            return False, "位置已被占据"

        # 2. 模拟移动
        temp_game = self.copy_for_simulation()
        temp_game._simulate_move(row, col, player)

        # 3. 检查Positional Superko
        if temp_game.zobrist_hash in self.hash_history:
            return False, "违反Positional Superko规则"

        return True, "合法移动"

    def copy_for_simulation(self):
        """为模拟移动创建副本（不需要完整的初始化）"""
        temp_game = GoGame(self.board_size, use_zobrist=self.use_zobrist)
        temp_game.board = self.board.copy()
        temp_game.current_player = self.current_player
        temp_game.captured_stones = self.captured_stones.copy()

        # 仅在启用时复制哈希相关状态
        if self.use_zobrist:
            temp_game.zobrist_hash = self.zobrist_hash
            temp_game.hash_history = self.hash_history.copy()
            temp_game.zobrist_keys = self.zobrist_keys
        return temp_game

    def _simulate_move(self, row: int, col: int, player: int):
        """
        模拟移动（不改变原游戏状态）
        遵循Tromp-Taylor四步流程
        """
        # 步骤1: 落子
        self.board[row, col] = player
        self._update_zobrist_hash(row, col, player, 'place')

        # 步骤2: 提取对手无气的棋子
        opponent = 3 - player
        captured_groups = []
        for nr, nc in self.get_neighbors(row, col):
            if self.board[nr, nc] == opponent:
                group = self.get_group(nr, nc)
                if self.get_liberties(group) == 0:
                    captured_groups.append(group)

        # 提子
        for group in captured_groups:
            for r, c in group:
                self.board[r, c] = 0
                self._update_zobrist_hash(r, c, opponent, 'remove')
                self.captured_stones[player] += 1

        # 步骤3: 自清（移除无气的己方棋子）
        my_group = self.get_group(row, col)
        if self.get_liberties(my_group) == 0:
            # 自杀：移除己方棋子
            for r, c in my_group:
                self.board[r, c] = 0
                self._update_zobrist_hash(r, c, player, 'remove')
                self.captured_stones[opponent] += 1

        # 更新玩家标志
        self._update_player_hash()
        self.current_player = 3 - self.current_player