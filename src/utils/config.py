"""
配置管理模块

包含goBattle项目的所有配置参数。
"""

import os
from typing import Dict, Any


class Config:
    """配置管理类"""

    def __init__(self):
        # 棋盘设置
        self.board_size = 19  # 棋盘大小 (9, 13, 或 19)

        # 围棋规则配置（Tromp-Taylor）
        self.rules_config = {
            'rule_set': 'tromp_taylor',
            'superko_type': 'positional',
            'default_komi': 7.5,
            'allow_suicide': True,
            'scoring_method': 'area',
        }

        # 性能优化配置
        self.performance_config = {
            'use_zobrist_hashing': True,  # 启用Zobrist哈希
            'use_incremental_liberties': True,  # 增量气数更新
            'cache_group_info': True,  # 缓存群组信息
            'max_game_length': 1000,  # 最大游戏长度
        }

        # 模型架构参数
        self.model_config = {
            'num_channels': 128,  # 卷积通道数
            'num_residual_blocks': 5,  # 残差块数量（增加可提升性能但训练更慢）
        }

        # 训练参数
        self.train_config = {
            'num_games': 100,  # 生成的训练游戏数量
            'num_epochs': 20,  # 训练轮数
            'batch_size': 32,  # 批次大小
            'learning_rate': 0.001,  # 学习率
            'use_gpu': True,  # 是否使用GPU（如果可用）
        }

        # 自我对弈参数
        self.selfplay_config = {
            'temperature': 1.0,  # 温度参数（控制探索程度，越大越随机）
            'num_games': 100,  # 自我对弈局数
        }

        # AlphaZero参数
        self.mcts_simulations = 800  # MCTS模拟次数
        self.c_puct = 1.0  # PUCT探索常数
        self.dirichlet_alpha = 0.3  # Dirichlet噪声参数
        self.dirichlet_frac = 0.25  # Dirichlet噪声比例
        self.temperature_threshold = 30  # 温度阈值（前N步使用高温）
        self.replay_buffer_size = 100000  # 重放缓冲区大小
        self.num_games_per_epoch = 1  # 每轮自对弈局数
        self.checkpoint_freq = 10  # 检查点频率（轮数）

        # AlphaZero评估参数
        self.num_evaluation_games = 100  # 评估对局数
        self.evaluation_interval = 50  # 评估间隔（轮数）
        self.win_threshold = 0.55  # 胜率阈值（55%）
        self.early_stopping_patience = 10  # 早停耐心

        # AlphaZero损失权重
        self.policy_weight = 1.0  # 策略损失权重
        self.value_weight = 1.0  # 价值损失权重
        self.reg_weight = 1e-4  # L2正则化权重

        # GUI设置
        self.gui_config = {
            'cell_size': 30,  # 每个格子的像素大小
            'move_delay': 500,  # 自动落子延迟（毫秒）
            'show_probabilities': False,  # 是否显示落子概率
        }

        # 对弈设置
        self.battle_config = {
            'num_games': 5,  # 对弈局数
            'max_moves': 400,  # 单局最大手数
        }

        # 文件路径
        self.paths = {
            'models_dir': 'models',
            'logs_dir': 'logs',
            'default_model': 'models/model1.pth',
            'default_onnx': 'models/model1.onnx',
        }

        # 版本管理配置
        self.version_config = {
            'enable_versioning': True,  # 默认启用，使用简化版本管理
            'keep_all_checkpoints': True,  # 保留所有检查点
            'max_checkpoint_versions': 50,  # 最大检查点版本数
            'auto_backup_best': True,  # 自动备份最佳模型
            'metadata_format': 'json',  # 元数据格式
            'session_id_format': 'timestamp',  # 会话ID格式
            'auto_cleanup_days': 365,  # 自动清理超过多少天的模型（0=不清理）
        }

    def get_model_path(self, model_name: str = None) -> str:
        """获取模型路径"""
        if model_name:
            return os.path.join(self.paths['models_dir'], model_name)
        return self.paths['default_model']

    def get_onnx_path(self, onnx_name: str = None) -> str:
        """获取ONNX模型路径"""
        if onnx_name:
            return os.path.join(self.paths['models_dir'], onnx_name)
        return self.paths['default_onnx']

    def get(self, key: str, default=None):
        """
        获取配置参数（支持点号访问嵌套配置）

        Args:
            key: 参数键名，支持点号分隔（如 'train_config.learning_rate'）
            default: 默认值

        Returns:
            参数值，如果不存在则返回默认值
        """
        if '.' in key:
            # 处理嵌套配置
            parts = key.split('.')
            current = self
            for part in parts:
                if hasattr(current, part):
                    current = getattr(current, part)
                else:
                    return default
            return current
        else:
            # 直接属性访问
            return getattr(self, key, default)

    def get_versioned_model_path(self, session_id: str, model_filename: str) -> str:
        """获取版本化模型路径"""
        return os.path.join(self.paths['models_dir'], session_id, model_filename)

    def get_session_dir(self, session_id: str) -> str:
        """获取训练会话目录"""
        return os.path.join(self.paths['models_dir'], session_id)

    def ensure_directories(self):
        """确保必要的目录存在"""
        for dir_key in ['models_dir', 'logs_dir']:
            dir_path = self.paths[dir_key]
            os.makedirs(dir_path, exist_ok=True)

    def enable_versioning(self):
        """启用版本管理"""
        self.version_config['enable_versioning'] = True
        self.ensure_directories()

    def disable_versioning(self):
        """禁用版本管理"""
        self.version_config['enable_versioning'] = False

    def _estimate_model_memory(self) -> int:
        """
        估算模型内存需求（字节）

        Returns:
            int: 估算的内存需求（字节）
        """
        # 基于模型参数的粗略估算
        board_area = self.board_size ** 2
        channels = self.model_config['num_channels']
        residual_blocks = self.model_config['num_residual_blocks']

        # 输入张量: 3 * board_area * 4 bytes (float32)
        input_memory = 3 * board_area * 4

        # 第一层卷积: input_channels * output_channels * kernel_size * 4 bytes
        conv1_params = 3 * channels * 9 * 4
        conv1_activations = channels * board_area * 4

        # 残差块参数和激活 (每个残差块2个卷积层)
        residual_params = residual_blocks * 2 * channels * channels * 9 * 4
        residual_activations = residual_blocks * 2 * channels * board_area * 4

        # 策略头: conv1x1 + fc
        policy_params = channels * 2 * 1 * 4 + board_area * 2 * 4
        policy_activations = board_area * 4

        # 价值头: conv1x1 + fc layers
        value_params = channels * 1 * 1 * 4 + board_area * channels * 4 + channels * 256 * 4 + 256 * 1 * 4
        value_activations = board_area * 4 + 256 * 4 + 1 * 4

        # 总参数内存 (训练时需要梯度，所以x2)
        param_memory = (conv1_params + residual_params + policy_params + value_params) * 2

        # 总激活内存 (forward pass)
        activation_memory = input_memory + conv1_activations + residual_activations + policy_activations + value_activations

        # 训练时的额外内存 (梯度 + optimizer states)
        training_overhead = param_memory * 3  # 梯度 + Adam optimizer states

        total_memory = param_memory + activation_memory + training_overhead

        return int(total_memory * 1.5)  # 50%缓冲

    def validate(self) -> bool:
        """验证配置的有效性"""
        import torch

        all_valid = True

        # 验证棋盘大小
        if self.board_size not in [9, 13, 19]:
            print(f"错误: 无效的棋盘大小 {self.board_size}，应为 9, 13, 或 19")
            all_valid = False

        # 验证规则配置（Tromp-Taylor）
        if self.rules_config['default_komi'] < 0:
            print("错误: default_komi 必须为非负数")
            all_valid = False

        # 验证性能配置
        if self.performance_config['max_game_length'] <= 0:
            print("错误: max_game_length 必须为正数")
            all_valid = False

        if self.performance_config['max_game_length'] > 2000:
            print(f"警告: max_game_length {self.performance_config['max_game_length']} 过大，可能导致内存问题")

        # 验证模型配置
        if self.model_config['num_channels'] <= 0:
            print("错误: num_channels 必须为正数")
            all_valid = False

        if self.model_config['num_channels'] > 512:
            print(f"警告: num_channels {self.model_config['num_channels']} 过大，可能导致GPU内存不足")

        if self.model_config['num_residual_blocks'] <= 0:
            print("错误: num_residual_blocks 必须为正数")
            all_valid = False

        if self.model_config['num_residual_blocks'] > 20:
            print(f"警告: num_residual_blocks {self.model_config['num_residual_blocks']} 过大，训练会很慢")

        # 验证训练配置
        if self.train_config['batch_size'] <= 0:
            print("错误: batch_size 必须为正数")
            all_valid = False

        if self.train_config['batch_size'] > 256:
            print(f"警告: batch_size {self.train_config['batch_size']} 过大，可能导致内存不足")

        if self.train_config['learning_rate'] <= 0:
            print("错误: learning_rate 必须为正数")
            all_valid = False

        if self.train_config['learning_rate'] > 1.0:
            print(f"警告: learning_rate {self.train_config['learning_rate']} 过大，可能导致训练不稳定")

        # 验证游戏数量
        if self.train_config.get('num_games', 0) <= 0:
            print("错误: num_games 必须为正数")
            all_valid = False

        if self.train_config.get('num_games', 0) > 10000:
            print(f"警告: num_games {self.train_config['num_games']} 过大，生成数据可能很慢")

        # 验证GPU配置与系统兼容性
        if self.train_config['use_gpu'] and not torch.cuda.is_available():
            print("警告: 配置使用GPU但系统不支持CUDA，将回退到CPU")
            self.train_config['use_gpu'] = False

        # 估算模型内存需求
        model_memory_estimate = self._estimate_model_memory()
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            if model_memory_estimate > gpu_memory * 0.7:  # 预留30%空间
                print(f"警告: 模型可能需要 {model_memory_estimate/1024**3:.1f}GB GPU内存，"
                      f"但GPU只有 {gpu_memory/1024**3:.1f}GB")

        # 验证自我对弈配置
        if self.selfplay_config['temperature'] <= 0:
            print("错误: temperature 必须为正数")
            all_valid = False

        if self.selfplay_config['num_games'] > 5000:
            print(f"警告: 自我对弈局数 {self.selfplay_config['num_games']} 过多，可能很耗时")

        # 验证GUI配置
        if self.gui_config['cell_size'] <= 10:
            print("警告: cell_size 过小，显示效果可能不好")

        if self.gui_config['move_delay'] < 0:
            print("错误: move_delay 不能为负数")
            all_valid = False

        # 验证对弈配置
        if self.battle_config['num_games'] <= 0:
            print("错误: battle_config.num_games 必须为正数")
            all_valid = False

        if self.battle_config['max_moves'] <= 0:
            print("错误: battle_config.max_moves 必须为正数")
            all_valid = False

        return all_valid

    def update(self, config_dict: Dict[str, Any]):
        """更新配置"""
        for key, value in config_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"Warning: Unknown config key: {key}")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'board_size': self.board_size,
            'rules_config': self.rules_config,
            'performance_config': self.performance_config,
            'model_config': self.model_config,
            'train_config': self.train_config,
            'selfplay_config': self.selfplay_config,
            'gui_config': self.gui_config,
            'battle_config': self.battle_config,
            'paths': self.paths,
            'version_config': self.version_config,
        }

    def __str__(self) -> str:
        """配置的字符串表示"""
        version_status = "🆕 ENABLED" if self.version_config['enable_versioning'] else "DISABLED"
        return f"""GoBattle Configuration:
Board Size: {self.board_size}
Rules: {self.rules_config['rule_set']}, Komi: {self.rules_config['default_komi']}, Superko: {self.rules_config['superko_type']}
Performance: Zobrist={self.performance_config['use_zobrist_hashing']}, Incremental={self.performance_config['use_incremental_liberties']}
Model: {self.model_config['num_channels']} channels, {self.model_config['num_residual_blocks']} residual blocks
Training: {self.train_config['batch_size']} batch size, {self.train_config['learning_rate']} learning rate
Self-play: {self.selfplay_config['num_games']} games, temperature {self.selfplay_config['temperature']}
GUI: {self.gui_config['cell_size']}px cells, {self.gui_config['move_delay']}ms delay
Battle: {self.battle_config['num_games']} games, max {self.battle_config['max_moves']} moves
Version Management: {version_status}
Paths: {self.paths}"""


# 默认配置实例
default_config = Config()