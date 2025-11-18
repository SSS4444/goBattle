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
            'enable_versioning': False,  # 默认关闭，保持向后兼容
            'keep_all_checkpoints': True,  # 保留所有检查点
            'max_checkpoint_versions': 50,  # 最大检查点版本数
            'auto_backup_best': True,  # 自动备份最佳模型
            'symlink_to_latest': True,  # 创建最新模型的符号链接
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

    def get_versioned_model_path(self, session_id: str, model_filename: str) -> str:
        """获取版本化模型路径"""
        return os.path.join(self.paths['models_dir'], session_id, model_filename)

    def get_latest_model_path(self, model_filename: str) -> str:
        """获取最新模型路径（符号链接）"""
        return os.path.join(self.paths['models_dir'], 'latest', model_filename)

    def get_session_dir(self, session_id: str) -> str:
        """获取训练会话目录"""
        return os.path.join(self.paths['models_dir'], session_id)

    def get_latest_dir(self) -> str:
        """获取最新模型目录"""
        return os.path.join(self.paths['models_dir'], 'latest')

    def ensure_directories(self):
        """确保必要的目录存在"""
        for dir_key in ['models_dir', 'logs_dir']:
            dir_path = self.paths[dir_key]
            os.makedirs(dir_path, exist_ok=True)

        # 如果启用了版本管理，确保相关目录存在
        if self.version_config['enable_versioning']:
            latest_dir = self.get_latest_dir()
            os.makedirs(latest_dir, exist_ok=True)

    def enable_versioning(self):
        """启用版本管理"""
        self.version_config['enable_versioning'] = True
        self.ensure_directories()

    def disable_versioning(self):
        """禁用版本管理"""
        self.version_config['enable_versioning'] = False

    def validate(self) -> bool:
        """验证配置的有效性"""
        # 验证棋盘大小
        if self.board_size not in [9, 13, 19]:
            print(f"Warning: Invalid board size {self.board_size}, should be 9, 13, or 19")
            return False

        # 验证规则配置（Tromp-Taylor）
        if self.rules_config['default_komi'] < 0:
            print("Error: default_komi must be non-negative")
            return False

        # 验证性能配置
        if self.performance_config['max_game_length'] <= 0:
            print("Error: max_game_length must be positive")
            return False

        # 验证模型配置
        if self.model_config['num_channels'] <= 0:
            print("Error: num_channels must be positive")
            return False

        if self.model_config['num_residual_blocks'] <= 0:
            print("Error: num_residual_blocks must be positive")
            return False

        # 验证训练配置
        if self.train_config['batch_size'] <= 0:
            print("Error: batch_size must be positive")
            return False

        if self.train_config['learning_rate'] <= 0:
            print("Error: learning_rate must be positive")
            return False

        return True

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