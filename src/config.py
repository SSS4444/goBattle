"""
Go AI RL系统配置 (RL专用)

配置AlphaZero强化学习系统的各种参数
支持YAML配置文件覆盖Python默认值
"""

import os
import yaml

# 游戏配置
BOARD_SIZE = 19
KOMI = 7.5

# 模型配置
DEFAULT_MODEL_CONFIG = {
    'board_size': BOARD_SIZE,
    'num_channels': 128,
    'num_residual_blocks': 5,
    'policy_head_channels': 32,
    'value_head_channels': 32,
    'use_dropout': True,
    'dropout_rate': 0.3
}

# MCTS配置
DEFAULT_MCTS_CONFIG = {
    'num_simulations': 800,
    'c_puct': 1.0,
    'temperature': 1.0,
    'temperature_decay': 0.9,
    'add_dirichlet_noise': True,
    'dirichlet_alpha': 0.3,
    'noise_frac': 0.25
}

# 训练配置
DEFAULT_TRAINING_CONFIG = {
    'batch_size': 32,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'momentum': 0.9,
    'num_epochs': 100,
    'early_stopping_patience': 10,
    'save_interval': 5,
    'eval_interval': 10
}

# 自我对弈配置
DEFAULT_SELFPLAY_CONFIG = {
    'num_games': 1000,
    'temperature_threshold': 30,
    'max_moves': BOARD_SIZE * BOARD_SIZE * 2,
    'resign_threshold': -0.9,
    'use_temperature_decay': True
}

# 进化配置
DEFAULT_EVOLUTION_CONFIG = {
    'generations': 100,
    'selfplay_games_per_generation': 50,
    'training_epochs_per_generation': 10,
    'eval_games_per_match': 20,
    'model_improvement_threshold': 0.55,
    'max_models_kept': 5
}

# 缓存配置
DEFAULT_CACHE_CONFIG = {
    'state_cache_size': 10000,
    'eval_cache_size': 10000,
    'enable_cache': True
}

# 设备配置
DEFAULT_DEVICE_CONFIG = {
    'device': 'cpu',  # 自动检测会覆盖这个值
    'use_mixed_precision': False,
    'compile_model': False
}


class Config:
    """配置管理类"""

    def __init__(self, config_dict: dict = None, config_file: str = None):
        """
        初始化配置

        Args:
            config_dict: 直接传入的配置字典
            config_file: YAML配置文件路径
        """
        if config_dict is None:
            config_dict = {}

        # 1. 从YAML文件加载配置（如果存在）
        yaml_config = {}
        if config_file and os.path.exists(config_file):
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    yaml_config = yaml.safe_load(f) or {}
                print(f"✅ 已加载YAML配置文件: {config_file}")
            except Exception as e:
                print(f"⚠️ 加载YAML配置文件失败: {e}")
                print(f"   使用默认配置继续运行")

        # 2. 合并配置：YAML配置覆盖Python默认值，传入字典覆盖YAML
        merged_config = self._merge_configs(yaml_config, config_dict)

        # 3. 自动检测设备
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        DEFAULT_DEVICE_CONFIG['device'] = device

        # 4. 应用合并后的配置
        self.model_config = {**DEFAULT_MODEL_CONFIG, **merged_config.get('model', {})}
        self.mcts_config = {**DEFAULT_MCTS_CONFIG, **merged_config.get('mcts', {})}
        self.training_config = {**DEFAULT_TRAINING_CONFIG, **merged_config.get('training', {})}
        self.selfplay_config = {**DEFAULT_SELFPLAY_CONFIG, **merged_config.get('selfplay', {})}
        self.evolution_config = {**DEFAULT_EVOLUTION_CONFIG, **merged_config.get('evolution', {})}
        self.cache_config = {**DEFAULT_CACHE_CONFIG, **merged_config.get('cache', {})}

        # 处理device配置，确保是字典类型
        device_config = merged_config.get('device', {})
        if isinstance(device_config, str):
            # 如果device_config是字符串，转换为字典
            self.device_config = {**DEFAULT_DEVICE_CONFIG, 'device': device_config}
        elif isinstance(device_config, dict):
            self.device_config = {**DEFAULT_DEVICE_CONFIG, **device_config}
        else:
            self.device_config = DEFAULT_DEVICE_CONFIG.copy()

        # 5. 游戏配置
        self.board_size = merged_config.get('board_size', merged_config.get('game', {}).get('board_size', BOARD_SIZE))
        self.komi = merged_config.get('komi', merged_config.get('game', {}).get('komi', KOMI))

        # 6. 保存配置来源信息
        self._config_file = config_file
        self._yaml_config = yaml_config
        self._user_config = config_dict

    def _merge_configs(self, yaml_config: dict, user_config: dict) -> dict:
        """
        合并配置字典，支持嵌套结构

        Args:
            yaml_config: 从YAML文件加载的配置
            user_config: 用户传入的配置（命令行参数等）

        Returns:
            合并后的配置字典
        """
        # 先复制YAML配置
        merged = {}

        # 深度复制YAML配置
        for key, value in yaml_config.items():
            if isinstance(value, dict):
                merged[key] = value.copy()
            else:
                merged[key] = value

        # 用户配置覆盖YAML配置
        for key, value in user_config.items():
            if isinstance(value, dict) and key in merged and isinstance(merged[key], dict):
                # 如果都是字典，则合并
                merged[key].update(value)
            else:
                merged[key] = value

        return merged

    def get_config_source(self) -> str:
        """获取当前配置的来源信息"""
        sources = []
        if self._config_file and os.path.exists(self._config_file):
            sources.append(f"YAML文件: {self._config_file}")
        if self._user_config:
            sources.append("用户参数")
        if not sources:
            sources.append("Python默认值")
        return " + ".join(sources)

    def get(self, key: str, default=None):
        """获取配置项，支持点号访问嵌套配置"""
        # 支持点号访问
        keys = key.split('.')
        value = None

        try:
            # 首先检查是否是顶级配置
            if len(keys) == 1:
                k = keys[0]
                if hasattr(self, k):
                    value = getattr(self, k)
                elif k == 'training':
                    value = self.training_config
                elif k == 'model':
                    value = self.model_config
                elif k == 'mcts':
                    value = self.mcts_config
                elif k == 'selfplay':
                    value = self.selfplay_config
                elif k == 'evolution':
                    value = self.evolution_config
                elif k == 'cache':
                    value = self.cache_config
                elif k == 'device':
                    value = self.device_config
                else:
                    return default
            else:
                # 嵌套访问，如 'training.learning_rate'
                category = keys[0]
                sub_key = keys[1]

                if category == 'training':
                    value = self.training_config
                elif category == 'model':
                    value = self.model_config
                elif category == 'mcts':
                    value = self.mcts_config
                elif category == 'selfplay':
                    value = self.selfplay_config
                elif category == 'evolution':
                    value = self.evolution_config
                elif category == 'cache':
                    value = self.cache_config
                elif category == 'device':
                    value = self.device_config
                elif hasattr(self, category):
                    value = getattr(self, category)
                else:
                    return default

                # 获取嵌套值
                if isinstance(value, dict):
                    if len(keys) > 2:
                        # 支持更深层次的嵌套
                        for k in keys[1:]:
                            if isinstance(value, dict) and k in value:
                                value = value[k]
                            else:
                                return default
                    else:
                        value = value.get(sub_key, default)
                    return value
                else:
                    return default

            return value if value is not None else default
        except (AttributeError, KeyError, TypeError):
            return default

    def set(self, key: str, value):
        """设置配置项"""
        keys = key.split('.')
        target = self

        for k in keys[:-1]:
            if hasattr(target, k):
                target = getattr(target, k)
            elif isinstance(target, dict):
                if k not in target:
                    target[k] = {}
                target = target[k]

        if isinstance(target, dict):
            target[keys[-1]] = value
        else:
            setattr(target, keys[-1], value)

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'model': self.model_config,
            'mcts': self.mcts_config,
            'training': self.training_config,
            'selfplay': self.selfplay_config,
            'evolution': self.evolution_config,
            'cache': self.cache_config,
            'device': self.device_config,
            'board_size': self.board_size,
            'komi': self.komi
        }


# 默认配置实例
default_config = Config()