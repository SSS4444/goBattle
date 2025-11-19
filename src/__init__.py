# 核心游戏组件
from .go_engine import GoEngine
from .go_model import GoModel

# AlphaZero强化学习系统
from .evolution_manager import EvolutionManager
from .evolution_controller import AlphaZeroEvolutionLoop
from .arena import ArenaEvaluator
from .mcts_selfplay import MCTSSelfPlay
from .train_rl import RLTrainer
from .neural_evaluator import OpenSpielNeuralEvaluator

# 训练工具
from .training_utils import (
    TrainingDataManager, ModelCheckpoint, TrainingMonitor, EarlyStopping
)

# 评估
from .evaluation import (
    ModelEvaluator
)

# OpenSpiel桥接模块
from .openspiel_bridge import (
    state_to_tensor_via_string,
    map_policy_to_openspiel,
    openspiel_action_to_board_coords,
    board_coords_to_openspiel_action,
    create_openspiel_go_game
)

__version__ = "1.0.0"
__author__ = "Go AI Team"

# --- 便捷导入别名 (仅保留已导入的类) ---
Engine = GoEngine
Model = GoModel
Evolution = EvolutionManager
EvolutionLoop = AlphaZeroEvolutionLoop
Arena = ArenaEvaluator
SelfPlay = MCTSSelfPlay
Trainer = RLTrainer
DataMgr = TrainingDataManager
Checkpoint = ModelCheckpoint
Monitor = TrainingMonitor
Evaluator = ModelEvaluator

# --- 完整导出列表 (仅包含已导入的类、函数和别名) ---
__all__ = [
    # 核心组件
    'GoEngine', 'Engine',
    'GoModel', 'Model',

    # 强化学习系统
    'EvolutionManager', 'Evolution',
    'AlphaZeroEvolutionLoop', 'EvolutionLoop',
    'ArenaEvaluator', 'Arena',
    'MCTSSelfPlay', 'SelfPlay',
    'RLTrainer', 'Trainer',
    'OpenSpielNeuralEvaluator',

    # 训练工具
    'TrainingDataManager', 'DataMgr',
    'ModelCheckpoint', 'Checkpoint',
    'TrainingMonitor', 'Monitor',
    'EarlyStopping',

    # 评估
    'ModelEvaluator', 'Evaluator',

    # OpenSpiel桥接模块 (函数名)
    'state_to_tensor_via_string', 'map_policy_to_openspiel',
    'openspiel_action_to_board_coords', 'board_coords_to_openspiel_action',
    'create_openspiel_go_game',

    # 版本信息
    '__version__', '__author__'
]