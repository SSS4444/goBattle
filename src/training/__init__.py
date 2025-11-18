"""
训练模块

包含数据集、训练器和自我对弈功能。
"""

from .dataset import GoDataset
from .trainer import Trainer
from .selfplay import SelfPlayGenerator

__all__ = [
    "GoDataset",
    "Trainer",
    "SelfPlayGenerator"
]