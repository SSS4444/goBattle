"""
Abstract base class for training strategies.
Implements the strategy pattern for different training approaches.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import torch


class TrainingStrategy(ABC):
    """
    Abstract base class defining the interface for training strategies.

    This implements the strategy pattern to allow different training approaches
    (random data, self-play, AlphaZero, etc.) to be used interchangeably.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device, config: Any):
        """
        Initialize the training strategy.

        Args:
            model: The neural network model to train
            device: Device to run training on (CPU/GPU)
            config: Configuration object with training parameters
        """
        self.model = model
        self.device = device
        self.config = config
        self.current_epoch = 0

    @abstractmethod
    def train_epoch(self, optimizer: torch.optim.Optimizer,
                   loss_fn: torch.nn.Module) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            optimizer: Optimizer for model parameters
            loss_fn: Loss function to use

        Returns:
            Dictionary of training metrics (losses, accuracy, etc.)
        """
        pass

    @abstractmethod
    def collect_data(self, num_games: int) -> Any:
        """
        Collect training data (games, positions, etc.).

        Args:
            num_games: Number of games/positions to collect

        Returns:
            Collected data in format expected by training loop
        """
        pass

    @abstractmethod
    def get_dataset(self) -> torch.utils.data.Dataset:
        """
        Get the dataset for this strategy.

        Returns:
            PyTorch dataset for training
        """
        pass

    def set_epoch(self, epoch: int):
        """Set the current epoch number."""
        self.current_epoch = epoch

    def on_training_start(self):
        """Called at the beginning of training."""
        pass

    def on_training_end(self):
        """Called at the end of training."""
        pass

    def on_epoch_start(self):
        """Called at the beginning of each epoch."""
        pass

    def on_epoch_end(self):
        """Called at the end of each epoch."""
        pass

    def get_state_dict(self) -> Dict[str, Any]:
        """Get state dictionary for checkpointing."""
        return {
            'current_epoch': self.current_epoch,
            'strategy_name': self.__class__.__name__
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Load state from checkpoint."""
        self.current_epoch = state_dict.get('current_epoch', 0)