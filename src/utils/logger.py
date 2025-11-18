"""
TensorBoard logging utility for AlphaZero training.
Provides standardized logging interface for all training metrics.
"""

import os
import time
from typing import Dict, Any, Optional, Union
import numpy as np
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("警告: TensorBoard 不可用，将使用简化日志记录")


class Logger:
    """
    Centralized logging system for AlphaZero training.
    Supports TensorBoard and fallback text logging.
    """

    def __init__(self, log_dir: str = "logs", experiment_name: Optional[str] = None):
        """
        Initialize logger.

        Args:
            log_dir: Base directory for logs
            experiment_name: Name of the experiment (uses timestamp if None)
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name or time.strftime("%Y%m%d_%H%M%S")
        self.full_log_dir = os.path.join(log_dir, self.experiment_name)

        # Create log directory
        os.makedirs(self.full_log_dir, exist_ok=True)

        # Initialize TensorBoard writer if available
        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(self.full_log_dir)
            print(f"TensorBoard 日志目录: {self.full_log_dir}")
            print(f"启动 TensorBoard: tensorboard --logdir={log_dir}")
        else:
            self.writer = None
            self.log_file = os.path.join(self.full_log_dir, "training.log")
            print(f"使用文本日志: {self.log_file}")

        # Step counters
        self.step_counters = {
            'batch': 0,
            'epoch': 0,
            'game': 0,
            'evaluation': 0
        }

    def log_scalar(self, tag: str, value: Union[float, int], step: Optional[int] = None,
                   step_type: str = 'batch'):
        """
        Log a scalar value.

        Args:
            tag: Metric name (e.g., 'Loss/Total_Loss')
            value: Scalar value to log
            step: Step number (uses internal counter if None)
            step_type: Type of step ('batch', 'epoch', 'game', 'evaluation')
        """
        if step is None:
            step = self.step_counters[step_type]

        if self.writer:
            self.writer.add_scalar(tag, value, step)
        else:
            self._log_text(f"{tag}: {value} (step: {step})")

    def log_scalars(self, tag_dict: Dict[str, Union[float, int]],
                    step: Optional[int] = None, step_type: str = 'batch'):
        """
        Log multiple scalar values at once.

        Args:
            tag_dict: Dictionary of {tag: value} pairs
            step: Step number (uses internal counter if None)
            step_type: Type of step
        """
        for tag, value in tag_dict.items():
            self.log_scalar(tag, value, step, step_type)

    def log_histogram(self, tag: str, values: Union[np.ndarray, torch.Tensor, list],
                      step: Optional[int] = None, step_type: str = 'batch'):
        """
        Log a histogram of values.

        Args:
            tag: Metric name
            values: Array/tensor of values
            step: Step number
            step_type: Type of step
        """
        if step is None:
            step = self.step_counters[step_type]

        # Convert to numpy array
        if isinstance(values, torch.Tensor):
            values = values.cpu().numpy()
        elif isinstance(values, list):
            values = np.array(values)

        if self.writer:
            self.writer.add_histogram(tag, values, step)
        else:
            self._log_text(f"{tag}: mean={values.mean():.4f}, std={values.std():.4f} (step: {step})")

    def log_text(self, tag: str, text: str, step: Optional[int] = None,
                 step_type: str = 'batch'):
        """
        Log text information.

        Args:
            tag: Text category
            text: Text to log
            step: Step number
            step_type: Type of step
        """
        if step is None:
            step = self.step_counters[step_type]

        if self.writer:
            self.writer.add_text(tag, text, step)
        else:
            self._log_text(f"{tag}: {text} (step: {step})")

    def log_hyperparameters(self, hparams: Dict[str, Any], metrics: Optional[Dict[str, float]] = None):
        """
        Log hyperparameters and their corresponding metrics.

        Args:
            hparams: Dictionary of hyperparameters
            metrics: Dictionary of metrics for these hyperparameters
        """
        if self.writer:
            if metrics is None:
                metrics = {}
            self.writer.add_hparams(hparams, metrics)
        else:
            self._log_text(f"Hyperparameters: {hparams}")
            if metrics:
                self._log_text(f"Metrics: {metrics}")

    def log_model_graph(self, model: torch.nn.Module, input_tensor: torch.Tensor):
        """
        Log model graph structure.

        Args:
            model: PyTorch model
            input_tensor: Example input tensor
        """
        if self.writer:
            try:
                self.writer.add_graph(model, input_tensor)
            except Exception as e:
                print(f"警告: 无法记录模型图: {e}")

    def log_training_config(self, config: Dict[str, Any]):
        """Log complete training configuration."""
        config_text = "\n".join([f"{k}: {v}" for k, v in config.items()])
        self.log_text("Training/Config", config_text, step=0, step_type='epoch')

    def increment_step(self, step_type: str = 'batch'):
        """Increment step counter for given type."""
        self.step_counters[step_type] += 1

    def set_step(self, step: int, step_type: str = 'batch'):
        """Set step counter for given type."""
        self.step_counters[step_type] = step

    def get_step(self, step_type: str = 'batch') -> int:
        """Get current step for given type."""
        return self.step_counters[step_type]

    def _log_text(self, message: str):
        """Fallback text logging when TensorBoard is not available."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"

        # Print to console
        print(log_message)

        # Write to file
        if hasattr(self, 'log_file'):
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_message + '\n')

    def close(self):
        """Close logger and flush any remaining data."""
        if self.writer:
            self.writer.close()
            print(f"日志已保存到: {self.full_log_dir}")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


# Convenience functions for common logging patterns

def log_training_metrics(logger: Logger, metrics: Dict[str, float], step: int, step_type: str = 'batch'):
    """
    Log standard training metrics.

    Args:
        logger: Logger instance
        metrics: Dictionary of metrics
        step: Step number
        step_type: Type of step
    """
    # Loss metrics
    if 'total_loss' in metrics:
        logger.log_scalar('Loss/Total_Loss', metrics['total_loss'], step, step_type)
    if 'policy_loss' in metrics:
        logger.log_scalar('Loss/Policy_Loss', metrics['policy_loss'], step, step_type)
    if 'value_loss' in metrics:
        logger.log_scalar('Loss/Value_Loss', metrics['value_loss'], step, step_type)

    # Performance metrics
    if 'accuracy' in metrics:
        logger.log_scalar('Performance/Accuracy', metrics['accuracy'], step, step_type)
    if 'win_rate' in metrics:
        logger.log_scalar('Performance/Win_Rate', metrics['win_rate'], step, step_type)


def log_mcts_metrics(logger: Logger, metrics: Dict[str, float], step: int, step_type: str = 'game'):
    """
    Log MCTS-specific metrics.

    Args:
        logger: Logger instance
        metrics: Dictionary of MCTS metrics
        step: Step number
        step_type: Type of step
    """
    if 'max_depth' in metrics:
        logger.log_scalar('Data/MCTS_Max_Depth', metrics['max_depth'], step, step_type)
    if 'policy_entropy' in metrics:
        logger.log_scalar('Data/MCTS_Policy_Entropy', metrics['policy_entropy'], step, step_type)
    if 'num_simulations' in metrics:
        logger.log_scalar('Data/MCTS_Simulations', metrics['num_simulations'], step, step_type)
    if 'visit_counts' in metrics:
        logger.log_histogram('Data/MCTS_Visit_Counts', metrics['visit_counts'], step, step_type)


def log_evaluation_metrics(logger: Logger, metrics: Dict[str, float], step: int, step_type: str = 'evaluation'):
    """
    Log evaluation metrics.

    Args:
        logger: Logger instance
        metrics: Dictionary of evaluation metrics
        step: Step number
        step_type: Type of step
    """
    if 'win_rate_vs_gatekeeper' in metrics:
        logger.log_scalar('Performance/Win_Rate_vs_Gatekeeper', metrics['win_rate_vs_gatekeeper'], step, step_type)
    if 'value_accuracy' in metrics:
        logger.log_scalar('Performance/Value_Accuracy', metrics['value_accuracy'], step, step_type)
    if 'elo_rating' in metrics:
        logger.log_scalar('Performance/Elo_Rating', metrics['elo_rating'], step, step_type)


def log_hyperparameters(logger: Logger, config: Dict[str, Any]):
    """
    Log hyperparameters in a standardized format.

    Args:
        logger: Logger instance
        config: Configuration dictionary
    """
    hparams = {}

    # Learning rate
    if 'learning_rate' in config:
        hparams['Hyperparam/Learning_Rate'] = config['learning_rate']

    # MCTS parameters
    if 'mcts_simulations' in config:
        hparams['Hyperparam/MCTS_Simulations'] = config['mcts_simulations']
    if 'c_puct' in config:
        hparams['Hyperparam/C_PUCT'] = config['c_puct']
    if 'temperature_threshold' in config:
        hparams['Hyperparam/Temperature_Threshold'] = config['temperature_threshold']

    # Training parameters
    if 'batch_size' in config:
        hparams['Hyperparam/Batch_Size'] = config['batch_size']
    if 'epochs' in config:
        hparams['Hyperparam/Epochs'] = config['epochs']

    # Log all hyperparameters
    logger.log_hyperparameters(hparams)