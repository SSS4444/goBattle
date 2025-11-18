# teain_alphazero_parallel.py
"""
Parallel AlphaZero training script with GPU optimization.
Uses 32-64 parallel MCTS simulations with batched neural network inference.
"""

import argparse
import os
import sys
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple, Set

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


import numpy as np # <-- 修复：导入 NumPy

# Local imports
from src.utils.config import Config, default_config
from src.model.network import GoModel
from src.model.utils import create_model, save_model, load_model, export_to_onnx
from src.model.batched_inference import BatchedNeuralNetwork, OptimizedBatchedNeuralNetwork
from src.training.parallel_alphazero import ParallelAlphaZeroStrategy
from src.training.trainer import Trainer
from src.utils.logger import Logger, log_hyperparameters


def setup_logging(log_dir: str, experiment_name: str):
    """Setup comprehensive logging for parallel training."""
    # Create log directory
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, f'{experiment_name}.log')),
            logging.StreamHandler(sys.stdout)
        ]
    )

    # Set specific loggers
    logging.getLogger('src.mcts.parallel_mcts').setLevel(logging.DEBUG)
    logging.getLogger('src.model.batched_inference').setLevel(logging.DEBUG)
    logging.getLogger('src.training.parallel_alphazero').setLevel(logging.INFO)


def create_parallel_alphazero_config(base_config: Config, args) -> Dict[str, Any]:
    """Create configuration for parallel AlphaZero training."""
    config = {
        # Board and game settings
        'board_size': args.board_size or base_config.board_size,

        # Parallel MCTS settings (32-64 simulations)
        'num_parallel': args.parallel_simulations or 48,  # Default 48
        'batch_size': args.batch_size or 48,  # Match parallel count
        'mcts_simulations': args.mcts_simulations or 800,
        'c_puct': args.c_puct or 1.0,
        'temperature': 1.0,
        'temperature_threshold': args.temperature_threshold or 30,
        'dirichlet_alpha': args.dirichlet_alpha or 0.3,
        'dirichlet_frac': args.dirichlet_frac or 0.25,

        # Training settings
        'num_games': args.num_games or 50,
        'replay_buffer_size': args.replay_buffer_size or 100000,
        'learning_rate': args.learning_rate or 0.001,
        'reg_weight': args.reg_weight or 1e-4,
        'num_epochs': args.epochs or 100,
        'batch_size': args.batch_size or 48,

        # Evaluation settings
        'evaluation_interval': args.evaluation_interval or 50,
        'num_evaluation_games': args.num_evaluation_games or 100,
        'win_threshold': args.win_threshold or 0.55,
        'early_stopping_patience': args.early_stopping_patience or 10,

        # GPU optimization settings
        'use_mixed_precision': not args.no_mixed_precision,
        'memory_efficient': args.memory_efficient,
        'max_gpu_memory_gb': args.max_gpu_memory or 8.0,

        # Performance monitoring
        'log_performance_stats': True,
        'save_checkpoints': True,
        'checkpoint_interval': args.checkpoint_interval or 10
    }

    return config


def train_parallel_alphazero(config: Dict[str, Any], model: torch.nn.Module,
                           device: torch.device, session_id: str, resume_path: str = None):
    """
    Train AlphaZero with parallel MCTS and GPU optimization.

    Args:
        config: Training configuration
        model: Neural network model
        device: Device to run on
        session_id: Unique session identifier
        resume_path: Path to checkpoint for resuming
    """
    logging.info("Starting parallel AlphaZero training with GPU optimization")
    logging.info(f"Configuration: {config['num_parallel']} parallel simulations, "
                f"batch_size={config['batch_size']}, mixed_precision={config['use_mixed_precision']}")

    # Create logger for TensorBoard
    logger = Logger(
        log_dir="logs/parallel_alphazero",
        experiment_name=f"parallel_alphazero_{session_id}"
    )

    # Create parallel AlphaZero strategy
    strategy = ParallelAlphaZeroStrategy(model, device, config)

    # Create trainer with parallel configuration
    training_config = {
        'training_mode': 'parallel_alphazero',
        'num_epochs': config['num_epochs'],
        'batch_size': config['batch_size'],
        'learning_rate': config['learning_rate'],
        'use_gpu': str(device).startswith('cuda'),
        'mixed_precision': config['use_mixed_precision'],
        'gradient_clipping': 1.0,
        'policy_weight': 1.0,
        'value_weight': 1.0,
        'reg_weight': config['reg_weight'],
        'loss_type': 'alphazero'
    }

    trainer = Trainer(model, training_config, session_id)

    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['reg_weight']
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config['num_epochs'] // 3,
        gamma=0.1
    )

    # Setup checkpoint directory
    checkpoint_dir = Path("models") / f"parallel_alphazero_{session_id}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Training variables
    best_win_rate = 0.0
    best_model_path = None
    patience_counter = 0
    evaluation_history = []

    # Log hyperparameters
    log_hyperparameters(logger, config)

    # Training loop
    strategy.on_training_start()

    try:
        for epoch in range(config['num_epochs']):
            logging.info(f"\n=== Epoch {epoch + 1}/{config['num_epochs']} ===")
            epoch_start = time.time()

            # Data collection phase
            logging.info("Collecting training data...")
            data_start = time.time()

            # Generate games with parallel processing
            training_data = strategy.generate_training_data(config['num_games'])

            data_time = time.time() - data_start
            logging.info(f"Data collection completed in {data_time:.1f}s, "
                        f"{len(training_data)} positions generated")

            # Training phase
            logging.info("Training neural network...")
            train_start = time.time()

            # Create dataset and dataloader
            dataset = AlphaZeroDataset(training_data)
            dataloader = DataLoader(
                dataset,
                batch_size=config['batch_size'],
                shuffle=True,
                num_workers=2,
                pin_memory=True
            )

            # Train for one epoch
            epoch_metrics = trainer.train_epoch(dataloader, optimizer)

            train_time = time.time() - train_start
            logging.info(f"Training completed in {train_time:.1f}s")

            # Log training metrics
            logger.log_scalars({
                'Loss/Total_Loss': epoch_metrics['total_loss'],
                'Loss/Policy_Loss': epoch_metrics['policy_loss'],
                'Loss/Value_Loss': epoch_metrics['value_loss'],
                'Training/Data_Collection_Time': data_time,
                'Training/Training_Time': train_time,
                'Training/Learning_Rate': scheduler.get_last_lr()[0]
            }, step=epoch, step_type='epoch')

            # Evaluation phase
            if (epoch + 1) % config['evaluation_interval'] == 0:
                logging.info("Evaluating model performance...")
                eval_start = time.time()

                # Evaluate against random player
                evaluation_results = strategy.evaluate_against_random(config['num_evaluation_games'])
                win_rate = evaluation_results['win_rate']

                # Get performance metrics
                perf_metrics = strategy.get_performance_metrics()

                eval_time = time.time() - eval_start

                # Log evaluation results
                logger.log_scalars({
                    'Evaluation/Win_Rate_vs_Random': win_rate,
                    'Evaluation/Wins': evaluation_results['wins'],
                    'Evaluation/Losses': evaluation_results['losses'],
                    'Evaluation/Time': eval_time,
                    'Performance/GPU_Utilization': perf_metrics['mcts_performance'].get('gpu_utilization', 0),
                    'Performance/Average_Batch_Size': perf_metrics['neural_network_performance'].get('average_batch_size', 0),
                    'Performance/Games_Per_Second': perf_metrics.get('games_per_second', 0)
                }, step=epoch, step_type='evaluation')

                logging.info(f"Evaluation completed in {eval_time:.1f}s - "
                           f"Win rate vs random: {win_rate:.1%}")

                # Check for best model
                if win_rate > best_win_rate:
                    best_win_rate = win_rate
                    best_model_path = checkpoint_dir / f"best_model_epoch_{epoch + 1}.pth"

                    save_model(model, str(best_model_path), {
                        'epoch': epoch + 1,
                        'win_rate': win_rate,
                        'config': config,
                        'strategy_state': strategy.get_state_dict()
                    })

                    logging.info(f"New best model saved with {win_rate:.1%} win rate")
                    patience_counter = 0
                else:
                    patience_counter += 1

                # Early stopping check
                if patience_counter >= config['early_stopping_patience']:
                    logging.info(f"Early stopping triggered after {epoch + 1} epochs")
                    break

                evaluation_history.append({
                    'epoch': epoch + 1,
                    'win_rate': win_rate,
                    'best_win_rate': best_win_rate
                })

            # Save checkpoint
            if (epoch + 1) % config['checkpoint_interval'] == 0:
                checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pth"

                save_model(model, str(checkpoint_path), {
                    'epoch': epoch + 1,
                    'config': config,
                    'strategy_state': strategy.get_state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict(),
                    'evaluation_history': evaluation_history
                })

                logging.info(f"Checkpoint saved: {checkpoint_path}")

            # Update learning rate
            scheduler.step()

            # Log epoch completion
            epoch_time = time.time() - epoch_start
            logging.info(f"Epoch {epoch + 1} completed in {epoch_time:.1f}s")

    except KeyboardInterrupt:
        logging.info("Training interrupted by user")

    except Exception as e:
        logging.error(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise

    finally:
        # Cleanup
        strategy.on_training_end()

    # Save final model
    final_model_path = checkpoint_dir / f"final_model_{session_id}.pth"
    save_model(model, str(final_model_path), {
        'final_epoch': epoch + 1,
        'best_win_rate': best_win_rate,
        'config': config,
        'strategy_state': strategy.get_state_dict(),
        'evaluation_history': evaluation_history
    })

    # Export to ONNX
    final_onnx_path = checkpoint_dir / f"final_model_{session_id}.onnx"
    export_to_onnx(model, str(final_onnx_path), config['board_size'])

    # Save evaluation history
    import json
    eval_history_path = checkpoint_dir / f"evaluation_history_{session_id}.json"
    with open(eval_history_path, 'w') as f:
        json.dump(evaluation_history, f, indent=2)

    # Final performance summary
    final_metrics = strategy.get_performance_metrics()

    logging.info(f"\n🎉 Parallel AlphaZero training completed!")
    logging.info(f"📁 Final model: {final_model_path}")
    logging.info(f"🔧 ONNX model: {final_onnx_path}")
    logging.info(f"📊 TensorBoard logs: {logger.full_log_dir}")
    logging.info(f"🏆 Best win rate vs random: {best_win_rate:.1%}")
    logging.info(f"📈 Total games generated: {final_metrics['total_games']}")
    logging.info(f"⚡ Average games/second: {final_metrics.get('games_per_second', 0):.1f}")
    logging.info(f"💾 Replay buffer size: {final_metrics['replay_buffer_size']}")

    return {
        'final_model_path': str(final_model_path),
        'onnx_path': str(final_onnx_path),
        'log_dir': logger.full_log_dir,
        'best_win_rate': best_win_rate,
        'final_metrics': final_metrics,
        'checkpoint_dir': str(checkpoint_dir)
    }


class AlphaZeroDataset(Dataset):
    """Dataset for AlphaZero training data."""

    def __init__(self, data: List[Tuple[np.ndarray, np.ndarray, float]]):
        """
        Initialize dataset.

        Args:
            data: List of (state, policy, value) tuples
        """
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        state, policy, value = self.data[idx]
        return (
            torch.FloatTensor(state),
            torch.FloatTensor(policy),
            torch.FloatTensor([value])
        )


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Parallel AlphaZero Training')

    # Basic training parameters
    parser.add_argument('--board-size', type=int, default=19, help='Board size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--num-games', type=int, default=50, help='Games per epoch')
    parser.add_argument('--batch-size', type=int, default=48, help='Batch size for training')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--reg-weight', type=float, default=1e-4, help='L2 regularization weight')

    # Parallel MCTS parameters (32-64 range)
    parser.add_argument('--parallel-simulations', type=int, default=48,
                       help='Number of parallel MCTS simulations (32-64)')
    parser.add_argument('--mcts-simulations', type=int, default=800,
                       help='MCTS simulations per move')
    parser.add_argument('--c-puct', type=float, default=1.0, help='PUCT exploration constant')
    parser.add_argument('--temperature-threshold', type=int, default=30,
                       help='Temperature threshold for move selection')
    parser.add_argument('--dirichlet-alpha', type=float, default=0.3, help='Dirichlet noise alpha')
    parser.add_argument('--dirichlet-frac', type=float, default=0.25, help='Dirichlet noise fraction')

    # Evaluation parameters
    parser.add_argument('--evaluation-interval', type=int, default=50,
                       help='Evaluation interval in epochs')
    parser.add_argument('--num-evaluation-games', type=int, default=100,
                       help='Number of evaluation games')
    parser.add_argument('--win-threshold', type=float, default=0.55,
                       help='Win rate threshold for model promotion')
    parser.add_argument('--early-stopping-patience', type=int, default=10,
                       help='Early stopping patience')

    # GPU optimization parameters
    parser.add_argument('--no-mixed-precision', action='store_true',
                       help='Disable mixed precision training')
    parser.add_argument('--memory-efficient', action='store_true',
                       help='Enable memory-efficient processing')
    parser.add_argument('--max-gpu-memory', type=int, default=8,
                       help='Maximum GPU memory in GB')

    # Data management
    parser.add_argument('--replay-buffer-size', type=int, default=100000,
                       help='Replay buffer size')
    parser.add_argument('--checkpoint-interval', type=int, default=10,
                       help='Checkpoint save interval')

    # Resume training
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Validate parallel simulation count
    if args.parallel_simulations < 32 or args.parallel_simulations > 64:
        print(f"Warning: parallel_simulations={args.parallel_simulations} outside recommended 32-64 range")

    # Generate session ID
    session_id = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Setup logging
    setup_logging("logs/parallel_alphazero", f"training_{session_id}")

    # Load or create model
    if args.resume and os.path.exists(args.resume):
        print(f"Loading model from {args.resume}")
        model = load_model(args.resume)
    else:
        print("Creating new model")
        model = create_model(
            board_size=args.board_size,
            num_channels=128,  # Default architecture
            num_residual_blocks=5
        )

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model = model.to(device)

    # Create configuration
    base_config = default_config
    config = create_parallel_alphazero_config(base_config, args)

    # Print configuration summary
    print("\n=== Parallel AlphaZero Configuration ===")
    print(f"Board size: {config['board_size']}")
    print(f"Parallel simulations: {config['num_parallel']} (32-64 range)")
    print(f"MCTS simulations: {config['mcts_simulations']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Mixed precision: {config['use_mixed_precision']}")
    print(f"Memory efficient: {config['memory_efficient']}")
    print(f"Training epochs: {config['num_epochs']}")
    print(f"Games per epoch: {config['num_games']}")
    print(f"Replay buffer size: {config['replay_buffer_size']}")
    print("=" * 50 + "\n")

    # Start training
    try:
        results = train_parallel_alphazero(config, model, device, session_id, args.resume)

        print(f"\n🎉 Training completed successfully!")
        print(f"📁 Final model: {results['final_model_path']}")
        print(f"🔧 ONNX model: {results['onnx_path']}")
        print(f"📊 TensorBoard logs: {results['log_dir']}")
        print(f"🏆 Best win rate: {results['best_win_rate']:.1%}")
        print(f"📈 Performance metrics saved to: {results['checkpoint_dir']}")

        # Instructions for monitoring
        print(f"\n💡 To monitor training progress:")
        print(f"   tensorboard --logdir={os.path.dirname(results['log_dir'])}")
        print(f"\n💡 To test the trained model:")
        print(f"   python battle.py --model1 {results['onnx_path']} --model2 {results['onnx_path']} --games 5")

    except Exception as e:
        print(f"Training failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()