"""
goBattle统一训练入口

支持多种训练模式：
1. 随机数据训练 - 用于初始训练
2. 自我对弈训练 - 用于提升模型性能
3. 混合训练 - 结合历史数据和新生成数据
"""

import argparse
import os
import sys

# 标准库
from pathlib import Path

# 第三方库
import torch
from torch.utils.data import DataLoader

# 本地模块
from src.utils.config import Config, default_config
from src.model.network import GoModel
from src.model.utils import create_model, save_model, load_model, export_to_onnx
from src.training.dataset import GoDataset, generate_random_game_data, split_dataset
from src.training.trainer import Trainer
from src.training.selfplay import SelfPlayGenerator
from src.training.strategies import AlphaZeroStrategy
from src.training.evaluator import Evaluator
from src.utils.logger import Logger, log_hyperparameters


def train_random_data(config: Config, resume_path: str = None):
    """使用随机数据进行初始训练（保持向后兼容）"""
    print("=== Random Data Training ===")

    # 创建或加载模型
    if resume_path and os.path.exists(resume_path):
        print(f"Loading model from {resume_path}")
        model = load_model(resume_path)
    else:
        print("Creating new model")
        model = create_model(
            config.board_size,
            config.model_config['num_channels'],
            config.model_config['num_residual_blocks']
        )

    # 生成训练数据
    print(f"Generating {config.train_config['num_games']} random games...")
    states, policies, values = generate_random_game_data(
        config.train_config['num_games'],
        config.board_size
    )

    # 分割数据集
    train_dataset, val_dataset = split_dataset(states, policies, values, train_ratio=0.8)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_config['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train_config['batch_size'],
        shuffle=False
    )

    # 创建TensorBoard日志记录器
    from datetime import datetime
    session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    logger = Logger(log_dir="logs", experiment_name=f"random_{session_id}")

    # 创建训练器
    trainer = Trainer(model, config.train_config, session_id, logger)

    # 确保模型目录存在
    config.ensure_directories()

    # 训练模型
    save_path = config.get_model_path('random_trained_model.pth')
    history = trainer.train(
        train_loader,
        val_loader,
        config.train_config['num_epochs'],
        save_path
    )

    # 保存最终模型
    final_model_path = config.get_model_path('go_model_random.pth')
    save_model(model, final_model_path, **{
        'config': config.to_dict(),
        'history': history
    })

    # 导出ONNX模型
    onnx_path = config.get_onnx_path('go_model_random.onnx')
    export_to_onnx(model, onnx_path, config.board_size)

    print(f"Training completed! Model saved to {final_model_path}")


def train_random_data_versioned(config: Config, resume_path: str = None, session_id: str = None):
    """使用随机数据进行版本化训练"""
    print("=== Versioned Random Data Training ===")

    # 创建或加载模型
    if resume_path and os.path.exists(resume_path):
        print(f"Loading model from {resume_path}")
        model = load_model(resume_path)
    else:
        print("Creating new model")
        model = create_model(
            config.board_size,
            config.model_config['num_channels'],
            config.model_config['num_residual_blocks']
        )

    # 生成训练数据
    print(f"Generating {config.train_config['num_games']} random games...")
    states, policies, values = generate_random_game_data(
        config.train_config['num_games'],
        config.board_size
    )

    # 分割数据集
    train_dataset, val_dataset = split_dataset(states, policies, values, train_ratio=0.8)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_config['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train_config['batch_size'],
        shuffle=False
    )

    # 创建训练器
    training_config = config.train_config.copy()
    training_config['training_mode'] = 'random'

    # 为selfplay创建logger
    logger = Logger(log_dir="logs", experiment_name=f"selfplay_{session_id}")
    trainer = Trainer(model, training_config, session_id, logger)

    # 确保模型目录存在
    config.ensure_directories()

    # 使用版本化训练
    result = trainer.train_with_versioning(
        train_loader=train_loader,
        val_loader=val_loader,
        models_dir=config.paths['models_dir'],
        training_mode='random',
        num_epochs=config.train_config['num_epochs'],
        export_onnx=True
    )

    print(f"Versioned training completed!")
    print(f"Model saved to: {result['save_result']['model_path']}")
    if result['onnx_path']:
        print(f"ONNX model saved to: {result['onnx_path']}")

    return result


def train_selfplay(config: Config, resume_path: str = None):
    """自我对弈训练（保持向后兼容）"""
    print("=== Self-play Training ===")

    # 创建或加载模型
    if resume_path and os.path.exists(resume_path):
        print(f"Loading model from {resume_path}")
        model = load_model(resume_path)
    else:
        print("Creating new model")
        model = create_model(
            config.board_size,
            config.model_config['num_channels'],
            config.model_config['num_residual_blocks']
        )

    # 创建自我对弈生成器
    generator = SelfPlayGenerator(model, config.board_size)

    # 确保模型目录存在
    config.ensure_directories()

    # 迭代训练
    num_iterations = 5  # 可以根据需要调整
    for iteration in range(num_iterations):
        print(f"\n=== Self-play Iteration {iteration + 1}/{num_iterations} ===")

        # 生成自我对弈数据
        print(f"Generating {config.selfplay_config['num_games']} self-play games...")
        states, policies, values = generator.generate_data(
            config.selfplay_config['num_games'],
            config.selfplay_config['temperature']
        )

        # 创建数据集和数据加载器
        train_dataset = GoDataset(states, policies, values)
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.train_config['batch_size'],
            shuffle=True
        )

        # 创建训练器
        trainer = Trainer(model, config.train_config)

        # 训练模型
        iteration_model_path = config.get_model_path(f'selfplay_model_iter_{iteration + 1}.pth')
        history = trainer.train(
            train_loader,
            num_epochs=config.train_config['num_epochs'] // 2,  # 自我对弈训练轮数较少
            save_path=iteration_model_path
        )

        # 评估模型性能
        print(f"Evaluating model iteration {iteration + 1}...")
        evaluation_results = generator.evaluate_against_random(num_games=20)
        print(f"Evaluation: Win rate vs Random: {evaluation_results['win_rate']:.2%}")

    # 保存最终模型
    final_model_path = config.get_model_path('go_model_selfplay.pth')
    save_model(model, final_model_path, **{
        'config': config.to_dict(),
        'final_iteration': num_iterations
    })

    # 导出ONNX模型
    onnx_path = config.get_onnx_path('go_model_selfplay.onnx')
    export_to_onnx(model, onnx_path, config.board_size)

    print(f"Self-play training completed! Model saved to {final_model_path}")


def train_selfplay_versioned(config: Config, resume_path: str = None, session_id: str = None):
    """版本化自我对弈训练"""
    print("=== Versioned Self-play Training ===")

    # 创建或加载模型
    if resume_path and os.path.exists(resume_path):
        print(f"Loading model from {resume_path}")
        model = load_model(resume_path)
    else:
        print("Creating new model")
        model = create_model(
            config.board_size,
            config.model_config['num_channels'],
            config.model_config['num_residual_blocks']
        )

    # 创建自我对弈生成器
    generator = SelfPlayGenerator(model, config.board_size)

    # 确保模型目录存在
    config.ensure_directories()

    # 训练配置
    training_config = config.train_config.copy()
    training_config['training_mode'] = 'selfplay'

    # 迭代训练
    num_iterations = 5  # 可以根据需要调整
    all_results = []

    for iteration in range(num_iterations):
        print(f"\n=== Self-play Iteration {iteration + 1}/{num_iterations} ===")

        # 生成自我对弈数据
        print(f"Generating {config.selfplay_config['num_games']} self-play games...")
        states, policies, values = generator.generate_data(
            config.selfplay_config['num_games'],
            config.selfplay_config['temperature']
        )

        # 创建数据集和数据加载器
        train_dataset = GoDataset(states, policies, values)
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.train_config['batch_size'],
            shuffle=True
        )

        # 创建训练器
        logger = Logger(log_dir="logs", experiment_name=f"mixed_{session_id}")
        trainer = Trainer(model, training_config, session_id, logger)

        # 使用版本化训练
        epochs_per_iteration = config.train_config['num_epochs'] // 2
        result = trainer.train_with_versioning(
            train_loader=train_loader,
            val_loader=None,
            models_dir=config.paths['models_dir'],
            training_mode=f'selfplay_iter_{iteration + 1}',
            num_epochs=epochs_per_iteration,
            export_onnx=(iteration == num_iterations - 1)  # 只在最后一次迭代导出ONNX
        )

        all_results.append(result)

        # 评估模型性能
        print(f"Evaluating model iteration {iteration + 1}...")
        evaluation_results = generator.evaluate_against_random(num_games=20)
        print(f"Evaluation: Win rate vs Random: {evaluation_results['win_rate']:.2%}")

    print(f"Versioned self-play training completed!")
    print(f"Total iterations: {len(all_results)}")
    for i, result in enumerate(all_results):
        print(f"  Iteration {i+1}: {result['save_result']['model_path']}")

    return all_results


def train_alphazero(config: Config, resume_path: str = None, session_id: str = None):
    """
    AlphaZero training with MCTS-based self-play, evaluation, and early stopping.
    """
    print("=== AlphaZero Training ===")

    # Create or load model
    if resume_path and os.path.exists(resume_path):
        print(f"Loading model from {resume_path}")
        model = load_model(resume_path)
    else:
        print("Creating new model")
        model = create_model(
            config.board_size,
            config.model_config['num_channels'],
            config.model_config['num_residual_blocks']
        )

    # Create logger for TensorBoard monitoring
    logger = Logger(log_dir="logs", experiment_name=f"alphazero_{session_id}")

    # Create AlphaZero strategy
    alphazero_config = {
        'board_size': config.board_size,
        'mcts_simulations': config.get('mcts_simulations', 800),
        'c_puct': config.get('c_puct', 1.0),
        'dirichlet_alpha': config.get('dirichlet_alpha', 0.3),
        'dirichlet_frac': config.get('dirichlet_frac', 0.25),
        'temperature_threshold': config.get('temperature_threshold', 30),
        'batch_size': config.train_config.get('batch_size', 32),
        'num_games': config.get('num_games_per_epoch', 50),
        'replay_buffer_size': config.get('replay_buffer_size', 100000),
        'epochs': config.train_config.get('num_epochs', 100),
        'checkpoint_freq': config.get('checkpoint_freq', 10),
        'policy_weight': config.get('policy_weight', 1.0),
        'value_weight': config.get('value_weight', 1.0),
        'reg_weight': config.get('reg_weight', 1e-4),
        'loss_type': 'alphazero'  # Enable AlphaZero loss with regularization
    }

    strategy = AlphaZeroStrategy(model, torch.device('cuda' if torch.cuda.is_available() else 'cpu'), alphazero_config)

    # Create evaluator for gatekeeper system
    evaluator_config = {
        'num_evaluation_games': config.get('num_evaluation_games', 100),
        'win_threshold': config.get('win_threshold', 0.55),
        'evaluation_interval': config.get('evaluation_interval', 50),
        'early_stopping_patience': config.get('early_stopping_patience', 10),
        'board_size': config.board_size
    }
    evaluator = Evaluator(evaluator_config, logger)

    # Set initial gatekeeper if resuming
    if resume_path:
        evaluator.set_gatekeeper(resume_path, model)

    # Create trainer with AlphaZero configuration
    training_config = config.train_config.copy()
    training_config.update({
        'training_mode': 'alphazero',
        'policy_loss': 'alphazero',  # Use AlphaZero cross-entropy loss
        'value_loss': 'mse',
        'policy_weight': alphazero_config['policy_weight'],
        'value_weight': alphazero_config['value_weight'],
        'reg_weight': alphazero_config['reg_weight'],
        'loss_type': 'alphazero'  # Enable AlphaZero loss computation
    })

    trainer = Trainer(model, training_config, session_id, logger)

    # Ensure directories exist
    config.ensure_directories()

    # Log hyperparameters
    log_hyperparameters(logger, alphazero_config)
    logger.log_training_config(training_config)

    # Training loop
    print(f"开始 AlphaZero 训练，共 {alphazero_config['epochs']} 轮...")
    strategy.on_training_start()

    best_model_path = None
    best_win_rate = 0.0

    for epoch in range(alphazero_config['epochs']):
        print(f"\n=== Epoch {epoch + 1}/{alphazero_config['epochs']} ===")
        strategy.set_epoch(epoch)

        # Data collection phase
        strategy.on_epoch_start()

        # Training phase
        optimizer = torch.optim.Adam(model.parameters(), lr=training_config['learning_rate'])
        epoch_metrics = strategy.train_epoch(optimizer, trainer.policy_loss_fn)

        # Log training metrics
        logger.log_scalars({
            'Loss/Total_Loss': epoch_metrics['total_loss'],
            'Loss/Policy_Loss': epoch_metrics['policy_loss'],
            'Loss/Value_Loss': epoch_metrics['value_loss'],
            'Hyperparam/Learning_Rate': training_config['learning_rate']
        }, step=epoch, step_type='epoch')

        print(f"训练指标 - 总损失: {epoch_metrics['total_loss']:.4f}, "
              f"策略损失: {epoch_metrics['policy_loss']:.4f}, "
              f"价值损失: {epoch_metrics['value_loss']:.4f}")

        # Evaluation phase
        if (epoch + 1) % evaluator_config['evaluation_interval'] == 0:
            print(f"进行模型评估...")

            # Save current model temporarily for evaluation
            temp_model_path = config.get_model_path(f'alphazero_temp_epoch_{epoch + 1}.pth')
            save_model(model, temp_model_path, {
                'epoch': epoch + 1,
                'metrics': epoch_metrics,
                'config': training_config
            })

            # Evaluate against gatekeeper
            eval_results = evaluator.evaluate(model, temp_model_path)

            # Log evaluation metrics
            logger.log_scalars({
                'Performance/Win_Rate_vs_Gatekeeper': eval_results['win_rate']
            }, step=epoch, step_type='evaluation')

            # Update best model
            if eval_results['win_rate'] > best_win_rate:
                best_win_rate = eval_results['win_rate']
                best_model_path = temp_model_path
                print(f"新的最佳模型! 胜率: {best_win_rate:.1%}")

            # Check for early stopping
            if evaluator.should_stop_early():
                print(f"早停触发于第 {epoch + 1} 轮")
                break

        # Save checkpoint
        if (epoch + 1) % alphazero_config['checkpoint_freq'] == 0:
            checkpoint_path = config.get_model_path(f'alphazero_checkpoint_epoch_{epoch + 1}.pth')
            save_model(model, checkpoint_path, {
                'epoch': epoch + 1,
                'metrics': epoch_metrics,
                'strategy_state': strategy.get_state_dict(),
                'evaluator_state': evaluator.get_evaluation_summary()
            })
            print(f"检查点已保存: {checkpoint_path}")

    # Save final model
    final_model_path = config.get_model_path(f'alphazero_final_{session_id}.pth')
    save_model(model, final_model_path, {
        'final_epoch': epoch + 1,
        'best_win_rate': best_win_rate,
        'config': training_config,
        'strategy_state': strategy.get_state_dict(),
        'evaluator_state': evaluator.get_evaluation_summary()
    })

    # Export to ONNX
    onnx_path = config.get_onnx_path(f'alphazero_final_{session_id}.onnx')
    export_to_onnx(model, onnx_path, config.board_size)

    # Save evaluation history
    eval_history_path = os.path.join(config.paths['models_dir'], f'alphazero_eval_history_{session_id}.json')
    evaluator.save_evaluation_history(eval_history_path)

    # Close logger
    logger.close()

    print(f"\n🎉 AlphaZero 训练完成!")
    print(f"📁 最终模型: {final_model_path}")
    print(f"🔧 ONNX 模型: {onnx_path}")
    print(f"📊 TensorBoard 日志: {logger.full_log_dir}")
    print(f"📈 评估历史: {eval_history_path}")
    print(f"🏆 最佳胜率: {best_win_rate:.1%}")

    return {
        'final_model_path': final_model_path,
        'onnx_path': onnx_path,
        'log_dir': logger.full_log_dir,
        'best_win_rate': best_win_rate,
        'evaluation_history_path': eval_history_path
    }


def main():
    """主训练流程"""
    parser = argparse.ArgumentParser(description='GoBattle Training System')
    parser.add_argument('--mode', choices=['random', 'selfplay', 'mixed', 'alphazero'], default='random',
                        help='Training mode: random, selfplay, mixed, or alphazero')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--board-size', type=int, help='Board size (overrides config)')
    parser.add_argument('--num-games', type=int, help='Number of games for data generation')
    parser.add_argument('--epochs', type=int, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--learning-rate', type=float, help='Learning rate')

    # AlphaZero-specific parameters
    parser.add_argument('--mcts-simulations', type=int, default=800,
                        help='Number of MCTS simulations per move (AlphaZero mode)')
    parser.add_argument('--c-puct', type=float, default=1.0,
                        help='PUCT exploration constant (AlphaZero mode)')
    parser.add_argument('--temperature-threshold', type=int, default=30,
                        help='Temperature threshold for move selection (AlphaZero mode)')
    parser.add_argument('--evaluation-interval', type=int, default=50,
                        help='Evaluation interval in epochs (AlphaZero mode)')
    parser.add_argument('--win-threshold', type=float, default=0.55,
                        help='Win rate threshold for model promotion (AlphaZero mode)')
    parser.add_argument('--early-stopping-patience', type=int, default=10,
                        help='Early stopping patience (AlphaZero mode)')
    parser.add_argument('--num-evaluation-games', type=int, default=100,
                        help='Number of games for evaluation (AlphaZero mode)')

    args = parser.parse_args()

    # 生成本次训练的唯一session_id
    from datetime import datetime
    session_id = datetime.now().strftime('%Y%m%d_%H%M%S')

    # 加载配置
    if args.config and os.path.exists(args.config):
        config = Config()
        # 这里可以添加从文件加载配置的逻辑
        print(f"Loading config from {args.config}")
    else:
        config = default_config

    # 覆盖配置参数
    if args.board_size:
        config.board_size = args.board_size
    if args.num_games:
        config.train_config['num_games'] = args.num_games
        config.selfplay_config['num_games'] = args.num_games
    if args.epochs:
        config.train_config['num_epochs'] = args.epochs
    if args.batch_size:
        config.train_config['batch_size'] = args.batch_size
    if args.learning_rate:
        config.train_config['learning_rate'] = args.learning_rate

    # AlphaZero-specific configuration
    if args.mode == 'alphazero':
        config.mcts_simulations = args.mcts_simulations
        config.c_puct = args.c_puct
        config.temperature_threshold = args.temperature_threshold
        config.evaluation_interval = args.evaluation_interval
        config.win_threshold = args.win_threshold
        config.early_stopping_patience = args.early_stopping_patience
        config.num_evaluation_games = args.num_evaluation_games

    # 验证配置
    if not config.validate():
        print("Invalid configuration!")
        sys.exit(1)

    # 设置设备
    if config.train_config['use_gpu'] and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        config.train_config['use_gpu'] = False

    device = 'cuda' if config.train_config['use_gpu'] else 'cpu'
    print(f"Using device: {device}")

    # 打印配置信息
    print(config)
    print(f"Training mode: {args.mode}")
    print("🆕 Using simplified versioned model management")

    # 根据模式进行训练
    try:
        if args.mode == 'random':
            result = train_random_data_versioned(config, args.resume, session_id)
            print(f"\n📁 Model directory: {os.path.dirname(result['save_result']['model_path'])}")
            print(f"📄 Model file: {os.path.basename(result['save_result']['model_path'])}")
            if result['onnx_path']:
                print(f"🔧 ONNX file: {os.path.basename(result['onnx_path'])}")

        elif args.mode == 'selfplay':
            results = train_selfplay_versioned(config, args.resume, session_id)
            print(f"\n📁 All models saved to: {config.paths['models_dir']}")
            for i, result in enumerate(results):
                print(f"  Iteration {i+1}: {os.path.basename(result['save_result']['model_path'])}")

        elif args.mode == 'mixed':
            # 先用随机数据预训练，再进行自我对弈训练
            print("=== Mixed Training Mode ===")

            print("Phase 1: Random data pre-training...")
            random_result = train_random_data_versioned(config, args.resume, session_id)

            print("\nPhase 2: Self-play fine-tuning...")
            # 使用随机训练的模型进行自我对弈训练
            model_path = random_result['save_result']['model_path']
            selfplay_results = train_selfplay_versioned(config, model_path, session_id)

            print(f"\n🎉 Mixed training completed!")
            print(f"📁 Base random model: {os.path.basename(random_result['save_result']['model_path'])}")
            for i, result in enumerate(selfplay_results):
                print(f"📁 Self-play iteration {i+1}: {os.path.basename(result['save_result']['model_path'])}")

        elif args.mode == 'alphazero':
            # AlphaZero training with MCTS
            print("=== AlphaZero Training Mode ===")
            print("🚀 Using MCTS-based self-play with gatekeeper evaluation")

            result = train_alphazero(config, args.resume, session_id)
            print(f"\n🎉 AlphaZero training completed!")
            print(f"📁 Final model: {os.path.basename(result['final_model_path'])}")
            print(f"🔧 ONNX model: {os.path.basename(result['onnx_path'])}")
            print(f"📊 TensorBoard logs: {result['log_dir']}")
            print(f"📈 Evaluation history: {os.path.basename(result['evaluation_history_path'])}")
            print(f"🏆 Best win rate vs gatekeeper: {result['best_win_rate']:.1%}")
            print(f"\n💡 To monitor training progress:")
            print(f"   tensorboard --logdir={os.path.dirname(result['log_dir'])}")

        print(f"\n💡 Training benefits:")
        print(f"  ✅ No model overwriting - each training session gets unique timestamp folder")
        print(f"  📊 Detailed metadata saved - training config, performance metrics, timestamps")
        print(f"  🔄 Simple file naming - training mode and loss included in filenames")
        print(f"  📁 Organized structure - checkpoints, final models, ONNX exports separated")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("Training completed successfully!")


if __name__ == '__main__':
    main()