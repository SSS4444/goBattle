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

    # 创建训练器
    trainer = Trainer(model, config.train_config)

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


def train_random_data_versioned(config: Config, resume_path: str = None):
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
    trainer = Trainer(model, training_config)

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


def train_selfplay_versioned(config: Config, resume_path: str = None):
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
        trainer = Trainer(model, training_config)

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


def main():
    """主训练流程"""
    parser = argparse.ArgumentParser(description='GoBattle Training System')
    parser.add_argument('--mode', choices=['random', 'selfplay', 'mixed'], default='random',
                        help='Training mode: random, selfplay, or mixed')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--board-size', type=int, help='Board size (overrides config)')
    parser.add_argument('--num-games', type=int, help='Number of games for data generation')
    parser.add_argument('--epochs', type=int, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--learning-rate', type=float, help='Learning rate')
    parser.add_argument('--versioned', action='store_true',
                        help='Use versioned model management (time-based folders, metadata)')

    args = parser.parse_args()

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
    if args.versioned:
        print("🆕 Using versioned model management")

    # 根据模式进行训练
    try:
        use_versioned = args.versioned

        if args.mode == 'random':
            if use_versioned:
                result = train_random_data_versioned(config, args.resume)
                print(f"\n📁 Model directory: {os.path.dirname(result['save_result']['model_path'])}")
                print(f"📄 Model file: {os.path.basename(result['save_result']['model_path'])}")
                if result['onnx_path']:
                    print(f"🔧 ONNX file: {os.path.basename(result['onnx_path'])}")
            else:
                train_random_data(config, args.resume)

        elif args.mode == 'selfplay':
            if use_versioned:
                results = train_selfplay_versioned(config, args.resume)
                print(f"\n📁 All models saved to: {config.paths['models_dir']}")
                for i, result in enumerate(results):
                    print(f"  Iteration {i+1}: {os.path.basename(result['save_result']['model_path'])}")
            else:
                train_selfplay(config, args.resume)

        elif args.mode == 'mixed':
            # 先用随机数据预训练，再进行自我对弈训练
            print("=== Mixed Training Mode ===")

            if use_versioned:
                print("Phase 1: Random data pre-training (versioned)...")
                random_result = train_random_data_versioned(config, args.resume)

                print("\nPhase 2: Self-play fine-tuning (versioned)...")
                # 使用随机训练的模型进行自我对弈训练
                model_path = random_result['save_result']['model_path']
                selfplay_results = train_selfplay_versioned(config, model_path)

                print(f"\n🎉 Mixed training completed!")
                print(f"📁 Base random model: {os.path.basename(random_result['save_result']['model_path'])}")
                for i, result in enumerate(selfplay_results):
                    print(f"📁 Self-play iteration {i+1}: {os.path.basename(result['save_result']['model_path'])}")
            else:
                print("Phase 1: Random data pre-training...")
                train_random_data(config, args.resume)

                print("\nPhase 2: Self-play fine-tuning...")
                # 使用随机训练的模型进行自我对弈训练
                model_path = config.get_model_path('go_model_random.pth')
                train_selfplay(config, model_path)

        if use_versioned:
            print(f"\n💡 Versioned training benefits:")
            print(f"  ✅ No model overwriting - each training session gets unique timestamp folder")
            print(f"  📊 Detailed metadata saved - training config, performance metrics, timestamps")
            print(f"  🔄 Automatic version tracking - loss/accuracy included in filenames")
            print(f"  🔗 Latest symlinks created - easy access to newest models")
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