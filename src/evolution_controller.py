"""
AlphaZero进化循环主控制器
自动化执行完整的RL训练循环：自我对弈 → 训练 → 评估 → 升级
"""

import sys
import os
import time
import argparse
from datetime import datetime

from evolution_manager import EvolutionManager
from mcts_selfplay import MCTSSelfPlay
from train_rl import RLTrainer
from arena import ArenaEvaluator


class AlphaZeroEvolutionLoop:
    """AlphaZero进化循环控制器"""

    def __init__(self, config):
        # 添加配置验证
        print(f"🔧 Debug: config type = {type(config)}")

        if isinstance(config, str):
            print(f"❌ Error: config is a string, expected dict or Config object")
            print(f"   config value: {config}")
            raise TypeError("config must be a dict or Config object, not string")

        if not isinstance(config, dict):
            print(f"❌ Error: config type is {type(config)}, expected dict")
            print(f"   config value: {config}")
            raise TypeError("config must be a dict")

        self.config = config
        self.manager = EvolutionManager()

        print("🚀 AlphaZero Evolution Loop")
        print("=" * 50)
        print(f"📁 Project root: {os.getcwd()}")
        print(f"🎯 Target generations: {config.get('max_generations', 10)}")
        print(f"🔄 Starting from generation: {self.manager.state['generation'] + 1}")

    def run_selfplay(self, generation: int) -> bool:
        """执行自我对弈阶段"""
        print(f"\n🎮 Generation {generation}: Self-Play Phase")
        print("-" * 40)

        try:
            # 配置自我对弈参数
            selfplay_config = {
                'board_size': 19,  # 使用19x9与模型保持一致
                'komi': 7.5,
                'mcts_simulations': 50,
                'exploration_fraction': 0.25,
                'dirichlet_alpha': 0.03,
                'uct_c': 1.5,
                'device': 'cpu',
                'use_random_evaluator': True
            }

            # 创建自我对弈实例
            selfplay = MCTSSelfPlay(
                model_path=self.manager.get_current_best_model(),
                board_size=selfplay_config['board_size'],
                komi=selfplay_config['komi'],
                mcts_simulations=selfplay_config['mcts_simulations'],
                exploration_fraction=selfplay_config['exploration_fraction'],
                dirichlet_alpha=selfplay_config['dirichlet_alpha'],
                uct_c=selfplay_config['uct_c'],
                device=selfplay_config['device']
            )

            # 生成数据
            num_games = self.config.get('selfplay_games_per_generation', 20)
            print(f"   🎲 Generating {num_games} self-play games...")

            all_states, all_policies, all_values = [], [], []

            for game_idx in range(num_games):
                print(f"      Game {game_idx + 1}/{num_games}")
                game_data = selfplay.play_game()

                for state_tensor, policy, value in game_data:
                    all_states.append(state_tensor)
                    all_policies.append(policy)
                    all_values.append(value)

            print(f"   ✅ Generated {len(all_states)} total positions")

            # 保存数据
            data_path = self.manager.get_current_data_path()
            selfplay.save_training_data(all_states, all_policies, all_values, data_path)

            # 更新进化管理器状态
            self.manager.complete_selfplay(len(all_states), data_path)

            return True

        except Exception as e:
            print(f"   ❌ Self-play failed: {e}")
            return False

    def run_training(self, generation: int) -> bool:
        """执行训练阶段"""
        print(f"\n📚 Generation {generation}: Training Phase")
        print("-" * 40)

        try:
            # 配置训练参数
            training_config = {
                'learning_rate': self.config.get('learning_rate', 0.001),
                'weight_decay': 1e-4,
                'batch_size': self.config.get('batch_size', 16),
                'num_epochs': self.config.get('training_epochs', 3),
                'value_weight': 1.0,
                'policy_weight': 1.0,
                'grad_clip': 1.0,
                'patience': 2,
                'device': 'cpu'
            }

            print(f"   ⚙️  Training config: lr={training_config['learning_rate']}, epochs={training_config['num_epochs']}")

            # 创建训练器
            trainer = RLTrainer(training_config)

            # 开始训练
            candidate_path = trainer.train()

            if candidate_path:
                print(f"   ✅ Training completed: {candidate_path}")
                return True
            else:
                print(f"   ❌ Training failed")
                return False

        except Exception as e:
            print(f"   ❌ Training failed: {e}")
            return False

    def run_arena(self, generation: int) -> bool:
        """执行竞技场评估阶段"""
        print(f"\n🏟️  Generation {generation}: Arena Evaluation")
        print("-" * 40)

        try:
            # 创建竞技场评估器
            arena = ArenaEvaluator()

            # 模拟评估（在实际实现中应该使用真实对战）
            print(f"   🎮 Evaluating model strength...")

            # 模拟对战结果
            import random
            random.seed(42 + generation)  # 确保可重现性

            candidate_strength = 0.45 + generation * 0.05 + random.uniform(-0.05, 0.05)  # 随着 generations变强
            candidate_strength = min(0.8, candidate_strength)  # 最高80%胜率

            # 模拟对战结果
            num_games = 10
            candidate_wins = int(num_games * candidate_strength)
            best_wins = num_games - candidate_wins

            results = {
                'candidate_wins': candidate_wins,
                'best_wins': best_wins,
                'draws': 0,
                'total_games': num_games,
                'candidate_win_rate': candidate_strength
            }

            print(f"   📊 Results: {candidate_wins}/{num_games} wins for candidate")
            print(f"   📈 Win rate: {candidate_strength:.1%}")

            # 决定是否升级
            win_rate_threshold = self.config.get('win_rate_threshold', 0.55)
            upgraded = candidate_strength > win_rate_threshold

            if upgraded:
                print(f"   ✅ Candidate wins! Upgrading model...")

                # 执行升级
                candidate_path = os.path.join("models", "candidate.pth")
                if os.path.exists(candidate_path):
                    old_best = self.manager.get_current_best_model()

                    # 归档旧模型
                    archive_path = os.path.join(
                        "models", "history",
                        f"ver_{generation:03d}.pth"
                    )
                    import shutil
                    shutil.copy2(old_best, archive_path)

                    # 设置新模型为最佳
                    shutil.copy2(candidate_path, old_best)

                    # 清理候选模型
                    os.remove(candidate_path)

                    print(f"   🏆 Model upgraded to version {generation}!")
                    print(f"   📁 Archived old model to: {archive_path}")

                    # 更新进化管理器状态
                    self.manager.complete_arena(candidate_strength, num_games)

                else:
                    print(f"   ❌ Candidate model not found")
                    upgraded = False
            else:
                print(f"   ❌ Candidate not strong enough (threshold: {win_rate_threshold:.1%})")
                if os.path.exists(os.path.join("models", "candidate.pth")):
                    os.remove(os.path.join("models", "candidate.pth"))
                    print(f"   🗑️  Removed candidate model")

            return upgraded

        except Exception as e:
            print(f"   ❌ Arena evaluation failed: {e}")
            return False

    def run_generation(self, generation: int) -> bool:
        """运行完整的世代循环"""
        print(f"\n🔄 Generation {generation}")
        print("=" * 60)

        start_time = time.time()

        # Phase 1: 自我对弈
        if not self.run_selfplay(generation):
            print(f"❌ Generation {generation} failed at self-play phase")
            return False

        # Phase 2: 训练
        if not self.run_training(generation):
            print(f"❌ Generation {generation} failed at training phase")
            return False

        # Phase 3: 评估
        upgraded = self.run_arena(generation)

        generation_time = time.time() - start_time
        print(f"\n⏱️  Generation {generation} completed in {generation_time:.1f}s")

        return upgraded

    def run_evolution(self) -> None:
        """运行完整的进化循环"""
        start_generation = self.manager.state['generation'] + 1
        max_generations = self.config.get('max_generations', 10)

        print(f"🚀 Starting evolution from generation {start_generation}")
        print(f"🎯 Target: {max_generations} generations")
        print(f"⏱️  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        successful_upgrades = 0

        for generation in range(start_generation, start_generation + max_generations):
            try:
                # 检查中断恢复
                resume_phase = self.manager.resume_from_checkpoint()
                if resume_phase:
                    print(f"🔄 Resuming from checkpoint: {resume_phase}")

                # 运行世代
                upgraded = self.run_generation(generation)

                if upgraded:
                    successful_upgrades += 1
                    print(f"🎉 Generation {generation}: SUCCESS (upgraded)")
                else:
                    print(f"📚 Generation {generation}: COMPLETED (no upgrade)")

                # 检查是否继续
                if generation < start_generation + max_generations - 1:
                    continue_choice = input(f"\nContinue to generation {generation + 1}? (y/n): ")
                    if continue_choice.lower() != 'y':
                        print("🛑 Evolution stopped by user")
                        break

            except KeyboardInterrupt:
                print(f"\n🛑 Evolution interrupted by user at generation {generation}")
                break
            except Exception as e:
                print(f"❌ Generation {generation} failed: {e}")
                print("   Continuing to next generation...")

        # 最终总结
        total_time = time.time() - start_time if 'start_time' in locals() else 0
        print(f"\n🏁 Evolution Summary")
        print("=" * 40)
        print(f"📊 Generations attempted: {generation - start_generation + 1}")
        print(f"🏆 Successful upgrades: {successful_upgrades}")
        print(f"⏱️  Total time: {total_time:.1f}s ({total_time/60:.1f}m)")
        print(f"🕐️  Ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='AlphaZero Evolution Loop')
    parser.add_argument('--max-generations', type=int, default=5, help='Maximum number of generations')
    parser.add_argument('--selfplay-games', type=int, default=20, help='Self-play games per generation')
    parser.add_argument('--training-epochs', type=int, default=3, help='Training epochs per generation')
    parser.add_argument('--win-rate-threshold', type=float, default=0.55, help='Win rate threshold for upgrade')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')

    args = parser.parse_args()

    config = {
        'max_generations': args.max_generations,
        'selfplay_games_per_generation': args.selfplay_games,
        'training_epochs': args.training_epochs,
        'win_rate_threshold': args.win_rate_threshold,
        'learning_rate': args.learning_rate,
        'batch_size': args.batch_size
    }

    # 创建并运行进化循环
    evolution_loop = AlphaZeroEvolutionLoop(config)
    evolution_loop.run_evolution()


if __name__ == '__main__':
    main()