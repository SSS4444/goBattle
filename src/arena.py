"""
AlphaZero竞技场评估系统
评估新旧模型强度，决定是否升级
"""

import torch
import numpy as np
import pyspiel
import time
from datetime import datetime
from typing import List, Tuple, Dict
from evolution_manager import EvolutionManager
from openspiel_bridge import state_to_tensor_via_string, board_coords_to_openspiel_action
from go_model import GoModel
from neural_evaluator import create_evaluator_from_model


class ArenaEvaluator:
    """竞技场评估器"""

    def __init__(self, config):
        self.config = config
        self.manager = EvolutionManager()
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))

        print(f"🏟️  Arena Evaluator initialized")
        print(f"   Device: {self.device}")
        print(f"   Best model: {self.manager.get_current_best_model()}")

    def create_player(self, model_path: str, player_name: str):
        """创建玩家"""
        print(f"🤖 Creating {player_name} from {model_path}")

        # 使用神经网络评估器
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        player = create_evaluator_from_model(model_path, device)
        player.name = player_name

        return player

    def play_game(self, player1, player2, board_size: int = 19, komi: float = 7.5) -> Tuple[int, str]:
        """
        进行一局对战
        Returns:
            Tuple[int, str]: (结果, 游戏记录)
            结果: 1=player1胜, -1=player2胜, 0=和棋
        """
        # 创建OpenSpiel游戏
        game = pyspiel.load_game(f"go(board_size={board_size},komi={komi})")
        state = game.new_initial_state()

        move_count = 0
        max_moves = self.config.get('max_moves', 400)
        game_log = []

        while not state.is_terminal() and move_count < max_moves:
            current_player = player1 if state.current_player() == 0 else player2

            # 选择动作
            move = current_player.select_move(state, temperature=0.1)  # 低温度，偏向选择最优动作

            # 转换为OpenSpiel动作
            if move == (-1, -1):  # Pass
                action = 361
            else:
                action = board_coords_to_openspiel_action(move[0], move[1], board_size)

            # 记录游戏状态
            game_log.append({
                'move': move_count + 1,
                'player': player1.name if state.current_player() == 0 else player2.name,
                'action': action,
                'board_state': state.to_string()[:100] + "..." if len(state.to_string()) > 100 else state.to_string()
            })

            # 执行动作
            if action in state.legal_actions():
                state.apply_action(action)
                move_count += 1
            else:
                print(f"⚠️  Invalid action {action} attempted")
                break

        # 判断游戏结果
        if state.is_terminal():
            returns = state.returns()
            result = returns[0]  # 黑方视角的结果
            game_log.append({
                'result': 'terminal',
                'returns': returns,
                'winner': player1.name if result > 0 else (player2.name if result < 0 else 'draw')
            })
        else:
            # 超过最大手数，平局
            result = 0
            game_log.append({
                'result': 'draw_by_length',
                'moves_played': move_count
            })

        return result, game_log

    def evaluate_models(self, num_games: int = 10) -> Dict:
        """
        评估两个模型的强度
        Args:
            num_games: 对局数量
        Returns:
            Dict: 评估结果
        """
        print(f"🎯 Starting arena evaluation: {num_games} games")

        # 加载模型
        best_model_path = self.manager.get_current_best_model()
        candidate_model_path = os.path.join("models", "candidate.pth")

        if not os.path.exists(candidate_model_path):
            raise FileNotFoundError(f"Candidate model not found: {candidate_model_path}")

        player1 = self.create_player(best_model_path, "Best_Model")
        player2 = self.create_player(candidate_model_path, "Candidate_Model")

        # 记录结果
        results = {
            'player1_wins': 0,
            'player2_wins': 0,
            'draws': 0,
            'total_games': 0,
            'player1_name': player1.name,
            'player2_name': player2.name,
            'games': []
        }

        print(f"\n🎮 {player1.name} vs {player2.name}")
        print(f"   Playing {num_games} games...\n")

        # 进行对战
        start_time = time.time()

        for game_idx in range(num_games):
            print(f"   Game {game_idx + 1}/{num_games}: ", end="")

            try:
                # 第一局：player1先手（黑方）
                if game_idx % 2 == 0:
                    result, game_log = self.play_game(player1, player2)
                    if result > 0:
                        results['player1_wins'] += 1
                        outcome = f"{player1.name} wins"
                    elif result < 0:
                        results['player2_wins'] += 1
                        outcome = f"{player2.name} wins"
                    else:
                        results['draws'] += 1
                        outcome = "Draw"
                else:
                    # 第二局：player2先手（黑方）
                    result, game_log = self.play_game(player2, player1)
                    if result > 0:
                        results['player2_wins'] += 1
                        outcome = f"{player2.name} wins"
                    elif result < 0:
                        results['player1_wins'] += 1
                        outcome = f"{player1.name} wins"
                    else:
                        results['draws'] += 1
                        outcome = "Draw"

                results['total_games'] += 1
                results['games'].append({
                    'game_number': game_idx + 1,
                    'result': result,
                    'outcome': outcome,
                    'moves': len(game_log),
                    'log': game_log
                })

                print(f"{outcome} ({len(game_log)} moves)")

            except Exception as e:
                print(f"❌ Error in game {game_idx + 1}: {e}")
                results['draws'] += 1
                results['total_games'] += 1

        total_time = time.time() - start_time
        avg_time_per_game = total_time / num_games

        # 计算胜率
        player1_win_rate = results['player1_wins'] / results['total_games']
        player2_win_rate = results['player2_wins'] / results['total_games']

        # 打印结果
        print(f"\n📊 Arena Results ({total_time:.1f}s total, {avg_time_per_game:.1f}s per game):")
        print(f"   {player1.name}: {results['player1_wins']} wins ({player1_win_rate:.1%})")
        print(f"   {player2.name}: {results['player2_wins']} wins ({player2_win_rate:.1%})")
        print(f"   Draws: {results['draws']} ({results['draws']/results['total_games']:.1%})")

        results['player1_win_rate'] = player1_win_rate
        results['player2_win_rate'] = player2_win_rate
        results['evaluation_time'] = total_time
        results['avg_time_per_game'] = avg_time_per_game

        return results

    def decide_upgrade(self, results: Dict, win_rate_threshold: float = 0.55) -> bool:
        """
        决定是否升级模型
        Args:
            results: 评估结果
            win_rate_threshold: 升级阈值
        Returns:
            bool: 是否升级
        """
        candidate_win_rate = results['player2_win_rate']  # candidate是player2

        print(f"\n🤔 Upgrade Decision:")
        print(f"   Candidate win rate: {candidate_win_rate:.1%}")
        print(f"   Upgrade threshold: {win_rate_threshold:.1%}")

        if candidate_win_rate > win_rate_threshold:
            print(f"   ✅ Candidate wins! Upgrading model...")
            return True
        else:
            print(f"   ❌ Candidate not strong enough. Keeping current model.")
            return False

    def run_arena(self, num_games: int = 10, win_rate_threshold: float = 0.55):
        """运行完整的竞技场评估"""
        print("🏟️  Starting AlphaZero Arena Evaluation")
        print("=" * 50)

        try:
            # 1. 评估模型
            results = self.evaluate_models(num_games)

            # 2. 决定是否升级
            should_upgrade = self.decide_upgrade(results, win_rate_threshold)

            # 3. 执行升级决策
            if should_upgrade:
                # 升级模型
                old_best = self.manager.get_current_best_model()
                new_best = os.path.join("models", "candidate.pth")

                if os.path.exists(new_best):
                    # 归档旧模型
                    generation = self.manager.state['generation']
                    archive_path = os.path.join(
                        "models", "history",
                        f"ver_{generation:03d}.pth"
                    )
                    import shutil
                    shutil.copy2(old_best, archive_path)

                    # 设置新模型为最佳
                    shutil.copy2(new_best, old_best)

                    # 更新进化管理器状态
                    self.manager.complete_arena(results['player2_win_rate'], num_games)

                    print(f"   🏆 Model upgraded to version {generation}!")
                    print(f"   📁 Archived old model to: {archive_path}")
                    print(f"   🎯 New best model: {old_best}")

                    # 清理候选模型
                    os.remove(new_best)

                    return True
                else:
                    print(f"   ❌ Candidate model not found: {new_best}")
                    return False
            else:
                # 不升级，保留候选模型用于后续训练
                print(f"   💪 Keeping current model. Candidate will be discarded.")
                candidate_path = os.path.join("models", "candidate.pth")
                if os.path.exists(candidate_path):
                    os.remove(candidate_path)
                    print(f"   🗑️  Removed candidate model: {candidate_path}")
                return False

        except Exception as e:
            print(f"❌ Arena evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            return False
