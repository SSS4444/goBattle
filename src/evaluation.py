"""
模型评估模块 (RL专用)

提供模型强度评估功能，用于强化学习的进化循环
"""

import os
import time
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict
import json
import logging
from datetime import datetime

from go_engine import GoEngine
from go_model import GoModel
from config import BOARD_SIZE, KOMI


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.evaluation_history = []

    def evaluate_model_strength(self, model_path: str, baseline_model_path: str,
                               num_games: int = 100) -> Dict[str, Any]:
        """评估模型相对于基线模型的强度"""
        self.logger.info(f"Evaluating model strength: {model_path} vs {baseline_model_path}")

        # 创建玩家
        try:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model1 = GoModel()
            model1.load_state_dict(torch.load(model_path, map_location=device))
            model1.to(device)
            model1.eval()

            model2 = GoModel()
            model2.load_state_dict(torch.load(baseline_model_path, map_location=device))
            model2.to(device)
            model2.eval()
        except Exception as e:
            self.logger.error(f"Failed to load models: {e}")
            return {'error': str(e)}

        # 统计结果
        results = {
            'player1_wins': 0,
            'player2_wins': 0,
            'draws': 0,
            'total_games': 0,
            'game_details': [],
            'evaluation_time': 0,
            'model1_path': model_path,
            'model2_path': baseline_model_path
        }

        start_time = time.time()

        # 进行对战
        for game_idx in range(num_games):
            try:
                result = self._play_single_game(model1, model2, game_idx, game_idx % 2)

                if result['winner'] == 1:
                    results['player1_wins'] += 1
                elif result['winner'] == 2:
                    results['player2_wins'] += 1
                else:
                    results['draws'] += 1

                results['total_games'] += 1
                results['game_details'].append(result)

                if (game_idx + 1) % 10 == 0:
                    self.logger.info(f"Completed {game_idx + 1}/{num_games} games")

            except Exception as e:
                self.logger.error(f"Game {game_idx} failed: {e}")
                continue

        results['evaluation_time'] = time.time() - start_time
        results['player1_win_rate'] = results['player1_wins'] / results['total_games'] if results['total_games'] > 0 else 0

        self.logger.info(f"Evaluation completed: {results['player1_wins']}/{results['total_games']} wins for model 1")

        # 保存评估历史
        self.evaluation_history.append({
            'timestamp': datetime.now().isoformat(),
            'results': results
        })

        return results

    def _play_single_game(self, model1: torch.nn.Module, model2: torch.nn.Module,
                         game_idx: int, first_player_model: int) -> Dict[str, Any]:
        """进行单局对战"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        engine = GoEngine(board_size=BOARD_SIZE, komi=KOMI)
        game_detail = {
            'game_idx': game_idx,
            'moves': [],
            'winner': None,
            'final_score': None,
            'resign': False,
            'error': None
        }

        try:
            move_count = 0
            max_moves = BOARD_SIZE * BOARD_SIZE * 2  # 防止无限循环

            while not engine.is_game_over() and move_count < max_moves:
                current_player = engine.current_player
                # 根据先后手选择模型
                if (current_player == 1 and first_player_model == 0) or \
                   (current_player == 2 and first_player_model == 1):
                    model = model1
                    model_num = 1
                else:
                    model = model2
                    model_num = 2

                # 获取模型预测
                board_state = torch.FloatTensor(engine.get_state()).unsqueeze(0).to(device)

                with torch.no_grad():
                    policy, value = model(board_state)

                # 获取合法落子
                legal_moves = engine.get_legal_moves()
                if not legal_moves:
                    # 没有合法落子，pass
                    engine.make_move(-1)
                    move_count += 1
                    continue

                # 选择最高概率的合法落子
                policy_probs = policy.cpu().numpy()[0]
                legal_probs = np.array([policy_probs[pos] for pos in legal_moves])

                if len(legal_probs) > 0:
                    # 选择概率最高的合法落子
                    best_move_idx = np.argmax(legal_probs)
                    move = legal_moves[best_move_idx]

                    # 执行落子
                    engine.make_move(move)
                    game_detail['moves'].append({
                        'player': current_player,
                        'position': move,
                        'model': model_num,
                        'board_state': engine.get_state().copy()
                    })

                move_count += 1

            # 游戏结束
            if not game_detail['resign']:
                score = engine.calculate_score()
                game_detail['final_score'] = score
                game_detail['winner'] = 1 if score > 0 else 2 if score < 0 else 0

        except Exception as e:
            game_detail['error'] = str(e)
            self.logger.error(f"Game {game_idx} error: {e}")

        return game_detail

    def compare_models(self, model_paths: List[str], num_games: int = 50) -> Dict[str, Any]:
        """比较多个模型的强度"""
        comparison_results = {
            'models': model_paths,
            'pairwise_results': {},
            'ranking': [],
            'evaluation_time': 0
        }

        start_time = time.time()

        # 两两比较
        for i, model1 in enumerate(model_paths):
            for j, model2 in enumerate(model_paths):
                if i >= j:  # 避免重复比较和自我比较
                    continue

                pair_key = f"{i}_vs_{j}"
                result = self.evaluate_model_strength(model1, model2, num_games)
                comparison_results['pairwise_results'][pair_key] = {
                    'model1_idx': i,
                    'model2_idx': j,
                    'model1_path': model1,
                    'model2_path': model2,
                    'win_rate': result.get('player1_win_rate', 0)
                }

        # 计算排名（简单基于胜率）
        model_scores = defaultdict(float)
        model_games = defaultdict(int)

        for pair_result in comparison_results['pairwise_results'].values():
            i, j = pair_result['model1_idx'], pair_result['model2_idx']
            win_rate = pair_result['win_rate']

            model_scores[i] += win_rate
            model_scores[j] += (1 - win_rate)
            model_games[i] += 1
            model_games[j] += 1

        # 计算平均分并排序
        final_scores = []
        for i in range(len(model_paths)):
            avg_score = model_scores[i] / model_games[i] if model_games[i] > 0 else 0
            final_scores.append((i, avg_score))

        final_scores.sort(key=lambda x: x[1], reverse=True)

        comparison_results['ranking'] = [
            {'model_idx': idx, 'model_path': model_paths[idx], 'score': score}
            for idx, score in final_scores
        ]

        comparison_results['evaluation_time'] = time.time() - start_time

        return comparison_results

    def save_evaluation_report(self, results: Dict[str, Any], filepath: str) -> None:
        """保存评估报告"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)

            report = {
                'timestamp': datetime.now().isoformat(),
                'evaluation_results': results,
                'evaluator_version': '1.0.0'
            }

            with open(filepath, 'w') as f:
                json.dump(report, f, indent=2)

            self.logger.info(f"Evaluation report saved to {filepath}")

        except Exception as e:
            self.logger.error(f"Failed to save evaluation report: {e}")