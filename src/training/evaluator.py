"""
Evaluator system for AlphaZero training.
Implements model evaluation against gatekeeper and early stopping.
"""

import torch
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import time
import json
import os
from collections import deque

from ..game.engine import GoGame
from ..model.inference import ONNXInference
from ..utils.logger import log_evaluation_metrics


class Evaluator:
    """
    Evaluates model performance against gatekeeper and manages model promotion.
    """

    def __init__(self, config: Dict[str, Any], logger=None):
        """
        Initialize evaluator.

        Args:
            config: Configuration with evaluation parameters
            logger: Logger instance for metrics
        """
        self.config = config
        self.logger = logger

        # Evaluation parameters
        self.num_evaluation_games = config.get('num_evaluation_games', 100)
        self.win_threshold = config.get('win_threshold', 0.55)  # 55% win rate required
        self.evaluation_interval = config.get('evaluation_interval', 50)  # epochs
        self.early_stopping_patience = config.get('early_stopping_patience', 10)
        self.board_size = config.get('board_size', 19)

        # Gatekeeper model (current best)
        self.gatekeeper_path = None
        self.gatekeeper_model = None

        # Evaluation state
        self.evaluation_count = 0
        self.no_improvement_count = 0
        self.current_best_win_rate = 0.0
        self.evaluation_history = deque(maxlen=100)

        # Performance tracking
        self.model_promotions = 0
        self.total_evaluations = 0

    def set_gatekeeper(self, model_path: str, model: torch.nn.Module):
        """
        Set the gatekeeper model for evaluation.

        Args:
            model_path: Path to gatekeeper model
            model: Gatekeeper model
        """
        self.gatekeeper_path = model_path
        self.gatekeeper_model = model
        print(f"设置守门员模型: {model_path}")

    def evaluate(self, candidate_model: torch.nn.Module, candidate_path: str) -> Dict[str, Any]:
        """
        Evaluate candidate model against gatekeeper.

        Args:
            candidate_model: Model to evaluate
            candidate_path: Path to candidate model

        Returns:
            Evaluation results dictionary
        """
        print(f"开始评估模型: {candidate_path}")
        self.total_evaluations += 1

        # If no gatekeeper exists, promote this model automatically
        if self.gatekeeper_model is None:
            print("没有守门员模型，自动提升为新守门员")
            self._promote_model(candidate_path, candidate_model, 1.0)
            return {
                'win_rate': 1.0,
                'games_played': 0,
                'promoted': True,
                'reason': 'no_gatekeeper'
            }

        # Play evaluation games
        start_time = time.time()
        results = self._play_evaluation_games(candidate_model, self.gatekeeper_model)
        evaluation_time = time.time() - start_time

        # Calculate win rate
        wins = sum(1 for r in results if r > 0)
        win_rate = wins / len(results)
        print(f"评估完成: {wins}/{len(results)} 胜 ({win_rate:.1%}) 用时 {evaluation_time:.1f}s")

        # Log metrics
        metrics = {
            'win_rate_vs_gatekeeper': win_rate,
            'games_played': len(results),
            'evaluation_time': evaluation_time
        }

        if self.logger:
            self.logger.log_scalar('Performance/Win_Rate_vs_Gatekeeper', win_rate,
                                 self.evaluation_count, step_type='evaluation')

        # Check for promotion
        promoted = self._check_promotion(win_rate, candidate_path, candidate_model)

        # Update evaluation history
        self.evaluation_history.append({
            'evaluation_count': self.evaluation_count,
            'win_rate': win_rate,
            'promoted': promoted,
            'timestamp': time.time()
        })

        self.evaluation_count += 1

        return {
            'win_rate': win_rate,
            'games_played': len(results),
            'promoted': promoted,
            'metrics': metrics
        }

    def _play_evaluation_games(self, model1: torch.nn.Module, model2: torch.nn.Module) -> List[float]:
        """
        Play evaluation games between two models.

        Args:
            model1: First model (candidate)
            model2: Second model (gatekeeper)

        Returns:
            List of game results (1 for model1 win, 0 for loss, 0.5 for draw)
        """
        results = []

        # Play games with alternating colors
        for game_idx in range(self.num_evaluation_games):
            # Alternate who plays first
            if game_idx % 2 == 0:
                result = self._play_single_game(model1, model2, f"游戏 {game_idx + 1}")
            else:
                result = -self._play_single_game(model2, model1, f"游戏 {game_idx + 1}")

            results.append(result)

            if (game_idx + 1) % 20 == 0:
                current_win_rate = sum(1 for r in results if r > 0) / len(results)
                print(f"  进度: {game_idx + 1}/{self.num_evaluation_games}, 当前胜率: {current_win_rate:.1%}")

        return results

    def _play_single_game(self, black_model: torch.nn.Module, white_model: torch.nn.Module,
                         game_name: str = "") -> float:
        """
        Play a single game between two models.

        Args:
            black_model: Model playing black
            white_model: Model playing white
            game_name: Name for the game (for logging)

        Returns:
            Game result (1 for black win, -1 for white win, 0 for draw)
        """
        game = GoGame(board_size=self.board_size)
        max_moves = self.board_size * self.board_size * 2  # Prevent infinite games

        for move_count in range(max_moves):
            if game.is_game_over():
                break

            current_model = black_model if game.current_player == 1 else white_model

            # Get model prediction
            state_tensor = torch.FloatTensor(game.get_board_state()).unsqueeze(0)
            with torch.no_grad():
                policy_logits, _ = current_model(state_tensor)

            # Select move (temperature = 0 for deterministic play)
            policy_probs = torch.softmax(policy_logits, dim=1)
            action = torch.argmax(policy_probs, dim=1).item()

            # Make move
            if not game.make_move(action):
                # Invalid move - should not happen with proper model
                print(f"警告: 模型选择了非法动作 {action}")
                # Try next best move
                for i in torch.argsort(policy_probs[0], descending=True)[1:]:
                    if game.make_move(i.item()):
                        action = i.item()
                        break
                else:
                    # No valid moves - pass
                    if not game.make_move(self.board_size * self.board_size):  # Pass move
                        break

        # Determine game result
        if game.is_game_over():
            winner = game.get_winner()
            if winner == 1:  # Black wins
                return 1.0
            elif winner == -1:  # White wins
                return -1.0
            else:  # Draw (rare in Go)
                return 0.0
        else:
            # Game exceeded max moves - consider it a draw
            print(f"警告: {game_name} 超过最大步数限制")
            return 0.0

    def _check_promotion(self, win_rate: float, candidate_path: str, candidate_model: torch.nn.Module) -> bool:
        """
        Check if candidate model should be promoted to gatekeeper.

        Args:
            win_rate: Win rate against current gatekeeper
            candidate_path: Path to candidate model
            candidate_model: Candidate model

        Returns:
            True if model was promoted
        """
        if win_rate >= self.win_threshold:
            print(f"模型提升！胜率 {win_rate:.1%} >= 阈值 {self.win_threshold:.1%}")
            self._promote_model(candidate_path, candidate_model, win_rate)
            return True
        else:
            print(f"模型未提升。胜率 {win_rate:.1%} < 阈值 {self.win_threshold:.1%}")
            self.no_improvement_count += 1
            return False

    def _promote_model(self, model_path: str, model: torch.nn.Module, win_rate: float):
        """
        Promote model to gatekeeper.

        Args:
            model_path: Path to promoted model
            model: Promoted model
            win_rate: Win rate that achieved promotion
        """
        self.gatekeeper_path = model_path
        self.gatekeeper_model = model
        self.current_best_win_rate = win_rate
        self.no_improvement_count = 0
        self.model_promotions += 1

        print(f"模型已提升为新的守门员: {model_path}")
        print(f"当前最佳胜率: {win_rate:.1%}")

        # Log promotion event
        if self.logger:
            self.logger.log_text("Evaluation/ModelPromotion",
                               f"Model promoted to gatekeeper: {model_path} (win_rate: {win_rate:.1%})",
                               step=self.evaluation_count, step_type='evaluation')

    def should_stop_early(self) -> bool:
        """
        Check if training should stop early due to lack of improvement.

        Returns:
            True if training should stop
        """
        if self.no_improvement_count >= self.early_stopping_patience:
            print(f"早停触发: {self.no_improvement_count} 次评估无改进 (耐心: {self.early_stopping_patience})")
            return True
        return False

    def get_evaluation_summary(self) -> Dict[str, Any]:
        """
        Get summary of evaluation history.

        Returns:
            Dictionary with evaluation statistics
        """
        if not self.evaluation_history:
            return {}

        win_rates = [eval['win_rate'] for eval in self.evaluation_history]
        promotions = sum(1 for eval in self.evaluation_history if eval['promoted'])

        return {
            'total_evaluations': self.total_evaluations,
            'model_promotions': self.model_promotions,
            'average_win_rate': np.mean(win_rates),
            'best_win_rate': max(win_rates) if win_rates else 0.0,
            'recent_win_rate': np.mean(win_rates[-10:]) if len(win_rates) >= 10 else np.mean(win_rates),
            'promotion_rate': promotions / len(self.evaluation_history) if self.evaluation_history else 0.0
        }

    def save_evaluation_history(self, filepath: str):
        """Save evaluation history to file."""
        history_data = {
            'evaluation_history': list(self.evaluation_history),
            'summary': self.get_evaluation_summary(),
            'config': self.config,
            'gatekeeper_path': self.gatekeeper_path,
            'current_best_win_rate': self.current_best_win_rate
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(history_data, f, indent=2, ensure_ascii=False)

        print(f"评估历史已保存: {filepath}")

    def load_evaluation_history(self, filepath: str):
        """Load evaluation history from file."""
        if not os.path.exists(filepath):
            print(f"评估历史文件不存在: {filepath}")
            return

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                history_data = json.load(f)

            self.evaluation_history = deque(history_data.get('evaluation_history', []),
                                          maxlen=100)
            self.current_best_win_rate = history_data.get('current_best_win_rate', 0.0)
            self.gatekeeper_path = history_data.get('gatekeeper_path')

            print(f"评估历史已加载: {filepath}")
            print(f"当前最佳胜率: {self.current_best_win_rate:.1%}")

        except Exception as e:
            print(f"加载评估历史失败: {e}")


class ModelComparator:
    """
    Utility for comparing different model versions.
    """

    def __init__(self, board_size: int = 19):
        """
        Initialize model comparator.

        Args:
            board_size: Board size for games
        """
        self.board_size = board_size

    def compare_models(self, model1: torch.nn.Module, model2: torch.nn.Module,
                      num_games: int = 100) -> Dict[str, Any]:
        """
        Compare two models in head-to-head matches.

        Args:
            model1: First model
            model2: Second model
            num_games: Number of games to play

        Returns:
            Comparison results
        """
        evaluator = Evaluator({'num_evaluation_games': num_games, 'board_size': self.board_size})

        # Play games with model1 as candidate, model2 as gatekeeper
        results1 = evaluator._play_evaluation_games(model1, model2)
        win_rate1 = sum(1 for r in results1 if r > 0) / len(results1)

        # Play games with model2 as candidate, model1 as gatekeeper
        results2 = evaluator._play_evaluation_games(model2, model1)
        win_rate2 = sum(1 for r in results2 if r > 0) / len(results2)

        return {
            'model1_vs_model2': win_rate1,
            'model2_vs_model1': win_rate2,
            'overall_advantage': (win_rate1 - win_rate2) / 2 + 0.5,
            'total_games': num_games * 2
        }