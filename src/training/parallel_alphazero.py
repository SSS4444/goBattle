"""
Parallel AlphaZero training strategy with efficient GPU utilization.
Integrates parallel MCTS (32-64 simulations) with batched neural network inference.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from collections import defaultdict, deque
import threading
import queue
import time
import logging
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import gc

from ..mcts.parallel_mcts import ParallelMCTSEngine
from ..model.batched_inference import BatchedNeuralNetwork, OptimizedBatchedNeuralNetwork
from ..game.engine import GoGame
from ..utils.config import Config


class ParallelAlphaZeroStrategy:
    """
    High-performance AlphaZero strategy with parallel MCTS and GPU batching.
    Optimized for 32-64 parallel simulations with efficient neural network evaluation.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device, config: Dict[str, Any]):
        """
        Initialize parallel AlphaZero strategy.

        Args:
            model: Neural network model
            device: Device to run on
            config: Configuration dictionary
        """
        self.model = model
        self.device = device
        self.config = config

        # Extract configuration
        self.board_size = config.get('board_size', 19)
        self.num_parallel = config.get('num_parallel', 48)  # 32-64 range
        self.batch_size = config.get('batch_size', 48)
        self.num_simulations = config.get('mcts_simulations', 800)
        self.c_puct = config.get('c_puct', 1.0)
        self.temperature = config.get('temperature', 1.0)
        self.temperature_threshold = config.get('temperature_threshold', 30)
        self.dirichlet_alpha = config.get('dirichlet_alpha', 0.3)
        self.dirichlet_frac = config.get('dirichlet_frac', 0.25)

        # Training configuration
        self.num_games_per_iteration = config.get('num_games', 50)
        self.replay_buffer_size = config.get('replay_buffer_size', 100000)
        self.learning_rate = config.get('learning_rate', 0.001)
        self.l2_regularization = config.get('reg_weight', 1e-4)

        # Initialize components
        self._init_components()

        # Data collection
        self.replay_buffer = deque(maxlen=self.replay_buffer_size)
        self.training_data_buffer = []
        self.game_generation_stats = []

        # Performance tracking
        self.iteration = 0
        self.total_games = 0
        self.training_stats = defaultdict(list)

        # Threading for data generation
        self.data_generation_queue = queue.Queue(maxsize=self.num_parallel * 2)
        self.data_generation_thread = None
        self.running = True

        logging.info(f"ParallelAlphaZeroStrategy initialized with {self.num_parallel} parallel simulations")

    def _init_components(self):
        """Initialize MCTS and neural network components."""
        # Create batched neural network
        nn_config = {
            'batch_size': self.batch_size,
            'max_batch_size': self.num_parallel,
            'max_wait_time': 0.05,
            'use_mixed_precision': True,
            'memory_efficient': True
        }

        self.batched_nn = OptimizedBatchedNeuralNetwork(
            self.model, self.device, **nn_config
        )

        # Create parallel MCTS engine
        mcts_config = {
            'num_parallel': self.num_parallel,
            'batch_size': self.batch_size,
            'c_puct': self.c_puct,
            'num_simulations': self.num_simulations,
            'dirichlet_alpha': self.dirichlet_alpha,
            'dirichlet_frac': self.dirichlet_frac,
            'virtual_loss': 1.0
        }

        self.parallel_mcts = ParallelMCTSEngine(
            self.model, self.device, batched_nn=self.batched_nn, **mcts_config
        )

    def on_training_start(self):
        """Called at the start of training."""
        logging.info("Starting parallel AlphaZero training")
        self.iteration = 0
        self._start_data_generation_thread()

    def on_training_end(self):
        """Called at the end of training."""
        logging.info("Parallel AlphaZero training completed")
        self.running = False
        self._shutdown_components()

    def _start_data_generation_thread(self):
        """Start background data generation thread."""
        self.data_generation_thread = threading.Thread(target=self._data_generation_worker)
        self.data_generation_thread.start()

    def _data_generation_worker(self):
        """Background worker for continuous data generation."""
        logging.debug("Data generation worker started")

        while self.running:
            try:
                # Check if we need more data
                if len(self.replay_buffer) < self.replay_buffer_size * 0.8:
                    # Generate batch of games
                    games_needed = min(
                        self.num_games_per_iteration // 4,
                        (self.replay_buffer_size - len(self.replay_buffer)) // 100
                    )

                    if games_needed > 0:
                        new_games = self._generate_game_batch(games_needed)
                        for game_data in new_games:
                            self.replay_buffer.extend(game_data)

                        logging.debug(f"Generated {len(new_games)} games, buffer size: {len(self.replay_buffer)}")

                time.sleep(0.1)  # Small delay to prevent busy waiting

            except Exception as e:
                logging.error(f"Data generation worker error: {e}")
                time.sleep(1.0)

    def generate_training_data(self, num_games: int) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """
        Generate training data using parallel self-play.

        Args:
            num_games: Number of games to generate

        Returns:
            List of (state, policy, value) tuples
        """
        logging.info(f"Generating {num_games} games with parallel self-play")

        start_time = time.time()

        # Use parallel game generation
        if num_games >= self.num_parallel:
            games_data = self._generate_parallel_games(num_games)
        else:
            games_data = self._generate_sequential_games(num_games)

        # Flatten game data
        training_data = []
        for game_data in games_data:
            training_data.extend(game_data)

        generation_time = time.time() - start_time
        games_per_second = num_games / generation_time

        logging.info(f"Generated {len(training_data)} positions from {num_games} games "
                    f"in {generation_time:.1f}s ({games_per_second:.1f} games/s)")

        # Update statistics
        self.total_games += num_games
        self.training_stats['games_per_second'].append(games_per_second)
        self.training_stats['positions_generated'].append(len(training_data))

        return training_data

    def _generate_parallel_games(self, num_games: int) -> List[List[Tuple[np.ndarray, np.ndarray, float]]]:
        """Generate games in parallel using process pool."""
        # Use process pool for true parallelism
        num_processes = min(mp.cpu_count(), num_games // 4, 8)
        games_per_process = num_games // num_processes
        remainder = num_games % num_processes

        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            futures = []

            for i in range(num_processes):
                # Distribute remainder games
                process_games = games_per_process + (1 if i < remainder else 0)
                if process_games > 0:
                    future = executor.submit(self._generate_game_batch_process, process_games, i)
                    futures.append(future)

            # Collect results
            all_games = []
            for future in futures:
                games = future.result()
                all_games.extend(games)

        return all_games

    def _generate_sequential_games(self, num_games: int) -> List[List[Tuple[np.ndarray, np.ndarray, float]]]:
        """Generate games sequentially (for small batches)."""
        all_games = []

        for i in range(num_games):
            game_data = self._play_selfplay_game()
            all_games.append(game_data)

            if (i + 1) % 10 == 0:
                logging.info(f"Generated {i + 1}/{num_games} games")

        return all_games

    def _generate_game_batch_process(self, num_games: int, process_id: int) -> List[List[Tuple[np.ndarray, np.ndarray, float]]]:
        """Generate a batch of games in a separate process."""
        # This would be called in a separate process
        games = []
        for i in range(num_games):
            game_data = self._play_selfplay_game()
            games.append(game_data)
        return games

        # 文件: src/training/parallel_alphazero.py

        # ... 在 _generate_sequential_games, _generate_parallel_games 等方法后面添加

    def _generate_game_batch(self, num_games: int) -> List[List[Tuple[np.ndarray, np.ndarray, float]]]:
        """
        Generates a batch of games, prioritizing parallel generation
        if the batch size is large enough. This is called by the background worker.
        """
        # 使用并行生成（ProcessPoolExecutor）来最大化CPU利用率，这可能需要额外的处理
        # 但为了简单，先使用现有的并行逻辑或顺序逻辑。

        if num_games >= 4:
            # 假设您想使用进程并行
            return self._generate_parallel_games(num_games)
        else:
            # 或者使用顺序生成
            return self._generate_sequential_games(num_games)
    def _play_selfplay_game(self) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """Play a single self-play game using parallel MCTS."""
        game = GoGame(self.board_size)
        game_history = []
        move_count = 0

        while not game.is_game_over() and move_count < self.board_size * self.board_size * 2:
            # Adjust temperature based on move count
            current_temp = self.temperature if move_count < self.temperature_threshold else 0.1

            # Get action probabilities using parallel MCTS
            state_tensor = self._state_to_tensor(game)
            state_info = {
                'board_size': self.board_size,
                'valid_moves': game.get_valid_moves(game.current_player),
                'current_player': game.current_player
            }

            # Use parallel search
            action_probs, value_estimate = self.parallel_mcts.search(game, current_temp)

            # Sample action
            if current_temp == 0:
                action = int(action_probs.argmax())
            else:
                action = int(np.random.choice(len(action_probs), p=action_probs))

            # Convert action to move
            row, col = action // self.board_size, action % self.board_size

            # Store training data
            game_history.append((
                state_tensor.cpu().numpy(),
                action_probs,
                value_estimate  # Will be updated with final result
            ))

            # Make move
            try:
                game.make_move(row, col)
                move_count += 1
            except:
                break  # Invalid move, end game

        # Determine game outcome
        winner = game.get_winner()
        final_score = game.calculate_score()

        # Update values in game history based on outcome
        final_history = []
        for state, policy, _ in game_history:
            # Value from perspective of current player at each state
            if winner == 0:  # Draw
                value = 0.0
            else:
                # Value is 1 if current player won, -1 if lost
                # This needs to be adjusted based on the actual state
                value = float(winner)

            final_history.append((state, policy, value))

        return final_history

    # def _state_to_tensor(self, game: GoGame) -> torch.Tensor:
    #     """Convert game state to tensor format."""
    #     board_state = game.get_board_state()
    #
    #     # Create 3-channel tensor: current player stones, opponent stones, player indicator
    #     current_player = game.current_player
    #     current_stones = (board_state == current_player).astype(np.float32)
    #     opponent_stones = (board_state == -current_player).astype(np.float32)
    #     player_indicator = np.full((self.board_size, self.board_size), current_player, dtype=np.float32)
    #
    #     # Stack channels
    #     state_tensor = np.stack([current_stones, opponent_stones, player_indicator], axis=0)
    #     return torch.FloatTensor(state_tensor)

    def _state_to_tensor(self, game: GoGame) -> torch.Tensor:
        """Convert game state to tensor format. ASSUMES GoGame.get_board_state()
        returns the COMPLETE N-channel state (e.g., 3x19x19) as a NumPy array."""

        # 1. 直接获取状态张量
        board_state = game.get_board_state()

        # 🌟 关键检查：如果 board_state 已经是 N-channel 格式 (例如 3x19x19)，
        # 那么下面的代码就是多余的，并且导致了 3x3x19x19 的错误形状。

        # 检查 board_state 是否是 N x N 数组 (旧格式)
        if board_state.ndim == 2 and board_state.shape == (self.board_size, self.board_size):
            # 这是旧的、单通道的 Go 棋盘格式，需要创建通道

            current_player = game.current_player
            current_stones = (board_state == current_player).astype(np.float32)
            opponent_stones = (board_state == -current_player).astype(np.float32)
            player_indicator = np.full((self.board_size, self.board_size), current_player, dtype=np.float32)

            # 堆叠通道
            state_tensor_np = np.stack([current_stones, opponent_stones, player_indicator], axis=0)

        elif board_state.ndim == 3 and board_state.shape == (3, self.board_size, self.board_size):
            # 2. 如果它已经是 3x19x19 的张量，则直接使用它
            state_tensor_np = board_state.astype(np.float32)

        else:
            # 3. 形状不匹配，抛出错误
            raise ValueError(
                f"GoGame.get_board_state() returned an array with unexpected shape: {board_state.shape}. "
                f"Expected (N, N) for raw board or (3, N, N) for pre-processed state."
            )

        # 转换为 PyTorch Tensor
        return torch.FloatTensor(state_tensor_np)
    def train_epoch(self, optimizer, policy_loss_fn) -> Dict[str, float]:
        """
        Train for one epoch using collected data.

        Args:
            optimizer: PyTorch optimizer
            policy_loss_fn: Policy loss function

        Returns:
            Training metrics dictionary
        """
        if not self.replay_buffer:
            logging.warning("No training data in replay buffer")
            return {'total_loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}

        # Sample batch from replay buffer
        batch_size = min(self.batch_size * 4, len(self.replay_buffer))
        batch_indices = np.random.choice(len(self.replay_buffer), batch_size, replace=False)
        batch_data = [self.replay_buffer[i] for i in batch_indices]

        # Prepare batch
        states = torch.FloatTensor(np.array([data[0] for data in batch_data])).to(self.device)
        target_policies = torch.FloatTensor(np.array([data[1] for data in batch_data])).to(self.device)
        target_values = torch.FloatTensor(np.array([data[2] for data in batch_data])).unsqueeze(1).to(self.device)

        # Forward pass
        policy_logits, value_logits = self.model(states)

        # Calculate losses
        policy_loss = policy_loss_fn(policy_logits, target_policies)
        value_loss = F.mse_loss(value_logits, target_values)

        # Add L2 regularization
        l2_loss = 0.0
        for param in self.model.parameters():
            l2_loss += torch.norm(param)
        l2_loss = self.l2_regularization * l2_loss

        total_loss = policy_loss + value_loss + l2_loss

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        optimizer.step()

        # Return metrics
        return {
            'total_loss': total_loss.item(),
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'l2_loss': l2_loss.item() if isinstance(l2_loss, torch.Tensor) else l2_loss
        }

    def set_epoch(self, epoch: int):
        """Set current training epoch."""
        self.iteration = epoch

    def get_state_dict(self) -> Dict[str, Any]:
        """Get strategy state for checkpointing."""
        return {
            'iteration': self.iteration,
            'total_games': self.total_games,
            'replay_buffer_size': len(self.replay_buffer),
            'training_stats': dict(self.training_stats),
            'parallel_mcts_stats': self.parallel_mcts.get_statistics(),
            'batched_nn_stats': self.batched_nn.get_statistics()
        }

    def evaluate_against_random(self, num_games: int = 100) -> Dict[str, float]:
        """Evaluate current model against random player."""
        wins = 0
        losses = 0
        draws = 0

        for game_idx in range(num_games):
            game = GoGame(self.board_size)

            while not game.is_game_over():
                if game.current_player == 1:  # AI player
                    # Use parallel MCTS with reduced simulations for evaluation
                    action_probs, _ = self.parallel_mcts.search(game, temperature=0.1)
                    action = int(action_probs.argmax())
                else:  # Random player
                    valid_moves = game.get_valid_moves(game.current_player)
                    if valid_moves:
                        action = np.random.choice(len(valid_moves))
                        action = valid_moves[action][0] * self.board_size + valid_moves[action][1]
                    else:
                        action = 0

                # Convert and make move
                row, col = action // self.board_size, action % self.board_size
                try:
                    game.make_move(row, col)
                except:
                    break

            # Determine outcome
            winner = game.get_winner()
            if winner == 1:  # AI wins
                wins += 1
            elif winner == -1:  # AI loses
                losses += 1
            else:
                draws += 1

        win_rate = wins / num_games if num_games > 0 else 0.0

        return {
            'win_rate': win_rate,
            'wins': wins,
            'losses': losses,
            'draws': draws
        }

    def _shutdown_components(self):
        """Shutdown parallel components."""
        if hasattr(self, 'parallel_mcts'):
            self.parallel_mcts.shutdown()

        if hasattr(self, 'batched_nn'):
            self.batched_nn.shutdown()

        self.running = False

        if self.data_generation_thread and self.data_generation_thread.is_alive():
            self.data_generation_thread.join(timeout=2.0)

        logging.info("ParallelAlphaZeroStrategy components shutdown complete")

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get comprehensive performance metrics."""
        mcts_stats = self.parallel_mcts.get_statistics()
        nn_stats = self.batched_nn.get_statistics()

        return {
            'iteration': self.iteration,
            'total_games': self.total_games,
            'replay_buffer_size': len(self.replay_buffer),
            'mcts_performance': mcts_stats,
            'neural_network_performance': nn_stats,
            'games_per_second': np.mean(self.training_stats.get('games_per_second', [0])),
            'positions_generated': sum(self.training_stats.get('positions_generated', [0]))
        }