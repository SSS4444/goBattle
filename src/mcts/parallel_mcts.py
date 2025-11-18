"""
Parallel Monte Carlo Tree Search implementation with virtual loss
for efficient GPU batching in AlphaZero training.

Supports 32-64 parallel MCTS simulations with neural network batching.
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Optional, Dict, Any, Tuple, Set
from collections import defaultdict
import threading
import queue
import time
from dataclasses import dataclass
import logging

from .mcts import MCTSNode, MCTSTree


@dataclass
class VirtualLossState:
    """Tracks virtual loss for parallel simulations."""
    node: MCTSNode
    virtual_loss_applied: bool = False
    virtual_loss_value: float = 1.0


@dataclass
class SimulationRequest:
    """Request for a single MCTS simulation."""
    simulation_id: int
    root_state: Any
    search_path: List[MCTSNode]
    status: str = "running"  # running, waiting_eval, completed, failed
    result: Optional[Tuple[np.ndarray, float]] = None
    error: Optional[Exception] = None


class ParallelMCTSEngine:
    """
    Parallel MCTS engine supporting 32-64 concurrent simulations
    with virtual loss for conflict resolution and GPU batching.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device,
                 batched_nn=None, num_parallel: int = 48, batch_size: int = 48,
                 c_puct: float = 1.0, num_simulations: int = 800,
                 dirichlet_alpha: float = 0.3, dirichlet_frac: float = 0.25,
                 virtual_loss: float = 1.0, max_waiting_time: float = 0.1):
        """
        Initialize parallel MCTS engine.

        Args:
            model: Neural network model for evaluation
            device: Device to run on
            batched_nn: Optional external BatchedNeuralNetwork instance
            num_parallel: Number of parallel simulations (32-64)
            batch_size: Batch size for neural network inference
            c_puct: PUCT exploration constant
            num_simulations: Total simulations per search
            dirichlet_alpha: Dirichlet noise parameter
            dirichlet_frac: Fraction of Dirichlet noise
            virtual_loss: Virtual loss value for parallel conflicts
            max_waiting_time: Max time to wait for batch collection
        """
        self.model = model
        self.device = device
        self.batched_nn = batched_nn  # External batched neural network
        self.num_parallel = num_parallel  # 32-64 range
        self.batch_size = batch_size
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_frac = dirichlet_frac
        self.virtual_loss = virtual_loss
        self.max_waiting_time = max_waiting_time

        # Thread-safe data structures
        self.evaluation_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.active_simulations: Dict[int, SimulationRequest] = {}
        self.virtual_loss_states: Dict[MCTSNode, int] = defaultdict(int)

        # Thread synchronization
        self.virtual_loss_lock = threading.Lock()
        self.simulation_lock = threading.Lock()

        # Threading control
        self.running = True
        self.simulation_counter = 0
        self.iteration = 0  # Search iteration counter for logging
        self.evaluation_batch_thread = None
        self.simulation_threads = []

        # Statistics
        self.stats = {
            'total_simulations': 0,
            'batched_evaluations': 0,
            'average_batch_size': 0.0,
            'gpu_utilization': 0.0,
            'external_nn_usage': 0,
            'fallback_evaluations': 0,
            'virtual_loss_conflicts': 0,
            'thread_safety_locks': 0,
            'search_time_total': 0.0
        }

        # Start background threads
        self._start_background_threads()

        logging.info(f"ParallelMCTSEngine initialized with {num_parallel} parallel simulations")

    def _start_background_threads(self):
        """Start background threads for batch processing."""
        # Only start internal evaluation batch processing thread if not using external BatchedNeuralNetwork
        if self.batched_nn is None:
            self.evaluation_batch_thread = threading.Thread(target=self._evaluation_batch_processor)
            self.evaluation_batch_thread.start()

        # Simulation worker threads
        num_workers = min(self.num_parallel // 4, 8)  # 4-8 worker threads
        for i in range(num_workers):
            worker_thread = threading.Thread(target=self._simulation_worker, args=(i,))
            worker_thread.start()
            self.simulation_threads.append(worker_thread)

    def search(self, root_state, temperature: float = 1.0) -> Tuple[np.ndarray, float]:
        """
        Perform parallel MCTS search from root state.

        Args:
            root_state: Root game state
            temperature: Temperature for action selection

        Returns:
            Tuple of (action_probabilities, value_estimate)
        """
        start_time = time.time()
        self.iteration += 1  # Increment search iteration counter

        # Create root node
        root = MCTSNode(root_state)

        # Add Dirichlet noise to root
        self._add_dirichlet_noise(root)

        # Launch parallel simulations
        completed_simulations = 0
        active_count = 0

        while completed_simulations < self.num_simulations:
            # Launch new simulations up to parallel limit
            while active_count < self.num_parallel and completed_simulations + active_count < self.num_simulations:
                with self.simulation_lock:
                    sim_id = self.simulation_counter
                    self.simulation_counter += 1

                # Create simulation request
                request = SimulationRequest(
                    simulation_id=sim_id,
                    root_state=root_state,
                    search_path=[root]
                )

                with self.simulation_lock:
                    self.active_simulations[sim_id] = request
                self.evaluation_queue.put(request)
                active_count += 1

            # Process completed simulations
            try:
                completed_request = self.result_queue.get(timeout=0.01)
                if completed_request.status == "completed":
                    completed_simulations += 1
                    active_count -= 1
                    self.stats['total_simulations'] += 1
                elif completed_request.status == "failed":
                    active_count -= 1
                    logging.warning(f"Simulation {completed_request.simulation_id} failed: {completed_request.error}")
            except queue.Empty:
                continue

        # Calculate statistics
        search_time = time.time() - start_time
        self.stats['search_time_total'] += search_time
        self._update_statistics(search_time)

        # Return results
        action_probs = root.get_action_probabilities(temperature)
        value_estimate = root.value()

        logging.debug(f"Parallel search completed: {self.num_simulations} simulations in {search_time:.3f}s")

        return action_probs, value_estimate

    def _simulation_worker(self, worker_id: int):
        """Worker thread for parallel MCTS simulations."""
        logging.debug(f"Simulation worker {worker_id} started")

        while self.running:
            try:
                # Get simulation request
                request = self.evaluation_queue.get(timeout=0.1)

                if request.status != "running":
                    continue

                # Perform simulation
                self._perform_simulation(request)

                # Put result back
                self.result_queue.put(request)

            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Simulation worker {worker_id} error: {e}")
                if 'request' in locals():
                    request.status = "failed"
                    request.error = e
                    self.result_queue.put(request)

    def _perform_simulation(self, request: SimulationRequest):
        """Perform a single MCTS simulation with virtual loss."""
        try:
            node = request.search_path[-1]

            # Selection phase with virtual loss
            while not node.is_leaf() and node.children:
                # Select child considering virtual loss
                best_action, best_child = self._select_child_with_virtual_loss(node)

                # Apply virtual loss to prevent conflicts
                self._apply_virtual_loss(best_child)
                request.search_path.append(best_child)
                node = best_child

            # Expansion and evaluation
            if not node.state.is_game_over():
                # Batch evaluation for efficiency
                policy_probs, value_estimate = self._evaluate_state_batched(node.state)

                # Expand node
                node.expand(policy_probs, value_estimate)

                # Backup with virtual loss removal
                self._backup_value_with_virtual_loss(request.search_path, value_estimate)
            else:
                # Terminal node
                outcome = node.state.get_winner()
                self._backup_value_with_virtual_loss(request.search_path, outcome)

            request.status = "completed"

        except Exception as e:
            request.status = "failed"
            request.error = e

    def _select_child_with_virtual_loss(self, node: MCTSNode) -> Tuple[int, MCTSNode]:
        """Select child considering virtual loss for parallel simulations."""
        if not node.children:
            raise ValueError("No children to select from")

        best_action = None
        best_child = None
        best_score = float('-inf')

        for action, child in node.children.items():
            # Calculate UCT score with virtual loss adjustment
            base_score = child.uct_score(self.c_puct)
            with self.virtual_loss_lock:
                virtual_loss_penalty = self.virtual_loss * self.virtual_loss_states[child]
            adjusted_score = base_score - virtual_loss_penalty

            if adjusted_score > best_score:
                best_score = adjusted_score
                best_action = action
                best_child = child

        return best_action, best_child

    def _apply_virtual_loss(self, node: MCTSNode):
        """Apply virtual loss to node during parallel simulation."""
        self.stats['thread_safety_locks'] += 1
        with self.virtual_loss_lock:
            self.virtual_loss_states[node] += 1
            if self.virtual_loss_states[node] > 1:
                self.stats['virtual_loss_conflicts'] += 1

    def _remove_virtual_loss(self, node: MCTSNode):
        """Remove virtual loss from node after simulation completion."""
        with self.virtual_loss_lock:
            if self.virtual_loss_states[node] > 0:
                self.virtual_loss_states[node] -= 1

    def _backup_value_with_virtual_loss(self, search_path: List[MCTSNode], value: float):
        """Backup value and remove virtual loss from search path."""
        # Remove virtual loss from all nodes in path
        for node in search_path:
            self._remove_virtual_loss(node)

        # Standard backup
        if search_path:
            search_path[-1].backup(value)

    def _evaluate_state_batched(self, state) -> Tuple[np.ndarray, float]:
        """Evaluate state using batched neural network inference."""
        # Prepare state tensor
        state_array = state.get_board_state()
        state_tensor = torch.FloatTensor(state_array).unsqueeze(0)

        # Use external BatchedNeuralNetwork if available
        if self.batched_nn is not None:
            return self._external_batched_evaluation(state_tensor, state)
        else:
            # Fall back to internal batch processing
            return self._internal_batched_evaluation(state_tensor, state)

    def _external_batched_evaluation(self, state_tensor: torch.Tensor, state) -> Tuple[np.ndarray, float]:
        """Use external BatchedNeuralNetwork for evaluation."""
        self.stats['external_nn_usage'] += 1
        try:
            # Prepare state info for the batched neural network
            state_info = {
                'board_size': state.board_size if hasattr(state, 'board_size') else 19,
                'valid_moves': state.get_valid_moves(state.current_player) if hasattr(state, 'get_valid_moves') else None,
                'current_player': state.current_player if hasattr(state, 'current_player') else 1
            }

            # Use synchronous evaluation for simplicity in MCTS context
            policy_probs, value_estimate = self.batched_nn.evaluate_sync(state_tensor, state_info)

            return policy_probs, value_estimate

        except Exception as e:
            logging.error(f"External batched evaluation failed: {e}")
            self.stats['fallback_evaluations'] += 1
            # Fall back to single evaluation
            return self._single_nn_evaluation(state_tensor, state)

    def _internal_batched_evaluation(self, state_tensor: torch.Tensor, state) -> Tuple[np.ndarray, float]:
        """Internal batched evaluation (legacy fallback)."""
        # For now, fall back to single evaluation
        # The internal batch processing could be implemented here if needed
        return self._single_nn_evaluation(state_tensor, state)

    def _single_nn_evaluation(self, state_tensor: torch.Tensor, state) -> Tuple[np.ndarray, float]:
        """Single neural network evaluation (fallback)."""
        state_tensor = state_tensor.to(self.device)

        with torch.no_grad():
            policy_logits, value_logit = self.model(state_tensor)

        # Convert to numpy
        policy_logits = policy_logits.cpu().numpy()[0]
        value_estimate = torch.tanh(value_logit).cpu().numpy()[0]

        # Mask illegal moves and apply softmax
        policy_probs = self._process_policy_logits(policy_logits, state)

        return policy_probs, float(value_estimate)


    def _process_policy_logits(self, policy_logits: np.ndarray, state) -> np.ndarray:
        """Process policy logits: mask illegal moves and apply softmax."""
        # Mask illegal moves
        valid_moves = state.get_valid_moves(state.current_player)
        mask = np.zeros_like(policy_logits)

        for move in valid_moves:
            if move != (-1, -1):  # Skip pass move
                move_idx = move[0] * state.board_size + move[1]
                mask[move_idx] = 1.0

        # Apply mask and softmax
        policy_logits = policy_logits * mask + (1 - mask) * -1e8
        policy_probs = F.softmax(torch.tensor(policy_logits), dim=0).numpy()

        return policy_probs

    def _evaluation_batch_processor(self):
        """Background thread for batched neural network evaluation."""
        logging.debug("Evaluation batch processor started")

        while self.running:
            batch_states = []
            batch_callbacks = []

            # Collect batch with timeout
            try:
                # Wait for first evaluation request
                first_request = self.evaluation_queue.get(timeout=0.1)

                if first_request.status == "waiting_eval":
                    state_tensor = torch.FloatTensor(first_request.state.get_board_state()).unsqueeze(0)
                    batch_states.append(state_tensor)
                    batch_callbacks.append(first_request)

                    # Collect more requests up to batch size
                    deadline = time.time() + self.max_waiting_time
                    while len(batch_states) < self.batch_size and time.time() < deadline:
                        try:
                            request = self.evaluation_queue.get_nowait()
                            if request.status == "waiting_eval":
                                state_tensor = torch.FloatTensor(request.state.get_board_state()).unsqueeze(0)
                                batch_states.append(state_tensor)
                                batch_callbacks.append(request)
                        except queue.Empty:
                            break

            except queue.Empty:
                continue

            if batch_states:
                # Process batch
                try:
                    batch_tensor = torch.cat(batch_states, dim=0).to(self.device)

                    with torch.no_grad():
                        policy_logits_batch, value_logits_batch = self.model(batch_tensor)

                    # Send results back to individual requests
                    for i, callback in enumerate(batch_callbacks):
                        policy_logits = policy_logits_batch[i].cpu().numpy()
                        value_logit = value_logits_batch[i].cpu().numpy()
                        value_estimate = float(torch.tanh(torch.tensor(value_logit)).numpy())

                        # Process policy
                        policy_probs = self._process_policy_logits(policy_logits, callback.state)

                        callback.result = (policy_probs, value_estimate)
                        callback.status = "evaluated"

                    self.stats['batched_evaluations'] += 1
                    self.stats['average_batch_size'] = (
                        (self.stats['average_batch_size'] * (self.stats['batched_evaluations'] - 1) + len(batch_states)) /
                        self.stats['batched_evaluations']
                    )

                except Exception as e:
                    logging.error(f"Batch evaluation error: {e}")
                    for callback in batch_callbacks:
                        callback.status = "failed"
                        callback.error = e

    def _add_dirichlet_noise(self, root: MCTSNode):
        """Add Dirichlet noise to root node."""
        if not root.is_expanded:
            return

        legal_moves = root.state.get_valid_moves(root.state.current_player)
        num_legal = len(legal_moves)

        if num_legal == 0:
            return

        # Generate Dirichlet noise
        noise = np.random.dirichlet([self.dirichlet_alpha] * num_legal)

        # Apply noise to legal moves
        for i, move in enumerate(legal_moves):
            if move in root.children:
                child = root.children[move]
                child.prior = (1 - self.dirichlet_frac) * child.prior + self.dirichlet_frac * noise[i]

    def _update_statistics(self, search_time: float):
        """Update performance statistics."""
        simulations_per_second = self.num_simulations / search_time

        # GPU utilization based on simulation rate vs theoretical maximum
        theoretical_max = self.num_parallel * 100  # 100 sims/sec per parallel thread
        self.stats['gpu_utilization'] = min(1.0, simulations_per_second / theoretical_max)

        # Log comprehensive metrics
        if self.iteration % 10 == 0:  # Log every 10 searches
            logging.info(f"ParallelMCTS Stats - ExternalNN: {self.stats['external_nn_usage']}, "
                        f"Fallbacks: {self.stats['fallback_evaluations']}, "
                        f"VL Conflicts: {self.stats['virtual_loss_conflicts']}, "
                        f"Thread Locks: {self.stats['thread_safety_locks']}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get performance statistics."""
        return self.stats.copy()

    def shutdown(self):
        """Shutdown the parallel engine."""
        self.running = False

        # Wait for threads to complete
        if self.batched_nn is None and self.evaluation_batch_thread and self.evaluation_batch_thread.is_alive():
            # Only wait for internal batch thread if not using external BatchedNeuralNetwork
            self.evaluation_batch_thread.join()

        for thread in self.simulation_threads:
            if thread.is_alive():
                thread.join()

        logging.info("ParallelMCTSEngine shutdown complete")