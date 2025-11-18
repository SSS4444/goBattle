"""
Monte Carlo Tree Search implementation for AlphaZero.
Supports parallel simulations and GPU batching for efficient inference.
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Optional, Dict, Any, Tuple
from collections import defaultdict
import threading
import queue
import time


class MCTSNode:
    """
    Node in the MCTS search tree.
    """

    def __init__(self, state, parent: Optional['MCTSNode'] = None,
                 action: Optional[int] = None, prior: float = 0.0):
        """
        Initialize MCTS node.

        Args:
            state: Game state at this node
            parent: Parent node
            action: Action that led to this node
            prior: Prior probability from policy network
        """
        self.state = state
        self.parent = parent
        self.action = action
        self.prior = prior

        self.visit_count = 0
        self.value_sum = 0.0
        self.children: Dict[int, MCTSNode] = {}

        # For expanded nodes
        self.is_expanded = False
        self.policy_probs = None
        self.value_estimate = 0.0

    def is_leaf(self) -> bool:
        """Check if node is a leaf (not expanded)."""
        return not self.is_expanded

    def is_root(self) -> bool:
        """Check if node is root."""
        return self.parent is None

    def value(self) -> float:
        """Get average value of node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def uct_score(self, c_puct: float = 1.0) -> float:
        """
        Calculate UCT score for node selection.

        Args:
            c_puct: Exploration constant

        Returns:
            UCT score
        """
        if self.visit_count == 0:
            return float('inf')

        # Q value (exploitation)
        q_value = self.value()

        # U value (exploration)
        if self.parent and self.parent.visit_count > 0:
            u_value = c_puct * self.prior * math.sqrt(self.parent.visit_count) / (1 + self.visit_count)
        else:
            u_value = c_puct * self.prior

        return q_value + u_value

    def select_child(self, c_puct: float = 1.0) -> Tuple[int, 'MCTSNode']:
        """
        Select child with highest UCT score.

        Returns:
            Tuple of (action, child_node)
        """
        if not self.children:
            raise ValueError("No children to select from")

        best_action = None
        best_child = None
        best_score = float('-inf')

        for action, child in self.children.items():
            score = child.uct_score(c_puct)
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child

    def expand(self, policy_probs: np.ndarray, value_estimate: float):
        """
        Expand node with policy probabilities and value estimate.

        Args:
            policy_probs: Policy probabilities for all legal actions
            value_estimate: Value estimate from neural network
        """
        self.is_expanded = True
        self.policy_probs = policy_probs.copy()
        self.value_estimate = value_estimate

        # Create children for all legal actions
        valid_moves = self.state.get_valid_moves(self.state.current_player)
        for move in valid_moves:
            if move != (-1, -1):  # Skip pass move
                action = move[0] * self.state.board_size + move[1]  # Convert to flat index
                if policy_probs[action] > 0:  # Only expand actions with non-zero probability
                    child = MCTSNode(
                        state=self.state.copy(),
                        parent=self,
                        action=action,
                        prior=policy_probs[action]
                    )
                    self.children[action] = child

    def backup(self, value: float):
        """
        Backup value estimate through path to root.

        Args:
            value: Value to backup
        """
        self.visit_count += 1
        self.value_sum += value

        if self.parent:
            # Flip value for opponent's perspective
            self.parent.backup(-value)

    def get_visit_counts(self, board_size: int) -> np.ndarray:
        """
        Get visit counts for all possible actions.

        Args:
            board_size: Size of the board

        Returns:
            Array of visit counts for each action
        """
        visit_counts = np.zeros(board_size * board_size)

        for action, child in self.children.items():
            visit_counts[action] = child.visit_count

        return visit_counts

    def get_action_probabilities(self, temperature: float = 1.0) -> np.ndarray:
        """
        Get action probabilities based on visit counts.

        Args:
            temperature: Temperature parameter for exploration

        Returns:
            Action probabilities
        """
        visit_counts = self.get_visit_counts(self.state.board_size)

        if temperature == 0:
            # Deterministic: choose most visited action
            probs = np.zeros_like(visit_counts)
            if visit_counts.sum() > 0:
                probs[visit_counts.argmax()] = 1.0
        else:
            # Temperature-based probabilities
            if visit_counts.sum() == 0:
                # Uniform if no visits
                valid_moves = self.state.get_valid_moves(self.state.current_player)
                probs = np.zeros_like(visit_counts)
                for move in valid_moves:
                    if move != (-1, -1):  # Skip pass move
                        move_idx = move[0] * self.state.board_size + move[1]
                        probs[move_idx] = 1.0 / (len(valid_moves) - 1)  # -1 for pass move
            else:
                # Apply temperature to visit counts
                counts = visit_counts ** (1.0 / temperature)
                probs = counts / counts.sum()

        return probs


class MCTSTree:
    """
    Monte Carlo Tree Search implementation with parallel simulations.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device,
                 c_puct: float = 1.0, num_simulations: int = 800,
                 dirichlet_alpha: float = 0.3, dirichlet_frac: float = 0.25):
        """
        Initialize MCTS tree.

        Args:
            model: Neural network model for evaluation
            device: Device to run model on
            c_puct: Exploration constant
            num_simulations: Number of MCTS simulations
            dirichlet_alpha: Dirichlet noise parameter
            dirichlet_frac: Fraction of Dirichlet noise
        """
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_frac = dirichlet_frac

    def search(self, root_state, temperature: float = 1.0) -> Tuple[np.ndarray, float]:
        """
        Perform MCTS search from root state.

        Args:
            root_state: Root game state
            temperature: Temperature for action selection

        Returns:
            Tuple of (action_probabilities, value_estimate)
        """
        # Create root node
        root = MCTSNode(root_state)

        # Add Dirichlet noise to root node prior
        self._add_dirichlet_noise(root)

        # Perform simulations
        for _ in range(self.num_simulations):
            node = root
            search_path = [node]

            # Selection
            while not node.is_leaf() and node.children:
                _, node = node.select_child(self.c_puct)
                search_path.append(node)

            # Expansion and evaluation
            if not node.state.is_game_over():
                # Get model prediction
                policy_probs, value_estimate = self._evaluate_state(node.state)

                # Expand node
                node.expand(policy_probs, value_estimate)

                # Backup value through search path
                self._backup_value(search_path, value_estimate)
            else:
                # Terminal node - backup actual game outcome
                outcome = node.state.get_winner()
                self._backup_value(search_path, outcome)

        # Return action probabilities and value estimate
        action_probs = root.get_action_probabilities(temperature)
        value_estimate = root.value()

        return action_probs, value_estimate

    def search_parallel(self, root_states: List, temperature: float = 1.0) -> List[Tuple[np.ndarray, float]]:
        """
        Perform parallel MCTS searches for multiple states.

        Args:
            root_states: List of root game states
            temperature: Temperature for action selection

        Returns:
            List of (action_probabilities, value_estimate) tuples
        """
        results = []

        # Simple parallelization - can be optimized with batching
        for state in root_states:
            probs, value = self.search(state, temperature)
            results.append((probs, value))

        return results

    def _evaluate_state(self, state) -> Tuple[np.ndarray, float]:
        """
        Evaluate state using neural network.

        Args:
            state: Game state

        Returns:
            Tuple of (policy_probabilities, value_estimate)
        """
        # Prepare input tensor
        state_array = state.get_board_state()
        state_tensor = torch.FloatTensor(state_array).unsqueeze(0).to(self.device)

        # Get model prediction
        with torch.no_grad():
            policy_logits, value_logit = self.model(state_tensor)

        # Convert to numpy
        policy_logits = policy_logits.cpu().numpy()[0]
        value_estimate = torch.tanh(value_logit).cpu().numpy()[0]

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

        return policy_probs, float(value_estimate)

    def _add_dirichlet_noise(self, root: MCTSNode):
        """Add Dirichlet noise to root node priors."""
        if not root.is_expanded:
            return

        legal_moves = root.state.get_valid_moves(root.state.current_player)
        num_legal = len(legal_moves)

        if num_legal == 0:
            return

        # Generate Dirichlet noise
        noise = np.random.dirichlet([self.dirichlet_alpha] * num_legal)

        # Apply noise to legal moves
        for i, action in enumerate(legal_moves):
            if action in root.children:
                child = root.children[action]
                # Blend prior with noise
                child.prior = (1 - self.dirichlet_frac) * child.prior + self.dirichlet_frac * noise[i]

    def _backup_value(self, search_path: List[MCTSNode], value: float):
        """Backup value through search path."""
        if search_path:
            search_path[-1].backup(value)

    def get_best_action(self, state, temperature: float = 0.0) -> int:
        """
        Get best action for state using MCTS.

        Args:
            state: Game state
            temperature: Temperature for exploration

        Returns:
            Best action index
        """
        action_probs, _ = self.search(state, temperature)

        if temperature == 0:
            # Deterministic
            return int(action_probs.argmax())
        else:
            # Stochastic
            return int(np.random.choice(len(action_probs), p=action_probs))


class BatchedMCTSEngine:
    """
    Batched MCTS engine for efficient GPU utilization.
    Processes multiple MCTS simulations in batches.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device,
                 batch_size: int = 32, **mcts_kwargs):
        """
        Initialize batched MCTS engine.

        Args:
            model: Neural network model
            device: Device to run on
            batch_size: Batch size for neural network inference
            **mcts_kwargs: Arguments for MCTSTree
        """
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.mcts_kwargs = mcts_kwargs

        # Thread-safe queues for batched inference
        self.evaluation_queue = queue.Queue()
        self.result_queue = queue.Queue()

        # Start batch processing thread
        self.running = True
        self.batch_thread = threading.Thread(target=self._batch_processor)
        self.batch_thread.start()

    def _batch_processor(self):
        """Background thread for batched neural network inference."""
        while self.running:
            batch = []
            callbacks = []

            # Collect batch
            try:
                # Wait for first item
                item = self.evaluation_queue.get(timeout=0.1)
                batch.append(item['state_tensor'])
                callbacks.append(item['callback'])

                # Collect more items up to batch size
                while len(batch) < self.batch_size and not self.evaluation_queue.empty():
                    try:
                        item = self.evaluation_queue.get_nowait()
                        batch.append(item['state_tensor'])
                        callbacks.append(item['callback'])
                    except queue.Empty:
                        break

            except queue.Empty:
                continue

            if batch:
                # Process batch
                try:
                    batch_tensor = torch.cat(batch, dim=0).to(self.device)

                    with torch.no_grad():
                        policy_logits, value_logits = self.model(batch_tensor)

                    # Send results back
                    for i, callback in enumerate(callbacks):
                        result = {
                            'policy_logits': policy_logits[i].cpu(),
                            'value_logit': value_logits[i].cpu()
                        }
                        callback(result)

                except Exception as e:
                    # Send error to all callbacks
                    for callback in callbacks:
                        callback({'error': e})

    def evaluate_state_async(self, state_tensor: torch.Tensor, callback):
        """
        Evaluate state asynchronously using batched inference.

        Args:
            state_tensor: State tensor to evaluate
            callback: Callback function for result
        """
        self.evaluation_queue.put({
            'state_tensor': state_tensor,
            'callback': callback
        })

    def shutdown(self):
        """Shutdown the batched engine."""
        self.running = False
        if self.batch_thread.is_alive():
            self.batch_thread.join()