"""
Batched neural network inference system for AlphaZero MCTS.
Provides efficient GPU batching for 32-64 parallel simulations.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Dict, Any, Tuple, Callable
from collections import defaultdict, deque
import threading
import queue
import time
import logging
from dataclasses import dataclass


@dataclass
class InferenceRequest:
    """Request for neural network inference."""
    request_id: int
    state_tensor: torch.Tensor
    state_info: Dict[str, Any]
    callback: Callable
    timestamp: float
    priority: int = 0


@dataclass
class InferenceResult:
    """Result from neural network inference."""
    request_id: int
    policy_probs: np.ndarray
    value_estimate: float
    inference_time: float
    batch_size: int


class BatchedNeuralNetwork:
    """
    High-performance batched neural network inference system.
    Optimized for 32-64 parallel MCTS simulations with GPU efficiency.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device,
                 batch_size: int = 48, max_batch_size: int = 64,
                 max_wait_time: float = 0.05, priority_threshold: float = 0.1,
                 use_mixed_precision: bool = True, memory_efficient: bool = True):
        """
        Initialize batched neural network.

        Args:
            model: Neural network model
            device: Device to run on
            batch_size: Target batch size (32-64)
            max_batch_size: Maximum batch size
            max_wait_time: Maximum time to wait for batch collection
            priority_threshold: Priority threshold for request ordering
            use_mixed_precision: Use FP16 for efficiency
            memory_efficient: Use memory-efficient processing
        """
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        self.priority_threshold = priority_threshold
        self.use_mixed_precision = use_mixed_precision and hasattr(torch.cuda, 'amp')
        self.memory_efficient = memory_efficient

        # Request management
        self.request_counter = 0
        self.request_queue = queue.PriorityQueue()
        self.pending_requests: Dict[int, InferenceRequest] = {}
        self.completed_results: Dict[int, InferenceResult] = {}

        # Performance tracking
        self.stats = {
            'total_requests': 0,
            'batched_requests': 0,
            'average_batch_size': 0.0,
            'average_inference_time': 0.0,
            'gpu_utilization': 0.0,
            'queue_wait_time': 0.0,
            'batch_efficiency': 0.0,
            'timeout_count': 0
        }

        # Adaptive batch sizing
        self.adaptive_batch_size = self.batch_size
        self.min_batch_size = max(1, batch_size // 4)
        self.consecutive_timeouts = 0

        # Threading control
        self.running = True
        self.batch_thread = None
        self.stats_thread = None

        # Mixed precision scaler
        if self.use_mixed_precision:
            if hasattr(torch.amp, 'GradScaler'):
                self.scaler = torch.amp.GradScaler('cuda')
            else:
                # Fallback for older PyTorch versions
                self.scaler = torch.cuda.amp.GradScaler()

        # Start background processing
        self._start_background_threads()

        logging.info(f"BatchedNeuralNetwork initialized with batch_size={batch_size}, "
                    f"mixed_precision={use_mixed_precision}")

    def _start_background_threads(self):
        """Start background processing threads."""
        # Batch processing thread
        self.batch_thread = threading.Thread(target=self._batch_processor)
        self.batch_thread.start()

        # Statistics tracking thread
        self.stats_thread = threading.Thread(target=self._stats_tracker)
        self.stats_thread.start()

    def evaluate_async(self, state_tensor: torch.Tensor, state_info: Dict[str, Any],
                      callback: Callable, priority: int = 0) -> int:
        """
        Submit asynchronous evaluation request.

        Args:
            state_tensor: Input state tensor
            state_info: State information (board size, valid moves, etc.)
            callback: Callback function for result
            priority: Request priority (higher = processed first)

        Returns:
            Request ID
        """
        request_id = self.request_counter
        self.request_counter += 1

        request = InferenceRequest(
            request_id=request_id,
            state_tensor=state_tensor,
            state_info=state_info,
            callback=callback,
            timestamp=time.time(),
            priority=priority
        )

        # Add to queues
        self.pending_requests[request_id] = request
        self.request_queue.put((-priority, request_id, request))  # Negative for max-heap

        self.stats['total_requests'] += 1

        return request_id

    def evaluate_sync(self, state_tensor: torch.Tensor, state_info: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        """
        Synchronous evaluation (for compatibility).

        Args:
            state_tensor: Input state tensor
            state_info: State information

        Returns:
            Tuple of (policy_probabilities, value_estimate)
        """
        result_event = threading.Event()
        result_data = {}

        def callback(result: InferenceResult):
            result_data['result'] = result
            result_event.set()

        self.evaluate_async(state_tensor, state_info, callback, priority=10)
        result_event.wait()

        result = result_data['result']
        return result.policy_probs, result.value_estimate

    def _batch_processor(self):
        """Background thread for batched inference processing with adaptive sizing."""
        logging.debug("Batch processor thread started")

        while self.running:
            batch_requests = []
            batch_tensors = []
            batch_callbacks = []

            # Adaptive batch collection with dynamic timeout
            collection_start = time.time()
            current_batch_size = self.adaptive_batch_size

            # Adjust timeout based on queue depth
            queue_depth = len(self.pending_requests)
            dynamic_timeout = self.max_wait_time
            if queue_depth > current_batch_size * 2:
                dynamic_timeout = min(0.01, self.max_wait_time)  # Faster processing when queue is deep
            elif queue_depth < current_batch_size // 2:
                dynamic_timeout = min(0.1, self.max_wait_time * 2)  # Longer wait when queue is shallow

            deadline = collection_start + dynamic_timeout

            try:
                # Collect requests with adaptive sizing
                while len(batch_requests) < current_batch_size and time.time() < deadline:
                    try:
                        # Get request with timeout
                        timeout = max(0.001, deadline - time.time())
                        _, request_id, request = self.request_queue.get(timeout=timeout)

                        if request_id in self.pending_requests:
                            batch_requests.append(request)
                            batch_tensors.append(request.state_tensor)
                            batch_callbacks.append(request.callback)
                            del self.pending_requests[request_id]

                    except queue.Empty:
                        break

            except Exception as e:
                logging.error(f"Batch collection error: {e}")
                continue

            if batch_requests:
                # Process the batch and update adaptive sizing
                self._process_inference_batch(batch_requests, batch_tensors, batch_callbacks)
                self._update_adaptive_batch_size(len(batch_requests), dynamic_timeout)
            else:
                # No requests collected, increment timeout counter
                self.consecutive_timeouts += 1
                if self.consecutive_timeouts > 10:
                    # Reduce batch size if we're consistently timing out
                    self.adaptive_batch_size = max(self.min_batch_size, self.adaptive_batch_size - 1)
                    self.consecutive_timeouts = 0

    def _process_inference_batch(self, requests: List[InferenceRequest],
                               tensors: List[torch.Tensor], callbacks: List[Callable]):
        """Process a batch of inference requests."""
        inference_start = time.time()
        batch_size = len(requests)

        try:
            # Prepare batch tensor
            batch_tensor = torch.cat(tensors, dim=0).to(self.device, non_blocking=True)

            # Perform inference with mixed precision if available
            if self.use_mixed_precision:
                with torch.amp.autocast('cuda'):
                    with torch.no_grad():
                        policy_logits_batch, value_logits_batch = self.model(batch_tensor)
            else:
                with torch.no_grad():
                    policy_logits_batch, value_logits_batch = self.model(batch_tensor)

            # Process results
            for i, (request, callback) in enumerate(zip(requests, callbacks)):
                try:
                    # Extract individual results
                    policy_logits = policy_logits_batch[i].float()  # Ensure FP32 for processing
                    value_logit = value_logits_batch[i].float()

                    # Convert value with tanh activation
                    value_estimate = float(torch.tanh(value_logit).cpu().numpy())

                    # Process policy probabilities
                    policy_probs = self._process_policy_logits(
                        policy_logits.cpu().numpy(), request.state_info
                    )

                    # Create result
                    result = InferenceResult(
                        request_id=request.request_id,
                        policy_probs=policy_probs,
                        value_estimate=value_estimate,
                        inference_time=time.time() - inference_start,
                        batch_size=batch_size
                    )

                    # Update statistics
                    self.stats['batched_requests'] += 1
                    self.stats['queue_wait_time'] += time.time() - request.timestamp

                    # Call callback
                    callback(result)

                except Exception as e:
                    logging.error(f"Individual result processing error: {e}")
                    # Create error result
                    error_result = InferenceResult(
                        request_id=request.request_id,
                        policy_probs=np.zeros_like(policy_probs if 'policy_probs' in locals() else np.zeros(361)),
                        value_estimate=0.0,
                        inference_time=time.time() - inference_start,
                        batch_size=batch_size
                    )
                    callback(error_result)

            # Update batch statistics
            inference_time = time.time() - inference_start
            self._update_batch_statistics(batch_size, inference_time)

        except Exception as e:
            logging.error(f"Batch inference error: {e}")
            # Send error results to all callbacks
            for callback in callbacks:
                error_result = InferenceResult(
                    request_id=0,
                    policy_probs=np.zeros(361),  # Default board size
                    value_estimate=0.0,
                    inference_time=time.time() - inference_start,
                    batch_size=batch_size
                )
                callback(error_result)

    def _process_policy_logits(self, policy_logits: np.ndarray, state_info: Dict[str, Any]) -> np.ndarray:
        """Process policy logits: mask illegal moves and apply softmax."""
        board_size = state_info.get('board_size', 19)
        valid_moves = state_info.get('valid_moves', None)

        if valid_moves is None:
            # Assume all moves are valid if not specified
            policy_probs = F.softmax(torch.tensor(policy_logits), dim=0).numpy()
            return policy_probs

        # Create mask for valid moves
        mask = np.zeros_like(policy_logits)
        for move in valid_moves:
            if move != (-1, -1):  # Skip pass move
                move_idx = move[0] * board_size + move[1]
                if move_idx < len(mask):
                    mask[move_idx] = 1.0

        # Apply mask and softmax
        policy_logits = policy_logits * mask + (1 - mask) * -1e8
        policy_probs = F.softmax(torch.tensor(policy_logits), dim=0).numpy()

        return policy_probs

    def _update_adaptive_batch_size(self, actual_batch_size: int, timeout_used: float):
        """Update adaptive batch size based on performance."""
        # Reset timeout counter when we get requests
        if actual_batch_size > 0:
            self.consecutive_timeouts = 0

        # Calculate efficiency metrics
        efficiency = actual_batch_size / self.adaptive_batch_size
        optimal_timeout = 0.05  # Target 50ms timeout

        # Adjust batch size based on efficiency and timeout usage
        if efficiency < 0.5 and timeout_used > optimal_timeout * 2:
            # Low efficiency with long timeout - reduce batch size
            self.adaptive_batch_size = max(self.min_batch_size, self.adaptive_batch_size - 2)
        elif efficiency > 0.9 and timeout_used < optimal_timeout:
            # High efficiency with fast timeout - increase batch size
            self.adaptive_batch_size = min(self.max_batch_size, self.adaptive_batch_size + 1)

        # Update batch efficiency statistics
        self.stats['batch_efficiency'] = efficiency
        if timeout_used >= self.max_wait_time:
            self.stats['timeout_count'] += 1

    def _update_batch_statistics(self, batch_size: int, inference_time: float):
        """Update batch processing statistics."""
        total_requests = self.stats['batched_requests']

        # Update average batch size
        if total_requests == 1:
            self.stats['average_batch_size'] = float(batch_size)
        else:
            prev_avg = self.stats['average_batch_size']
            self.stats['average_batch_size'] = (
                (prev_avg * (total_requests - 1) + batch_size) / total_requests
            )

        # Update average inference time
        if total_requests == 1:
            self.stats['average_inference_time'] = inference_time
        else:
            prev_avg = self.stats['average_inference_time']
            self.stats['average_inference_time'] = (
                (prev_avg * (total_requests - 1) + inference_time) / total_requests
            )

        # Estimate GPU utilization
        optimal_time = batch_size * 0.001  # Assume 1ms per evaluation as optimal
        self.stats['gpu_utilization'] = min(1.0, optimal_time / max(inference_time, 1e-6))

    def _stats_tracker(self):
        """Background thread for statistics tracking."""
        while self.running:
            try:
                time.sleep(1.0)  # Update every second

                # Log performance metrics
                if self.stats['total_requests'] > 0:
                    queue_depth = len(self.pending_requests)
                    avg_batch = self.stats['average_batch_size']
                    gpu_util = self.stats['gpu_utilization'] * 100

                    logging.debug(f"BatchedNN Stats - Queue: {queue_depth}, "
                                f"Avg Batch: {avg_batch:.1f}, GPU Util: {gpu_util:.1f}%")

            except Exception as e:
                logging.error(f"Stats tracker error: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get current performance statistics."""
        stats = self.stats.copy()
        stats['adaptive_batch_size'] = self.adaptive_batch_size
        stats['consecutive_timeouts'] = self.consecutive_timeouts
        return stats

    def get_queue_depth(self) -> int:
        """Get current queue depth."""
        return len(self.pending_requests)

    def is_idle(self) -> bool:
        """Check if system is idle."""
        return len(self.pending_requests) == 0 and self.request_queue.empty()

    def shutdown(self):
        """Shutdown the batched neural network system."""
        logging.info("Shutting down BatchedNeuralNetwork")

        self.running = False

        # Wait for background threads
        if self.batch_thread and self.batch_thread.is_alive():
            self.batch_thread.join(timeout=1.0)

        if self.stats_thread and self.stats_thread.is_alive():
            self.stats_thread.join(timeout=1.0)

        # Process remaining requests
        remaining = len(self.pending_requests)
        if remaining > 0:
            logging.warning(f"Processing {remaining} remaining requests during shutdown")

        logging.info("BatchedNeuralNetwork shutdown complete")


class OptimizedBatchedNeuralNetwork(BatchedNeuralNetwork):
    """
    Optimized version with additional features for AlphaZero MCTS.
    """

    def __init__(self, *args, prefetch_batches: int = 2, cache_size: int = 1000, **kwargs):
        """
        Initialize optimized batched neural network.

        Args:
            prefetch_batches: Number of batches to prefetch
            cache_size: Size of result cache
            **kwargs: Other arguments for parent class
        """
        super().__init__(*args, **kwargs)

        self.prefetch_batches = prefetch_batches
        self.cache_size = cache_size
        self.result_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

        # Prefetching thread
        self.prefetch_thread = None
        self.prefetch_queue = queue.Queue()
        self._start_prefetch_thread()

    def _start_prefetch_thread(self):
        """Start prefetching thread."""
        self.prefetch_thread = threading.Thread(target=self._prefetch_processor)
        self.prefetch_thread.start()

    def _prefetch_processor(self):
        """Background thread for result prefetching."""
        while self.running:
            try:
                # Get prefetch request
                request = self.prefetch_queue.get(timeout=0.1)
                # Process prefetch logic here
                pass
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Prefetch error: {e}")

    def evaluate_with_cache(self, state_tensor: torch.Tensor, state_info: Dict[str, Any],
                           callback: Callable, priority: int = 0) -> int:
        """Evaluate with caching support."""
        # Simple hash-based caching (can be improved)
        state_hash = hash(state_tensor.cpu().numpy().tobytes())

        if state_hash in self.result_cache:
            self.cache_hits += 1
            cached_result = self.result_cache[state_hash]
            callback(cached_result)
            return -1  # Indicates cache hit
        else:
            self.cache_misses += 1

            def cache_callback(result: InferenceResult):
                # Cache the result
                if len(self.result_cache) >= self.cache_size:
                    # Remove oldest entry
                    oldest_key = next(iter(self.result_cache))
                    del self.result_cache[oldest_key]

                self.result_cache[state_hash] = result
                callback(result)

            return self.evaluate_async(state_tensor, state_info, cache_callback, priority)

    def get_cache_stats(self) -> Dict[str, float]:
        """Get cache statistics."""
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return {'hit_rate': 0.0, 'miss_rate': 0.0}

        return {
            'hit_rate': self.cache_hits / total,
            'miss_rate': self.cache_misses / total,
            'cache_size': len(self.result_cache)
        }