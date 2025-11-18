#!/usr/bin/env python3
"""
Performance verification test for parallel MCTS integration.
"""

import torch
import numpy as np
import time
from src.model.network import GoModel
from src.mcts.parallel_mcts import ParallelMCTSEngine
from src.model.batched_inference import BatchedNeuralNetwork
from src.game.engine import GoGame

def benchmark_search(name, mcts_engine, game, num_searches=5):
    """Benchmark search performance."""
    print(f"\n🏃 Benchmarking {name}...")
    times = []

    for i in range(num_searches):
        start_time = time.time()
        action_probs, value_estimate = mcts_engine.search(game, temperature=1.0)
        search_time = time.time() - start_time
        times.append(search_time)
        print(f"  Search {i+1}: {search_time:.3f}s, value: {value_estimate:.3f}")

    avg_time = np.mean(times)
    std_time = np.std(times)

    stats = mcts_engine.get_statistics()

    print(f"📈 {name} Results:")
    print(f"  Average time: {avg_time:.3f}s ± {std_time:.3f}s")
    print(f"  External NN usage: {stats['external_nn_usage']}")
    print(f"  Fallback evaluations: {stats['fallback_evaluations']}")
    print(f"  Virtual loss conflicts: {stats['virtual_loss_conflicts']}")
    print(f"  Thread safety locks: {stats['thread_safety_locks']}")
    print(f"  GPU utilization: {stats['gpu_utilization']:.3f}")

    return avg_time, stats

def main():
    print("🚀 Parallel MCTS Performance Verification")
    print("=" * 50)

    # Setup
    device = torch.device('cpu')
    board_size = 7  # Medium size for realistic testing
    num_simulations = 100
    num_parallel = 16

    print(f"📱 Device: {device}")
    print(f"📏 Board size: {board_size}x{board_size}")
    print(f"🎯 Simulations: {num_simulations}")
    print(f"⚡ Parallel simulations: {num_parallel}")

    # Create model
    print("\n🧠 Creating model...")
    model = GoModel(board_size=board_size, num_channels=64, num_residual_blocks=4)
    model.to(device)
    print("✅ Model created")

    # Test with BatchedNeuralNetwork integration
    print("\n🔧 Setting up with BatchedNeuralNetwork...")
    batched_nn = BatchedNeuralNetwork(
        model, device,
        batch_size=num_parallel,
        max_batch_size=num_parallel * 2,
        max_wait_time=0.05,
        use_mixed_precision=False
    )

    mcts_with_batch = ParallelMCTSEngine(
        model, device, batched_nn=batched_nn,
        num_parallel=num_parallel,
        num_simulations=num_simulations,
        virtual_loss=1.0,
        max_waiting_time=0.05
    )

    # Test without BatchedNeuralNetwork
    print("\n🔧 Setting up without BatchedNeuralNetwork...")
    mcts_without_batch = ParallelMCTSEngine(
        model, device, batched_nn=None,
        num_parallel=num_parallel,
        num_simulations=num_simulations,
        virtual_loss=1.0,
        max_waiting_time=0.05
    )

    # Create test game
    game = GoGame(board_size)

    # Benchmark both configurations
    time_with_batch, stats_with = benchmark_search(
        "With BatchedNeuralNetwork", mcts_with_batch, game, num_searches=3
    )

    time_without_batch, stats_without = benchmark_search(
        "Without BatchedNeuralNetwork", mcts_without_batch, game, num_searches=3
    )

    # Performance comparison
    print(f"\n📊 PERFORMANCE COMPARISON")
    print(f"{'='*40}")
    print(f"With BatchedNeuralNetwork:    {time_with_batch:.3f}s")
    print(f"Without BatchedNeuralNetwork: {time_without_batch:.3f}s")

    if time_without_batch > 0:
        speedup = time_without_batch / time_with_batch
        improvement = (1 - time_with_batch / time_without_batch) * 100
        print(f"Speedup: {speedup:.2f}x")
        print(f"Performance improvement: {improvement:.1f}%")

    # Quality comparison (ensure results are similar)
    print(f"\n🔍 QUALITY COMPARISON")
    print(f"{'='*40}")

    # Quick search for quality comparison
    game1 = GoGame(board_size)
    game2 = GoGame(board_size)

    _, val1 = mcts_with_batch.search(game1, temperature=0.1)
    _, val2 = mcts_without_batch.search(game2, temperature=0.1)

    print(f"Value difference: {abs(val1 - val2):.4f}")

    # Thread safety analysis
    print(f"\n🔒 THREAD SAFETY ANALYSIS")
    print(f"{'='*40}")
    print(f"Virtual loss conflicts (with batch): {stats_with['virtual_loss_conflicts']}")
    print(f"Thread safety locks (with batch): {stats_with['thread_safety_locks']}")
    print(f"Virtual loss conflicts (without batch): {stats_without['virtual_loss_conflicts']}")
    print(f"Thread safety locks (without batch): {stats_without['thread_safety_locks']}")

    # Integration effectiveness
    print(f"\n🔗 INTEGRATION EFFECTIVENESS")
    print(f"{'='*40}")
    print(f"External NN usage rate: {stats_with['external_nn_usage'] / stats_with['total_simulations']:.2%}")
    print(f"Fallback rate: {stats_with['fallback_evaluations'] / stats_with['total_simulations']:.2%}")
    print(f"GPU utilization (with batch): {stats_with['gpu_utilization']:.3f}")
    print(f"GPU utilization (without batch): {stats_without['gpu_utilization']:.3f}")

    # Cleanup
    print(f"\n🧹 Cleaning up...")
    mcts_with_batch.shutdown()
    mcts_without_batch.shutdown()
    batched_nn.shutdown()
    print("✅ Cleanup completed")

    print(f"\n🎉 Performance verification completed!")

if __name__ == "__main__":
    main()