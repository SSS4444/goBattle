#!/usr/bin/env python3
"""
Simple test for parallel MCTS integration.
"""

import torch
import numpy as np
import time
from src.model.network import GoModel
from src.mcts.parallel_mcts import ParallelMCTSEngine
from src.model.batched_inference import BatchedNeuralNetwork
from src.game.engine import GoGame

def main():
    print("🚀 Simple Parallel MCTS Test")

    # Setup
    device = torch.device('cpu')  # Use CPU for faster testing
    board_size = 5  # Small board for faster testing

    # Create model
    model = GoModel(board_size=board_size, num_channels=32, num_residual_blocks=2)
    model.to(device)

    print(f"📱 Device: {device}")
    print(f"📏 Board size: {board_size}x{board_size}")

    # Test with BatchedNeuralNetwork
    print("\n1️⃣ Testing with BatchedNeuralNetwork...")
    batched_nn = BatchedNeuralNetwork(
        model, device,
        batch_size=8,
        max_batch_size=16,
        max_wait_time=0.02,
        use_mixed_precision=False
    )

    mcts_engine = ParallelMCTSEngine(
        model, device, batched_nn=batched_nn,
        num_parallel=8, num_simulations=50  # Reduced for speed
    )

    # Test search
    game = GoGame(board_size)
    start_time = time.time()
    action_probs, value_estimate = mcts_engine.search(game, temperature=1.0)
    search_time = time.time() - start_time

    print(f"✅ Search completed in {search_time:.3f}s")
    print(f"💎 Value estimate: {value_estimate:.3f}")

    # Get statistics
    stats = mcts_engine.get_statistics()
    print(f"📈 External NN usage: {stats['external_nn_usage']}")
    print(f"🔄 Fallback evaluations: {stats['fallback_evaluations']}")
    print(f"⚡ Virtual loss conflicts: {stats['virtual_loss_conflicts']}")
    print(f"🔒 Thread safety locks: {stats['thread_safety_locks']}")

    # Test without BatchedNeuralNetwork for comparison
    print("\n2️⃣ Testing without BatchedNeuralNetwork...")
    mcts_no_batch = ParallelMCTSEngine(
        model, device, batched_nn=None,
        num_parallel=8, num_simulations=50
    )

    game2 = GoGame(board_size)
    start_time = time.time()
    action_probs2, value_estimate2 = mcts_no_batch.search(game2, temperature=1.0)
    search_time2 = time.time() - start_time

    print(f"✅ Search completed in {search_time2:.3f}s")
    print(f"💎 Value estimate: {value_estimate2:.3f}")

    # Compare
    print(f"\n📊 Performance Comparison:")
    print(f"With BatchedNN:    {search_time:.3f}s")
    print(f"Without BatchedNN: {search_time2:.3f}s")
    if search_time2 > 0:
        speedup = search_time2 / search_time
        print(f"Speedup: {speedup:.2f}x")

    # Cleanup
    mcts_engine.shutdown()
    mcts_no_batch.shutdown()
    batched_nn.shutdown()

    print("\n🎉 Test completed successfully!")

if __name__ == "__main__":
    main()