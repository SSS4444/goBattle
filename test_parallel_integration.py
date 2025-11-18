#!/usr/bin/env python3
"""
Test script for the integrated parallel MCTS and BatchedNeuralNetwork system.
"""

import torch
import numpy as np
import time
import logging
from src.model.network import GoModel
from src.mcts.parallel_mcts import ParallelMCTSEngine
from src.model.batched_inference import BatchedNeuralNetwork, OptimizedBatchedNeuralNetwork
from src.training.parallel_alphazero import ParallelAlphaZeroStrategy
from src.game.engine import GoGame
from src.utils.config import Config

def create_mock_model(board_size=9):
    """Create a simple mock model for testing."""
    model = GoModel(board_size=board_size, num_channels=64, num_residual_blocks=4)
    return model

def test_basic_integration():
    """Test basic integration of components."""
    print("🧪 Testing Parallel MCTS Integration...")

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    board_size = 9
    model = create_mock_model(board_size)
    model.to(device)

    print(f"📱 Device: {device}")
    print(f"📏 Board size: {board_size}x{board_size}")

    # Test 1: Create BatchedNeuralNetwork
    print("\n1️⃣ Testing BatchedNeuralNetwork...")
    try:
        batched_nn = BatchedNeuralNetwork(
            model, device,
            batch_size=16,
            max_batch_size=32,
            max_wait_time=0.05,
            use_mixed_precision=False  # Disable for CPU testing
        )
        print("✅ BatchedNeuralNetwork created successfully")

        # Test basic evaluation
        test_state = torch.randn(1, 3, board_size, board_size)
        state_info = {
            'board_size': board_size,
            'valid_moves': [(i, j) for i in range(board_size) for j in range(board_size)],
            'current_player': 1
        }

        policy, value = batched_nn.evaluate_sync(test_state, state_info)
        print(f"✅ Sync evaluation: policy shape {policy.shape}, value {value:.3f}")

    except Exception as e:
        print(f"❌ BatchedNeuralNetwork failed: {e}")
        return False

    # Test 2: Create ParallelMCTSEngine with integrated BatchedNeuralNetwork
    print("\n2️⃣ Testing ParallelMCTSEngine with BatchedNeuralNetwork...")
    try:
        mcts_config = {
            'num_parallel': 16,
            'batch_size': 16,
            'c_puct': 1.0,
            'num_simulations': 100,  # Reduced for testing
            'dirichlet_alpha': 0.3,
            'dirichlet_frac': 0.25,
            'virtual_loss': 1.0,
            'max_waiting_time': 0.05
        }

        mcts_engine = ParallelMCTSEngine(
            model, device, batched_nn=batched_nn, **mcts_config
        )
        print("✅ ParallelMCTSEngine with BatchedNeuralNetwork created successfully")

        # Test basic search
        game = GoGame(board_size)
        print("🎮 Starting test search...")
        start_time = time.time()
        action_probs, value_estimate = mcts_engine.search(game, temperature=1.0)
        search_time = time.time() - start_time

        print(f"✅ Search completed in {search_time:.3f}s")
        print(f"📊 Action probs shape: {action_probs.shape}")
        print(f"💎 Value estimate: {value_estimate:.3f}")

        # Get statistics
        stats = mcts_engine.get_statistics()
        print(f"📈 External NN usage: {stats['external_nn_usage']}")
        print(f"🔄 Fallback evaluations: {stats['fallback_evaluations']}")
        print(f"⚡ Virtual loss conflicts: {stats['virtual_loss_conflicts']}")
        print(f"🔒 Thread safety locks: {stats['thread_safety_locks']}")

    except Exception as e:
        print(f"❌ ParallelMCTSEngine failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test 3: Test ParallelAlphaZeroStrategy
    print("\n3️⃣ Testing ParallelAlphaZeroStrategy...")
    try:
        config = {
            'board_size': board_size,
            'num_parallel': 16,
            'batch_size': 16,
            'mcts_simulations': 100,
            'c_puct': 1.0,
            'temperature': 1.0,
            'temperature_threshold': 30,
            'num_games': 5,  # Reduced for testing
            'use_mixed_precision': False  # Disable for CPU testing
        }

        strategy = ParallelAlphaZeroStrategy(model, device, config)
        print("✅ ParallelAlphaZeroStrategy created successfully")

        # Test data generation
        print("🎯 Generating test training data...")
        start_time = time.time()
        training_data = strategy.generate_training_data(num_games=2)  # Reduced for testing
        generation_time = time.time() - start_time

        print(f"✅ Generated {len(training_data)} training positions in {generation_time:.3f}s")

        if len(training_data) > 0:
            print(f"📊 Sample state shape: {training_data[0][0].shape}")
            print(f"🎯 Sample policy shape: {training_data[0][1].shape}")
            print(f"💎 Sample value: {training_data[0][2]:.3f}")

        # Get performance metrics
        metrics = strategy.get_performance_metrics()
        print(f"🏆 Performance metrics: {metrics}")

    except Exception as e:
        print(f"❌ ParallelAlphaZeroStrategy failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Cleanup
    print("\n🧹 Cleaning up...")
    try:
        mcts_engine.shutdown()
        batched_nn.shutdown()
        strategy._shutdown_components()
        print("✅ Cleanup completed")
    except Exception as e:
        print(f"⚠️  Cleanup warning: {e}")

    print("\n🎉 All integration tests passed!")
    return True

def test_performance_comparison():
    """Compare performance with and without BatchedNeuralNetwork integration."""
    print("\n📊 Performance Comparison Test...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    board_size = 9
    model = create_mock_model(board_size)
    model.to(device)

    # Test with BatchedNeuralNetwork
    print("🚀 Testing with BatchedNeuralNetwork integration...")
    batched_nn = BatchedNeuralNetwork(model, device, batch_size=16, use_mixed_precision=False)

    mcts_with_batch = ParallelMCTSEngine(
        model, device, batched_nn=batched_nn,
        num_parallel=16, num_simulations=200
    )

    game = GoGame(board_size)
    start_time = time.time()
    probs1, val1 = mcts_with_batch.search(game)
    time_with_batch = time.time() - start_time

    stats_with = mcts_with_batch.get_statistics()

    # Test without BatchedNeuralNetwork
    print("⚡ Testing without BatchedNeuralNetwork integration...")
    mcts_without_batch = ParallelMCTSEngine(
        model, device, batched_nn=None,
        num_parallel=16, num_simulations=200
    )

    game2 = GoGame(board_size)
    start_time = time.time()
    probs2, val2 = mcts_without_batch.search(game2)
    time_without_batch = time.time() - start_time

    stats_without = mcts_without_batch.get_statistics()

    # Compare results
    print(f"\n📈 Performance Comparison:")
    print(f"With BatchedNN:    {time_with_batch:.3f}s (External NN usage: {stats_with['external_nn_usage']})")
    print(f"Without BatchedNN: {time_without_batch:.3f}s")
    print(f"Speedup: {time_without_batch/time_with_batch:.2f}x")

    print(f"\n🔍 Quality Comparison:")
    print(f"Value difference: {abs(val1 - val2):.4f}")
    print(f"Policy similarity: {np.corrcoef(probs1, probs2)[0,1]:.4f}")

    # Cleanup
    mcts_with_batch.shutdown()
    mcts_without_batch.shutdown()
    batched_nn.shutdown()

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    print("🚀 Starting Parallel MCTS Integration Tests")
    print("=" * 50)

    # Run basic integration test
    success = test_basic_integration()

    if success:
        # Run performance comparison
        test_performance_comparison()
        print("\n🎉 All tests completed successfully!")
    else:
        print("\n❌ Tests failed!")
        exit(1)