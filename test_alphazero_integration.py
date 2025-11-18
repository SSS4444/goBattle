#!/usr/bin/env python3
"""
Test script for AlphaZero integration.
Verifies that all components work together correctly.
"""

import sys
import os
import torch
import numpy as np

# Add the current directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    try:
        from src.training.strategies import AlphaZeroStrategy
        from src.mcts import MCTSTree, MCTSNode
        from src.training.evaluator import Evaluator
        from src.utils.logger import Logger
        from src.model.network import GoModel
        from src.game.engine import GoGame
        print("✅ All imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_mcts_basic():
    """Test basic MCTS functionality."""
    print("\nTesting basic MCTS...")
    try:
        from src.mcts import MCTSTree, MCTSNode
        from src.game.engine import GoGame
        from src.model.network import GoModel

        # Create small model for testing
        model = GoModel(board_size=9, num_channels=64, num_residual_blocks=2)
        device = torch.device('cpu')

        # Create MCTS tree
        mcts = MCTSTree(
            model=model,
            device=device,
            c_puct=1.0,
            num_simulations=100,  # Small for testing
            dirichlet_alpha=0.3,
            dirichlet_frac=0.25
        )

        # Create game state
        game = GoGame(board_size=9)

        # Perform MCTS search
        action_probs, value = mcts.search(game, temperature=1.0)

        print(f"✅ MCTS search successful")
        print(f"   Action probabilities shape: {action_probs.shape}")
        print(f"   Value estimate: {value:.3f}")
        print(f"   Action probabilities sum: {action_probs.sum():.3f}")

        return True
    except Exception as e:
        print(f"❌ MCTS test failed: {e}")
        return False

def test_alphazero_strategy():
    """Test AlphaZero strategy creation."""
    print("\nTesting AlphaZero strategy...")
    try:
        from src.training.strategies import AlphaZeroStrategy
        from src.model.network import GoModel

        # Create model
        model = GoModel(board_size=9, num_channels=64, num_residual_blocks=2)
        device = torch.device('cpu')

        # Create config
        config = {
            'board_size': 9,
            'mcts_simulations': 100,
            'c_puct': 1.0,
            'dirichlet_alpha': 0.3,
            'dirichlet_frac': 0.25,
            'temperature_threshold': 10,
            'batch_size': 16,
            'num_games': 5,  # Very small for testing
            'replay_buffer_size': 1000,
            'epochs': 2,  # Small for testing
            'policy_weight': 1.0,
            'value_weight': 1.0,
            'reg_weight': 1e-4
        }

        # Create strategy
        strategy = AlphaZeroStrategy(model, device, config)

        print("✅ AlphaZero strategy created successfully")
        print(f"   MCTS simulations: {strategy.mcts_simulations}")
        print(f"   Replay buffer size: {strategy.replay_buffer_size}")

        return True
    except Exception as e:
        print(f"❌ AlphaZero strategy test failed: {e}")
        return False

def test_logger():
    """Test logger functionality."""
    print("\nTesting logger...")
    try:
        from src.utils.logger import Logger
        import tempfile
        import shutil

        # Create temporary directory for testing
        temp_dir = tempfile.mkdtemp()

        try:
            # Create logger
            logger = Logger(log_dir=temp_dir, experiment_name="test")

            # Test logging
            logger.log_scalar("Test/Metric", 0.5, step=1)
            logger.log_scalars({
                "Test/Loss1": 0.1,
                "Test/Loss2": 0.2
            }, step=2)

            # Test hyperparameters
            logger.log_hyperparameters({
                "learning_rate": 0.001,
                "batch_size": 32
            })

            logger.close()

            print("✅ Logger test successful")
            return True

        finally:
            # Clean up
            shutil.rmtree(temp_dir)

    except Exception as e:
        print(f"❌ Logger test failed: {e}")
        return False

def test_evaluator():
    """Test evaluator functionality."""
    print("\nTesting evaluator...")
    try:
        from src.training.evaluator import Evaluator

        config = {
            'num_evaluation_games': 10,  # Small for testing
            'win_threshold': 0.55,
            'evaluation_interval': 50,
            'early_stopping_patience': 10,
            'board_size': 9
        }

        evaluator = Evaluator(config)

        print("✅ Evaluator created successfully")
        print(f"   Win threshold: {evaluator.win_threshold}")
        print(f"   Early stopping patience: {evaluator.early_stopping_patience}")

        return True
    except Exception as e:
        print(f"❌ Evaluator test failed: {e}")
        return False

def test_integration():
    """Test full integration with a very small training run."""
    print("\nTesting full integration...")
    try:
        from src.training.strategies import AlphaZeroStrategy
        from src.model.network import GoModel
        from src.utils.logger import Logger
        import tempfile
        import shutil

        # Create temporary directory
        temp_dir = tempfile.mkdtemp()

        try:
            # Create model
            model = GoModel(board_size=9, num_channels=32, num_residual_blocks=1)
            device = torch.device('cpu')

            # Create minimal config for testing
            config = {
                'board_size': 9,
                'mcts_simulations': 50,  # Very small for testing
                'c_puct': 1.0,
                'dirichlet_alpha': 0.3,
                'dirichlet_frac': 0.25,
                'temperature_threshold': 5,
                'batch_size': 4,
                'num_games': 2,  # Very small for testing
                'replay_buffer_size': 100,
                'epochs': 1,  # Just one epoch for testing
                'policy_weight': 1.0,
                'value_weight': 1.0,
                'reg_weight': 1e-4
            }

            # Create logger
            logger = Logger(log_dir=temp_dir, experiment_name="integration_test")

            # Create strategy
            strategy = AlphaZeroStrategy(model, device, config)

            # Test data collection
            print("   Testing data collection...")
            data = strategy.collect_data(1)  # Just 1 game
            print(f"   Collected {len(data)} positions")

            # Test training
            print("   Testing training...")
            import torch.optim as optim
            optimizer = optim.Adam(model.parameters(), lr=0.001)

            # Create a simple loss function
            def simple_loss_fn(policy_logits, target_policies, pred_values, target_values):
                policy_loss = torch.nn.functional.cross_entropy(policy_logits, target_policies.argmax(dim=1))
                value_loss = torch.nn.functional.mse_loss(pred_values, target_values)
                return policy_loss, value_loss, policy_loss + value_loss

            metrics = strategy.train_epoch(optimizer, simple_loss_fn)
            print(f"   Training metrics: {metrics}")

            logger.close()

            print("✅ Integration test successful")
            return True

        finally:
            shutil.rmtree(temp_dir)

    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("🚀 AlphaZero Integration Test Suite")
    print("=" * 50)

    tests = [
        ("Imports", test_imports),
        ("MCTS Basic", test_mcts_basic),
        ("AlphaZero Strategy", test_alphazero_strategy),
        ("Logger", test_logger),
        ("Evaluator", test_evaluator),
        ("Full Integration", test_integration)
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary:")
    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status} {test_name}")

    print(f"\n🎯 Overall: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! AlphaZero integration is working correctly.")
        return 0
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())