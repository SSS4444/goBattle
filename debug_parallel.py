#!/usr/bin/env python3
"""
Debug script to identify issues with parallel MCTS integration.
"""

import torch
from src.model.network import GoModel
from src.model.batched_inference import BatchedNeuralNetwork
from src.game.engine import GoGame

# Setup
print("🔍 Debugging Parallel MCTS Integration...")
device = torch.device('cpu')
board_size = 5

# Create model
print("Creating model...")
model = GoModel(board_size=board_size, num_channels=16, num_residual_blocks=2)
model.to(device)
print("✅ Model created")

# Create BatchedNeuralNetwork
print("Creating BatchedNeuralNetwork...")
try:
    batched_nn = BatchedNeuralNetwork(
        model, device,
        batch_size=4,
        max_batch_size=8,
        max_wait_time=0.01,
        use_mixed_precision=False
    )
    print("✅ BatchedNeuralNetwork created")

    # Test simple evaluation
    test_state = torch.randn(1, 3, board_size, board_size)
    state_info = {
        'board_size': board_size,
        'valid_moves': [(i, j) for i in range(board_size) for j in range(board_size)],
        'current_player': 1
    }

    print("Testing evaluation...")
    policy, value = batched_nn.evaluate_sync(test_state, state_info)
    print(f"✅ Evaluation successful: policy shape {policy.shape}, value {value:.3f}")

    # Cleanup
    batched_nn.shutdown()
    print("✅ Cleanup successful")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("🔍 Debug completed")