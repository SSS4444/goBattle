#!/usr/bin/env python3
"""
Debug script for ParallelMCTSEngine specifically.
"""

import torch
from src.model.network import GoModel
from src.mcts.parallel_mcts import ParallelMCTSEngine
from src.model.batched_inference import BatchedNeuralNetwork
from src.game.engine import GoGame

# Setup
print("🔍 Debugging ParallelMCTSEngine...")
device = torch.device('cpu')
board_size = 5

# Create model
print("Creating model...")
model = GoModel(board_size=board_size, num_channels=16, num_residual_blocks=2)
model.to(device)
print("✅ Model created")

# Create BatchedNeuralNetwork
print("Creating BatchedNeuralNetwork...")
batched_nn = BatchedNeuralNetwork(
    model, device,
    batch_size=4,
    max_batch_size=8,
    max_wait_time=0.01,
    use_mixed_precision=False
)
print("✅ BatchedNeuralNetwork created")

# Create ParallelMCTSEngine
print("Creating ParallelMCTSEngine...")
try:
    mcts_engine = ParallelMCTSEngine(
        model, device, batched_nn=batched_nn,
        num_parallel=4,  # Reduced for debugging
        num_simulations=20,  # Reduced for debugging
        max_waiting_time=0.01
    )
    print("✅ ParallelMCTSEngine created")

    # Test simple search
    print("Testing search...")
    game = GoGame(board_size)

    # Add some debug logging
    import logging
    logging.basicConfig(level=logging.DEBUG)

    action_probs, value_estimate = mcts_engine.search(game, temperature=1.0)
    print(f"✅ Search successful: value {value_estimate:.3f}")

    # Get stats
    stats = mcts_engine.get_statistics()
    print(f"📊 Stats: {stats}")

    # Cleanup
    mcts_engine.shutdown()
    print("✅ Cleanup successful")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
finally:
    batched_nn.shutdown()

print("🔍 Debug completed")