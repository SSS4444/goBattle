"""
Neural Network Evaluator for OpenSpiel MCTS (RL专用)
为OpenSpiel MCTS提供神经网络评估功能
优化版本：支持批量推理 + 智能缓存
"""

import pyspiel
import torch
import numpy as np
from typing import Tuple, List, Dict, Optional, Union
import time
import queue
from collections import defaultdict
import os

# 确保从您的项目中正确导入这些模块
from openspiel_bridge import state_to_tensor_via_string, map_policy_to_openspiel, get_cache_stats, clear_cache
# 假设 go_model.py 存在且包含 GoModel 定义
try:
    from go_model import GoModel
except ImportError:
    GoModel = None
    print("Warning: Could not import GoModel. Loading state_dict will fail.")

class OpenSpielNeuralEvaluator(pyspiel.Evaluator):
    """
    OpenSpiel MCTS神经网络评估器
    必须继承自 pyspiel.Evaluator 才能被 C++ MCTSBot 识别
    """

    def __init__(self, model, device='cpu', batch_size=32, cache_size=10000):
        """
        初始化评估器
        """
        # pyspiel.Evaluator.__init__(self)
        super().__init__()
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.cache_size = cache_size

        # 性能统计
        self.total_evaluations = 0
        self.total_time = 0.0
        self.cache_hits = 0
        self.cache_misses = 0

        # 评估缓存
        self.eval_cache: Dict[str, Tuple[np.ndarray, float]] = {}

        # 批处理队列 (预留结构，目前evaluate是同步调用的)
        self.batch_queue = queue.Queue()
        self.batch_results: Dict[str, Tuple[np.ndarray, float]] = {}

    def _get_state_key(self, state: pyspiel.State) -> str:
        """生成状态的唯一键"""
        return state.history_str()

    def _cache_result(self, state_key: str, result: Tuple[np.ndarray, float]):
        """缓存评估结果"""
        if len(self.eval_cache) < self.cache_size:
            self.eval_cache[state_key] = result

    def _get_cached_result(self, state_key: str) -> Optional[Tuple[np.ndarray, float]]:
        """获取缓存的评估结果"""
        return self.eval_cache.get(state_key)

    def evaluate(self, state: pyspiel.State) -> Tuple[np.ndarray, float]:
        """
        评估单个游戏状态 - 这是 MCTSBot 会调用的核心方法

        Returns:
            Tuple: (policy, value)
            policy: np.ndarray or list of floats
            value: float
        """
        start_time = time.time()

        # 1. 检查缓存
        state_key = self._get_state_key(state)
        cached_result = self._get_cached_result(state_key)
        if cached_result:
            self.cache_hits += 1
            return cached_result

        self.cache_misses += 1

        # 2. 准备输入
        state_tensor = state_to_tensor_via_string(state).to(self.device)

        # 3. 模型推理
        self.model.eval() # 确保模型处于评估模式
        with torch.no_grad():
            if isinstance(self.model, torch.nn.Module):
                # PyTorch模型推理
                # 输入形状: [1, 3, 19, 19]
                policy_logits, value = self.model(state_tensor.unsqueeze(0))

                # 处理输出
                policy = torch.softmax(policy_logits, dim=-1).squeeze(0) # [361] or [362]
                value = torch.tanh(value).item() # float
            else:
                # ONNX或其他类型
                input_data = state_tensor.cpu().numpy()
                if hasattr(self.model, 'predict_batch'):
                    outputs = self.model.predict_batch([input_data])
                    policy = torch.from_numpy(outputs[0][0]).float()
                    value = float(outputs[1][0])
                else:
                    raise NotImplementedError("Model type not supported in evaluate")

        # 4. 映射到OpenSpiel动作空间
        # policy 需要是 numpy array
        if isinstance(policy, torch.Tensor):
            policy = policy.cpu().numpy()

        action_probs, _ = map_policy_to_openspiel(policy, state)

        # 5. 缓存结果
        result = (action_probs, value)
        self._cache_result(state_key, result)

        self.total_evaluations += 1
        self.total_time += time.time() - start_time

        return result

    def prior(self, state: pyspiel.State) -> np.ndarray:
        """获取先验概率"""
        action_probs, _ = self.evaluate(state)
        return action_probs

    def value(self, state: pyspiel.State) -> float:
        """获取状态价值评估"""
        _, value = self.evaluate(state)
        return value

    def evaluate_prior(self, state: pyspiel.State) -> Tuple[float, np.ndarray]:
        """
        OpenSpiel 的部分版本/Bots 可能调用 evaluate_prior 而不是 evaluate
        返回值顺序可能不同 (value, policy) vs (policy, value)，需根据具体绑定确认。
        通常 override evaluate 就足够了。
        """
        policy, val = self.evaluate(state)
        return val, policy

    def get_performance_stats(self) -> Dict[str, float]:
        """获取性能统计信息"""
        cache_hits, cache_misses = get_cache_stats()
        # 合并本地缓存统计
        total_hits = self.cache_hits + cache_hits
        total_misses = self.cache_misses + cache_misses

        return {
            'total_evaluations': self.total_evaluations,
            'total_time': self.total_time,
            'evaluations_per_second': self.total_evaluations / max(self.total_time, 0.001),
            'cache_hit_rate': total_hits / max(total_hits + total_misses, 1),
            'cache_size': len(self.eval_cache),
        }


class ONNXModelEvaluator(pyspiel.Evaluator):
    """
    ONNX模型评估器 - 同样需要继承 pyspiel.Evaluator
    """

    def __init__(self, onnx_session, device='cpu'):
        # pyspiel.Evaluator.__init__(self)
        super().__init__()


        self.onnx_session = onnx_session
        self.device = device
        self.input_name = onnx_session.get_inputs()[0].name
        self.policy_output_name = onnx_session.get_outputs()[0].name
        self.value_output_name = onnx_session.get_outputs()[1].name

    def evaluate(self, state: pyspiel.State) -> Tuple[np.ndarray, float]:
        state_tensor = state_to_tensor_via_string(state)
        input_data = state_tensor.cpu().numpy()

        # 增加 batch 维度 [1, C, H, W]
        if len(input_data.shape) == 3:
            input_data = np.expand_dims(input_data, axis=0)

        outputs = self.onnx_session.run(
            [self.policy_output_name, self.value_output_name],
            {self.input_name: input_data}
        )

        policy_logits = outputs[0][0] # 取 batch 第一个
        value = float(outputs[1][0])

        policy = torch.softmax(torch.from_numpy(policy_logits), dim=-1)
        policy_probs, _ = map_policy_to_openspiel(policy, state)

        return policy_probs, value


def create_evaluator_from_model(model_path: str, device='cpu') -> OpenSpielNeuralEvaluator:
    """
    从PyTorch模型文件创建评估器，增强了对 state_dict 的支持
    """
    print(f"Loading model from: {model_path}")

    try:
        # 尝试加载
        loaded_obj = torch.load(model_path, map_location=device, weights_only=False)
    except Exception as e:
        raise RuntimeError(f"Failed to load model file {model_path}: {e}")

    model = None

    # 情况 1: 加载的是完整的模型对象 (Save/Load Entire Model)
    if isinstance(loaded_obj, torch.nn.Module):
        model = loaded_obj

    # 情况 2: 加载的是 state_dict (推荐做法，但需要模型类定义)
    elif isinstance(loaded_obj, dict):
        print("Detected state_dict (dictionary) instead of full model.")
        if GoModel is None:
            raise ImportError("Cannot load state_dict because 'go_model.py' or 'GoModel' class is missing.")

        # 尝试推断配置，或者使用默认配置
        # 假设字典里可能包含 'config' 或 'model_config' 键，如果没有则使用默认
        config = loaded_obj.get('config', {})
        state_dict = loaded_obj.get('state_dict', loaded_obj) # 兼容单纯的 state_dict 或包含元数据的 dict

        # 这里需要根据您的 GoModel 初始化参数进行调整
        # 假设 GoModel(board_size=19, ...)
        try:
            model = GoModel(board_size=19, device=device)
            # 过滤掉不匹配的键 (以防万一)
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
            model.load_state_dict(pretrained_dict, strict=False)
        except Exception as e:
             raise RuntimeError(f"Failed to initialize GoModel from dictionary: {e}")
    else:
        raise TypeError(f"Unsupported object type loaded from {model_path}: {type(loaded_obj)}")

    model.to(device)
    model.eval()

    return OpenSpielNeuralEvaluator(model, device)


def create_evaluator_from_onnx(onnx_path: str, device='cpu') -> ONNXModelEvaluator:
    import onnxruntime as ort
    if device == 'cuda':
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']

    session = ort.InferenceSession(onnx_path, providers=providers)
    return ONNXModelEvaluator(session, device)