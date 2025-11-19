"""
AlphaZero进化管理器
负责模型版本管理、训练状态跟踪、中断恢复等
"""

import os
import json
import shutil
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np


class EvolutionManager:
    """AlphaZero进化系统管理器"""

    def __init__(self, project_root: str = "."):
        self.project_root = project_root
        self.models_dir = os.path.join(project_root, "models")
        self.data_dir = os.path.join(project_root, "data")
        self.logs_dir = os.path.join(project_root, "logs")

        # 确保目录存在
        os.makedirs(os.path.join(self.models_dir, "history"), exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "history"), exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

        # 状态文件路径
        self.state_file = os.path.join(self.logs_dir, "evolution_state.json")
        self.arena_results_file = os.path.join(self.logs_dir, "arena_results.json")
        self.training_log_file = os.path.join(self.logs_dir, "training.log")

        # 加载或初始化状态
        self.state = self._load_state()

    def _load_state(self) -> Dict:
        """加载进化状态"""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Failed to load state file: {e}")

        # 初始状态
        return {
            "current_version": 0,
            "generation": 0,
            "phase": "ready",  # ready, selfplay, training, arena, completed
            "best_model_path": os.path.join(self.models_dir, "best_model.pth"),
            "candidate_model_path": os.path.join(self.models_dir, "candidate.pth"),
            "current_data_path": os.path.join(self.data_dir, "buffer.npz"),
            "start_time": None,
            "last_checkpoint": None,
            "total_games_generated": 0,
            "total_training_hours": 0.0,
            "best_win_rate": 0.0,
            "evolution_history": []
        }

    def _save_state(self):
        """保存进化状态"""
        self.state["last_checkpoint"] = datetime.now().isoformat()
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2)

    def start_new_generation(self) -> int:
        """开始新的进化世代"""
        self.state["generation"] += 1
        self.state["phase"] = "selfplay"
        self.state["start_time"] = datetime.now().isoformat()
        self._save_state()

        self._log(f"Starting generation {self.state['generation']}")
        return self.state["generation"]

    def complete_selfplay(self, num_games: int, data_path: str):
        """完成自我对弈阶段"""
        self.state["phase"] = "training"
        self.state["total_games_generated"] += num_games

        # 归档生成的数据
        if os.path.exists(data_path):
            archive_path = os.path.join(
                self.data_dir, "history",
                f"gen_{self.state['generation']:03d}_data.npz"
            )
            shutil.copy2(data_path, archive_path)
            self.state["current_data_path"] = archive_path

        self._save_state()
        self._log(f"Self-play completed: {num_games} games generated")

    def complete_training(self, candidate_path: str, training_metrics: Dict):
        """完成训练阶段"""
        self.state["phase"] = "arena"
        self.state["candidate_model_path"] = candidate_path

        # 记录训练指标
        self.state["last_training_metrics"] = training_metrics
        self._save_state()

        self._log(f"Training completed. Candidate: {candidate_path}")

    def complete_arena(self, win_rate: float, num_games: int) -> bool:
        """完成竞技场评估，返回是否升级模型"""
        generation = self.state["generation"]

        # 记录竞技场结果
        result = {
            "generation": generation,
            "timestamp": datetime.now().isoformat(),
            "win_rate": win_rate,
            "num_games": num_games,
            "candidate_model": self.state["candidate_model_path"],
            "best_model": self.state["best_model_path"]
        }

        # 保存到竞技场历史
        arena_history = []
        if os.path.exists(self.arena_results_file):
            with open(self.arena_results_file, 'r') as f:
                arena_history = json.load(f)
        arena_history.append(result)

        with open(self.arena_results_file, 'w') as f:
            json.dump(arena_history, f, indent=2)

        # 判断是否升级
        upgraded = False
        if win_rate > 0.55:  # 胜率超过55%
            # 升级模型
            old_best = self.state["best_model_path"]
            new_best = os.path.join(self.models_dir, "best_model.pth")

            # 归档旧模型
            version_path = os.path.join(
                self.models_dir, "history",
                f"ver_{generation:03d}.pth"
            )
            shutil.copy2(old_best, version_path)

            # 设置新模型为最佳
            shutil.copy2(self.state["candidate_model_path"], new_best)

            # 更新状态
            self.state["current_version"] = generation
            self.state["best_win_rate"] = win_rate
            upgraded = True

            self._log(f"Model upgraded! Version {generation} with win rate {win_rate:.3f}")
        else:
            self._log(f"Model not upgraded. Win rate: {win_rate:.3f} (threshold: 0.55)")

        # 清理候选模型
        if os.path.exists(self.state["candidate_model_path"]):
            os.remove(self.state["candidate_model_path"])

        # 重置状态准备下一代
        self.state["phase"] = "ready"
        self._save_state()

        return upgraded

    def get_current_best_model(self) -> str:
        """获取当前最佳模型路径"""
        return self.state["best_model_path"]

    def get_current_data_path(self) -> str:
        """获取当前数据路径"""
        return os.path.join(self.data_dir, "buffer.npz")

    def resume_from_checkpoint(self) -> Optional[str]:
        """从中断点恢复，返回当前阶段"""
        if self.state["phase"] == "ready":
            return None  # 没有中断的任务

        phase = self.state["phase"]
        generation = self.state["generation"]

        self._log(f"Resuming from checkpoint: generation {generation}, phase {phase}")
        return phase

    def validate_model_files(self) -> bool:
        """验证必要的模型文件是否存在"""
        best_model = self.state["best_model_path"]
        if not os.path.exists(best_model):
            self._log(f"Error: Best model not found at {best_model}")
            return False
        return True

    def get_evolution_stats(self) -> Dict:
        """获取进化统计信息"""
        stats = {
            "current_generation": self.state["generation"],
            "current_version": self.state["current_version"],
            "total_games": self.state["total_games_generated"],
            "best_win_rate": self.state["best_win_rate"],
            "phase": self.state["phase"]
        }

        # 读取竞技场历史
        if os.path.exists(self.arena_results_file):
            with open(self.arena_results_file, 'r') as f:
                arena_history = json.load(f)
            stats["total_arena_games"] = len(arena_history)
            if arena_history:
                recent_win_rates = [r["win_rate"] for r in arena_history[-5:]]
                stats["recent_avg_win_rate"] = np.mean(recent_win_rates)

        return stats

    def _log(self, message: str):
        """记录日志"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"

        print(log_message)

        # 写入日志文件
        with open(self.training_log_file, 'a') as f:
            f.write(log_message + "\n")

    def save_training_checkpoint(self, epoch: int, loss: float, metrics: Dict):
        """保存训练检查点"""
        checkpoint = {
            "generation": self.state["generation"],
            "epoch": epoch,
            "loss": loss,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat()
        }

        checkpoint_file = os.path.join(
            self.logs_dir, f"training_checkpoint_gen_{self.state['generation']}.json"
        )

        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint, f, indent=2)

