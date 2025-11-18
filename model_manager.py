"""
模型管理工具

提供模型版本管理、比较、分析等功能。
"""

import os
import json
import glob
import argparse
from datetime import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path


class ModelManager:
    """模型管理器"""

    def __init__(self, models_dir: str = "models"):
        """
        初始化模型管理器

        Args:
            models_dir: 模型根目录
        """
        self.models_dir = Path(models_dir)
        self.latest_dir = self.models_dir / "latest"

    def list_sessions(self, training_mode: str = None) -> List[Dict[str, Any]]:
        """
        列出所有训练会话

        Args:
            training_mode: 训练模式过滤 (random, selfplay, mixed等)

        Returns:
            会话信息列表
        """
        sessions = []

        for session_dir in self.models_dir.iterdir():
            if not session_dir.is_dir() or session_dir.name == "latest":
                continue

            # 解析会话ID
            session_id = session_dir.name
            if not self._is_valid_session_id(session_id):
                continue

            # 检查训练模式过滤
            if training_mode and not session_id.endswith(f"_{training_mode}"):
                continue

            # 读取元数据
            metadata = self.load_metadata(session_id)
            if metadata:
                sessions.append({
                    'session_id': session_id,
                    'session_dir': str(session_dir),
                    'metadata': metadata,
                    'created_time': self._parse_timestamp_from_session_id(session_id)
                })

        return sorted(sessions, key=lambda x: x['created_time'], reverse=True)

    def load_metadata(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        加载训练会话的元数据

        Args:
            session_id: 会话ID

        Returns:
            元数据字典，如果不存在返回None
        """
        metadata_path = self.models_dir / session_id / "metadata.json"
        if not metadata_path.exists():
            return None

        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load metadata for {session_id}: {e}")
            return None

    def get_model_files(self, session_id: str) -> List[str]:
        """
        获取训练会话中的模型文件

        Args:
            session_id: 会话ID

        Returns:
            模型文件路径列表
        """
        session_dir = self.models_dir / session_id
        if not session_dir.exists():
            return []

        model_files = []
        for pattern in ["*.pth", "*.onnx"]:
            model_files.extend(glob.glob(str(session_dir / pattern)))

        return sorted(model_files)

    def get_latest_models(self) -> Dict[str, str]:
        """
        获取最新模型的符号链接

        Returns:
            模型名到实际路径的映射
        """
        latest_models = {}

        if not self.latest_dir.exists():
            return latest_models

        for link_path in self.latest_dir.iterdir():
            if link_path.is_symlink():
                try:
                    actual_path = os.path.realpath(link_path)
                    latest_models[link_path.name] = actual_path
                except OSError:
                    continue

        return latest_models

    def compare_sessions(self, session1: str, session2: str) -> Dict[str, Any]:
        """
        比较两个训练会话的性能

        Args:
            session1: 第一个会话ID
            session2: 第二个会话ID

        Returns:
            比较结果
        """
        metadata1 = self.load_metadata(session1)
        metadata2 = self.load_metadata(session2)

        if not metadata1 or not metadata2:
            return {"error": "One or both sessions not found"}

        comparison = {
            'session1': session1,
            'session2': session2,
            'session1_info': metadata1.get('session_info', {}),
            'session2_info': metadata2.get('session_info', {}),
            'performance_comparison': {},
            'training_comparison': {},
        }

        # 比较性能指标
        metrics1 = metadata1.get('performance_metrics', {})
        metrics2 = metadata2.get('performance_metrics', {})

        for key in ['loss', 'accuracy']:
            if key in metrics1 and key in metrics2:
                val1 = metrics1[key]
                val2 = metrics2[key]
                better = "lower" if key == "loss" else "higher"
                winner = session1 if (val1 < val2 if key == "loss" else val1 > val2) else session2

                comparison['performance_comparison'][key] = {
                    'session1': val1,
                    'session2': val2,
                    'better': better,
                    'winner': winner
                }

        return comparison

    def cleanup_old_sessions(self, days: int = 30, dry_run: bool = True) -> List[str]:
        """
        清理旧的训练会话

        Args:
            days: 保留天数
            dry_run: 是否只显示要删除的文件而不实际删除

        Returns:
            要删除的会话列表
        """
        cutoff_time = datetime.now().timestamp() - (days * 24 * 3600)
        sessions_to_delete = []

        for session_dir in self.models_dir.iterdir():
            if not session_dir.is_dir() or session_dir.name == "latest":
                continue

            session_time = session_dir.stat().st_mtime
            if session_time < cutoff_time:
                sessions_to_delete.append(session_dir.name)

        if sessions_to_delete:
            print(f"Sessions to delete (older than {days} days):")
            for session_id in sessions_to_delete:
                print(f"  - {session_id}")

            if not dry_run:
                for session_id in sessions_to_delete:
                    session_path = self.models_dir / session_id
                    self._delete_directory(session_path)
                    print(f"Deleted: {session_id}")
            else:
                print("(Dry run - use --no-dry-run to actually delete)")

        return sessions_to_delete

    def analyze_session_trend(self, session_id: str) -> Dict[str, Any]:
        """
        分析单个训练会话的趋势

        Args:
            session_id: 会话ID

        Returns:
            趋势分析结果
        """
        metadata = self.load_metadata(session_id)
        if not metadata:
            return {"error": "Session not found"}

        version_history = metadata.get('version_history', [])
        if not version_history:
            return {"error": "No version history available"}

        # 分析损失趋势
        losses = []
        epochs = []

        for i, record in enumerate(version_history):
            train_metrics = record.get('train_metrics', {})
            if 'loss' in train_metrics:
                losses.append(train_metrics['loss'])
                epochs.append(record.get('epoch', i + 1))

        trend_analysis = {
            'session_id': session_id,
            'total_epochs': len(version_history),
            'final_loss': losses[-1] if losses else None,
            'best_loss': min(losses) if losses else None,
            'loss_improvement': losses[0] - losses[-1] if len(losses) > 1 else 0,
            'epochs': epochs,
            'losses': losses,
        }

        # 计算学习曲线特征
        if len(losses) > 2:
            # 简单的收敛性分析
            recent_losses = losses[-min(10, len(losses)):]
            improvement_ratio = (recent_losses[0] - recent_losses[-1]) / recent_losses[0]

            trend_analysis.update({
                'converging': improvement_ratio > 0.01,
                'stabilized': improvement_ratio < 0.001,
                'recent_improvement': improvement_ratio,
            })

        return trend_analysis

    def print_session_summary(self, session_id: str):
        """
        打印训练会话的摘要信息

        Args:
            session_id: 会话ID
        """
        metadata = self.load_metadata(session_id)
        if not metadata:
            print(f"Session {session_id} not found")
            return

        session_info = metadata.get('session_info', {})
        model_config = metadata.get('model_config', {})
        training_config = metadata.get('training_config', {})
        performance_metrics = metadata.get('performance_metrics', {})
        version_history = metadata.get('version_history', [])

        print(f"\n{'='*60}")
        print(f"Session Summary: {session_id}")
        print(f"{'='*60}")

        print(f"\n📊 Session Info:")
        print(f"  Training Mode: {session_info.get('training_mode', 'unknown')}")
        print(f"  Start Time: {session_info.get('start_time', 'unknown')}")
        print(f"  End Time: {session_info.get('end_time', 'unknown')}")
        print(f"  Total Epochs: {session_info.get('total_epochs', len(version_history))}")
        print(f"  Device: {session_info.get('device', 'unknown')}")

        print(f"\n🏗️ Model Config:")
        print(f"  Board Size: {model_config.get('board_size', 'unknown')}")
        print(f"  Channels: {model_config.get('num_channels', 'unknown')}")
        print(f"  Residual Blocks: {model_config.get('num_residual_blocks', 'unknown')}")
        print(f"  Parameters: {session_info.get('model_parameters', 'unknown')}")

        print(f"\n🎯 Training Config:")
        print(f"  Learning Rate: {training_config.get('learning_rate', 'unknown')}")
        print(f"  Batch Size: {training_config.get('batch_size', 'unknown')}")
        print(f"  Games: {training_config.get('num_games', 'unknown')}")

        print(f"\n📈 Performance:")
        print(f"  Final Loss: {performance_metrics.get('loss', 'unknown'):.4f}")
        print(f"  Accuracy: {performance_metrics.get('accuracy', 'unknown'):.4f}")
        print(f"  Best Epoch: {session_info.get('best_epoch', 'unknown')}")

        print(f"\n📁 Model Files:")
        model_files = self.get_model_files(session_id)
        for file_path in model_files:
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"  {os.path.basename(file_path)}: {file_size:.1f}MB")

        print(f"{'='*60}")

    # 私有辅助方法
    def _is_valid_session_id(self, session_id: str) -> bool:
        """检查是否为有效的会话ID"""
        # 格式: YYYYMMDD_HHMMSS_mode
        if '_' not in session_id:
            return False

        parts = session_id.split('_')
        if len(parts) < 3:  # 至少需要: date, time, mode
            return False

        # 检查日期时间格式
        datetime_part = parts[0] + parts[1]
        if len(datetime_part) != 12:
            return False

        try:
            datetime.strptime(datetime_part, "%Y%m%d%H%M%S")
            return True
        except ValueError:
            return False

    def _parse_timestamp_from_session_id(self, session_id: str) -> datetime:
        """从会话ID解析时间戳"""
        parts = session_id.split('_')
        datetime_part = parts[0] + parts[1]
        return datetime.strptime(datetime_part, "%Y%m%d%H%M%S")

    def _delete_directory(self, path: Path):
        """安全删除目录"""
        import shutil
        shutil.rmtree(path, ignore_errors=True)


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description="GoBattle Model Management Tool")
    parser.add_argument('--models-dir', default='models', help='Models directory path')
    parser.add_argument('command', choices=['list', 'show', 'compare', 'trend', 'cleanup'],
                       help='Command to execute')

    # list命令参数
    parser.add_argument('--mode', help='Filter by training mode')

    # show命令参数
    parser.add_argument('--session', help='Session ID to show details')

    # compare命令参数
    parser.add_argument('--session1', help='First session ID to compare')
    parser.add_argument('--session2', help='Second session ID to compare')

    # cleanup命令参数
    parser.add_argument('--days', type=int, default=30, help='Delete sessions older than N days')
    parser.add_argument('--no-dry-run', action='store_true', help='Actually delete files')

    args = parser.parse_args()

    manager = ModelManager(args.models_dir)

    try:
        if args.command == 'list':
            sessions = manager.list_sessions(args.mode)
            if not sessions:
                print("No sessions found")
                return

            print(f"Found {len(sessions)} training sessions:")
            for session in sessions:
                metadata = session['metadata']
                session_info = metadata.get('session_info', {})
                performance = metadata.get('performance_metrics', {})

                print(f"\n📁 {session['session_id']}")
                print(f"  Mode: {session_info.get('training_mode', 'unknown')}")
                print(f"  Time: {session_info.get('start_time', 'unknown')}")
                print(f"  Loss: {performance.get('loss', 'unknown'):.4f}")
                print(f"  Epochs: {len(metadata.get('version_history', []))}")

        elif args.command == 'show':
            if not args.session:
                print("Error: --session is required for show command")
                return

            manager.print_session_summary(args.session)

        elif args.command == 'compare':
            if not args.session1 or not args.session2:
                print("Error: --session1 and --session2 are required for compare command")
                return

            comparison = manager.compare_sessions(args.session1, args.session2)
            if 'error' in comparison:
                print(f"Error: {comparison['error']}")
                return

            print(f"\nComparing {args.session1} vs {args.session2}:")
            print(f"{'='*50}")

            # 显示性能比较
            for metric, data in comparison['performance_comparison'].items():
                print(f"\n📊 {metric.title()}:")
                print(f"  {args.session1}: {data['session1']:.4f}")
                print(f"  {args.session2}: {data['session2']:.4f}")
                print(f"  Winner: {data['winner']} ({data['better']})")

        elif args.command == 'trend':
            if not args.session:
                print("Error: --session is required for trend command")
                return

            trend = manager.analyze_session_trend(args.session)
            if 'error' in trend:
                print(f"Error: {trend['error']}")
                return

            print(f"\n📈 Training Trend Analysis for {args.session}:")
            print(f"  Total Epochs: {trend['total_epochs']}")
            print(f"  Final Loss: {trend['final_loss']:.4f}")
            print(f"  Best Loss: {trend['best_loss']:.4f}")
            print(f"  Loss Improvement: {trend['loss_improvement']:.4f}")

            if 'converging' in trend:
                print(f"  Converging: {'✓' if trend['converging'] else '✗'}")
                print(f"  Stabilized: {'✓' if trend['stabilized'] else '✗'}")
                print(f"  Recent Improvement: {trend['recent_improvement']:.4f}")

        elif args.command == 'cleanup':
            deleted = manager.cleanup_old_sessions(args.days, not args.no_dry_run)
            if not deleted:
                print("No sessions to delete")
            else:
                print(f"\n{'Deleted' if args.no_dry_run else 'Would delete'} {len(deleted)} sessions")

    except KeyboardInterrupt:
        print("\nOperation interrupted")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == '__main__':
    main()