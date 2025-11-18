"""
goBattle对弈平台

支持AI模型对战、可视化和功能测试。
"""

import argparse
import os
import sys

# 标准库
from pathlib import Path

# 本地模块
from src.utils.config import Config, default_config
from src.model.inference import ONNXInference
from src.game.engine import GoGame


def run_ai_battle(model1_path: str, model2_path: str, num_games: int = 5,
                  board_size: int = 19, move_delay: int = 500,
                  display_mode: str = 'gui', show_probabilities: bool = True):
    """
    运行AI模型对弈

    Args:
        model1_path: 模型1的ONNX文件路径
        model2_path: 模型2的ONNX文件路径
        num_games: 对弈局数
        board_size: 棋盘大小
        move_delay: 落子延迟（毫秒）
        display_mode: 显示模式 ('gui', 'text', 'both')
        show_probabilities: 是否显示概率
    """
    try:
        # 导入GUI模块（如果可用）
        from src.gui.renderer import GoGUI
        use_gui = True
    except ImportError:
        print("GUI not available, running in text mode")
        use_gui = False

    # 检查模型文件是否存在
    for model_path, model_name in [(model1_path, "Model 1"), (model2_path, "Model 2")]:
        if not os.path.exists(model_path):
            print(f"Error: {model_name} not found at {model_path}")
            print("Please train a model first by running: python train.py")
            sys.exit(1)

    print("=" * 60)
    print("GoBattle AI Battle Platform")
    print("=" * 60)
    print(f"Model 1: {model1_path}")
    print(f"Model 2: {model2_path}")
    print(f"Number of games: {num_games}")
    print(f"Board size: {board_size}")
    print(f"Move delay: {move_delay}ms")
    print("=" * 60)

    # 创建AI玩家
    player1 = ONNXInference(model1_path, board_size)
    player2 = ONNXInference(model2_path, board_size)

    # 根据显示模式选择执行方式
    if display_mode == 'gui' and use_gui:
        # 实时GUI模式
        print("Starting real-time GUI battle...")
        run_realtime_gui_battle(player1, player2, num_games, board_size, move_delay, show_probabilities)
    elif display_mode == 'text':
        # 纯文本模式
        run_text_mode_battle(player1, player2, num_games, board_size)
    elif display_mode == 'both' and use_gui:
        # 文本模式 + GUI模式（先文本后GUI）
        print("Running text mode battle first...")
        results = run_text_mode_battle(player1, player2, num_games, board_size)
        print("\nStarting GUI replay...")
        run_realtime_gui_battle(player1, player2, num_games, board_size, move_delay, show_probabilities)
        return results
    else:
        # 回退到文本模式
        print(f"GUI not available or invalid display mode '{display_mode}', falling back to text mode")
        run_text_mode_battle(player1, player2, num_games, board_size)


def run_text_mode_battle(player1: ONNXInference, player2: ONNXInference, num_games: int, board_size: int):
    """
    运行纯文本模式的AI对弈

    Args:
        player1: 玩家1的AI推理引擎
        player2: 玩家2的AI推理引擎
        num_games: 对弈局数
        board_size: 棋盘大小

    Returns:
        dict: 结果统计
    """
    print(f"\n{'='*60}")
    print("Text Mode Battle")
    print(f"{'='*60}")

    # 统计结果
    results = {"Player 1": 0, "Player 2": 0, "Draw": 0}

    # 进行对弈
    for game_idx in range(num_games):
        print(f"\n=== Game {game_idx + 1}/{num_games} ===")

        # 创建新游戏
        game = GoGame(board_size)

        # 交替先后手
        player1_is_black = (game_idx % 2 == 0)

        max_moves = board_size * board_size * 2  # 最大手数

        for move_count in range(max_moves):
            if game.is_game_over():
                break

            current_player = "Player 1" if game.current_player == (1 if player1_is_black else 2) else "Player 2"

            print(f"Move {move_count + 1}: {current_player} ({'Black' if game.current_player == 1 else 'White'})")

            # 选择落子
            if game.current_player == (1 if player1_is_black else 2):
                move = player1.select_move(game, temperature=0.1)
            else:
                move = player2.select_move(game, temperature=0.1)

            # 执行落子
            if move == (-1, -1):
                print(f"{current_player} passes")
                game.make_move(-1, -1)
            else:
                print(f"{current_player} plays at ({move[0]}, {move[1]})")
                if not game.make_move(move[0], move[1]):
                    print(f"Invalid move by {current_player}!")
                    break

        # 计算得分
        black_score, white_score = game.simple_score()
        print(f"Final score: Black {black_score:.1f}, White {white_score:.1f}")

        # 判断胜负
        if player1_is_black:
            if black_score > white_score:
                winner = "Player 1"
            elif black_score < white_score:
                winner = "Player 2"
            else:
                winner = "Draw"
        else:
            if white_score > black_score:
                winner = "Player 1"
            elif white_score < black_score:
                winner = "Player 2"
            else:
                winner = "Draw"

        results[winner] += 1
        print(f"Winner: {winner}")

    # 显示总结果
    print(f"\n{'='*60}")
    print("Final Results:")
    print(f"{'='*60}")
    for player, wins in results.items():
        print(f"{player}: {wins} wins")

    return results


def run_realtime_gui_battle(player1: ONNXInference, player2: ONNXInference, num_games: int,
                           board_size: int, move_delay: int, show_probabilities: bool = True):
    """
    运行实时GUI模式的AI对弈

    Args:
        player1: 玩家1的AI推理引擎
        player2: 玩家2的AI推理引擎
        num_games: 对弈局数
        board_size: 棋盘大小
        move_delay: 落子延迟（毫秒）
        show_probabilities: 是否显示落子概率（暂未实现，保留参数）
    """
    from src.gui.renderer import GoGUI

    print(f"\n{'='*60}")
    print("Real-Time GUI Battle")
    print(f"{'='*60}")

    # 创建GUI界面
    gui = GoGUI(board_size=board_size)

    # 运行GUI对战（当前版本暂不支持show_probabilities参数）
    # TODO: 后续版本将增强GUI以支持概率热图显示
    print("Note: Probability display will be available in future versions")
    gui.run_battle(player1, player2, num_games, move_delay)


def test_model(model_path: str, board_size: int = 19, num_moves: int = 10):
    """
    测试单个模型

    Args:
        model_path: 模型路径
        board_size: 棋盘大小
        num_moves: 测试手数
    """
    print(f"Testing model: {model_path}")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        sys.exit(1)

    # 创建AI玩家
    player = ONNXInference(model_path, board_size)

    # 创建游戏
    game = GoGame(board_size)

    print(f"Playing {num_moves} moves...")

    for i in range(num_moves):
        if game.is_game_over():
            break

        print(f"\nMove {i + 1}: {'Black' if game.current_player == 1 else 'White'}")

        # 选择落子
        move = player.select_move(game, temperature=0.5)

        # 执行落子
        if move == (-1, -1):
            print("Pass")
            game.make_move(-1, -1)
        else:
            print(f"Play at ({move[0]}, {move[1]})")
            if not game.make_move(move[0], move[1]):
                print("Invalid move!")
                break

        # 获取落子概率
        probabilities = player.get_move_probabilities(game)
        top_moves = []
        for row in range(board_size):
            for col in range(board_size):
                prob = probabilities[row, col]
                if prob > 0.01:  # 只显示概率大于1%的位置
                    top_moves.append(((row, col), prob))

        top_moves.sort(key=lambda x: x[1], reverse=True)
        print("Top moves:")
        for (row, col), prob in top_moves[:5]:
            print(f"  ({row}, {col}): {prob:.3f}")

    print("\nTest completed!")


def main():
    """主程序入口"""
    parser = argparse.ArgumentParser(description='GoBattle AI Battle Platform')
    parser.add_argument('--mode', choices=['battle', 'test'], default='battle',
                        help='Mode: battle (AI vs AI) or test (test single model)')
    parser.add_argument('--model1', type=str, default='models/go_model.onnx',
                        help='Path to the first ONNX model')
    parser.add_argument('--model2', type=str, default='models/go_model.onnx',
                        help='Path to the second ONNX model')
    parser.add_argument('--model', type=str, help='Path to model for test mode')
    parser.add_argument('--games', type=int, default=5,
                        help='Number of games to play (default: 5)')
    parser.add_argument('--moves', type=int, default=10,
                        help='Number of moves for test mode (default: 10)')
    parser.add_argument('--board-size', type=int, default=19,
                        help='Board size (default: 19)')
    parser.add_argument('--delay', type=int, default=500,
                        help='Delay between moves in milliseconds (default: 500)')
    parser.add_argument('--display-mode', choices=['gui', 'text', 'both'], default='gui',
                        help='Display mode: gui (real-time GUI), text (text only), both (text + GUI)')
    parser.add_argument('--no-gui', action='store_true',
                        help='Disable GUI (equivalent to --display-mode text)')
    parser.add_argument('--show-prob', action='store_true',
                        help='Show move probabilities (GUI mode only)')

    args = parser.parse_args()

    # 加载配置
    config = default_config
    if args.board_size:
        config.board_size = args.board_size

    # 根据模式执行
    if args.mode == 'battle':
        # 处理显示模式
        if args.no_gui:
            display_mode = 'text'
        else:
            display_mode = args.display_mode

        run_ai_battle(
            model1_path=args.model1,
            model2_path=args.model2,
            num_games=args.games,
            board_size=config.board_size,
            move_delay=args.delay,
            display_mode=display_mode,
            show_probabilities=args.show_prob
        )
    elif args.mode == 'test':
        model_path = args.model or args.model1
        test_model(
            model_path=model_path,
            board_size=config.board_size,
            num_moves=args.moves
        )


if __name__ == '__main__':
    main()