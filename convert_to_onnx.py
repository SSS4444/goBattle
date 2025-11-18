"""
将训练好的.pth模型转换为ONNX格式
"""

import torch
from go_model import GoModel
import os

def convert_pth_to_onnx(pth_path: str, onnx_path: str = None):
    """
    将.pth文件转换为ONNX格式
    Args:
        pth_path: .pth文件路径
        onnx_path: 输出的.onnx文件路径（可选）
    """
    if not os.path.exists(pth_path):
        print(f"错误：找不到文件 {pth_path}")
        return False

    # 如果没有指定输出路径，自动生成
    if onnx_path is None:
        onnx_path = pth_path.replace('.pth', '.onnx')

    try:
        # 加载检查点
        print(f"正在加载检查点 {pth_path}...")
        checkpoint = torch.load(pth_path, map_location='cpu')

        # 打印checkpoint的keys，诊断问题
        print(f"\n检查点包含的键: {checkpoint.keys()}")

        board_size = checkpoint.get('board_size', 19)
        num_channels = checkpoint.get('num_channels', 128)
        num_residual_blocks = checkpoint.get('num_residual_blocks', 10)

        print(f"\n模型信息：")
        print(f"  棋盘大小: {board_size}")
        print(f"  通道数: {num_channels}")
        print(f"  残差块数: {num_residual_blocks}")

        # 创建模型
        print(f"\n正在创建模型...")
        model = GoModel(board_size, num_channels, num_residual_blocks)

        # 加载权重前，检查模型参数
        print(f"模型创建完成，参数数量: {sum(p.numel() for p in model.parameters())}")

        # 🔥 关键：加载模型权重
        print(f"\n正在加载模型权重...")
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ 权重加载成功")

        # 设置为评估模式
        model.eval()

        # 验证权重是否真的加载了
        # 检查第一层卷积的权重
        first_layer_weight = model.conv_input.weight.data
        print(f"\n验证权重加载:")
        print(f"  第一层权重形状: {first_layer_weight.shape}")
        print(f"  第一层权重均值: {first_layer_weight.mean().item():.6f}")
        print(f"  第一层权重标准差: {first_layer_weight.std().item():.6f}")

        # 如果均值和标准差都接近初始化值，可能权重没加载
        if abs(first_layer_weight.mean().item()) < 0.01 and abs(first_layer_weight.std().item() - 0.1) < 0.05:
            print("⚠️ 警告：权重看起来像是随机初始化的，可能没有正确加载！")

        # 计算模型参数大小
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        print(f"\n模型参数大小: {param_size / 1024:.2f} KB")

        # 导出为ONNX
        print(f"\n正在导出为ONNX格式...")
        dummy_input = torch.randn(1, 3, board_size, board_size)

        # 先测试一下前向传播
        print("测试前向传播...")
        with torch.no_grad():
            test_output = model(dummy_input)
            print(f"  Policy输出形状: {test_output[0].shape}")
            print(f"  Value输出形状: {test_output[1].shape}")

        # 导出ONNX
        print("\n开始导出ONNX...")
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,  # 🔥 必须为True
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['policy', 'value'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'policy': {0: 'batch_size'},
                'value': {0: 'batch_size'}
            },
            dynamo=False,  # 使用旧版导出器
            verbose=False
        )

        # 验证ONNX文件大小
        onnx_size = os.path.getsize(onnx_path)
        print(f"\n✅ ONNX导出完成")
        print(f"ONNX文件大小: {onnx_size / 1024:.2f} KB")

        # 根据参数大小判断是否正常
        expected_size = param_size / 1024
        if onnx_size < expected_size * 0.8:  # 如果小于期望大小的80%
            print(f"⚠️ 警告：ONNX文件大小异常！")
            print(f"   期望大小约: {expected_size:.2f} KB")
            print(f"   实际大小: {onnx_size / 1024:.2f} KB")
            print(f"   可能原因：权重未正确导出")
            return False

        print(f"\n✅ 转换成功！ONNX文件已保存到: {onnx_path}")

        # 验证ONNX模型
        print("\n验证ONNX模型...")
        try:
            import onnx
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            print("✅ ONNX模型验证通过")
        except ImportError:
            print("⚠️ 未安装onnx库，跳过验证（可选）")
        except Exception as e:
            print(f"⚠️ ONNX模型验证失败: {e}")

        return True

    except Exception as e:
        print(f"\n❌ 转换失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数 - 程序入口"""
    print("=" * 60)
    print("PyTorch模型转ONNX工具")
    print("=" * 60)

    # 默认路径
    pth_path = "models/go_model.pth"

    # 检查文件是否存在
    if not os.path.exists(pth_path):
        print(f"\n未找到默认的.pth文件: {pth_path}")
        pth_path = input("请输入.pth文件路径: ").strip()

        if not pth_path:
            print("❌ 未提供文件路径，退出程序")
            return

        if not os.path.exists(pth_path):
            print(f"❌ 文件不存在: {pth_path}")
            return

    # 询问是否自定义输出路径
    custom_output = input("\n是否自定义输出路径？(y/n，默认n): ").strip().lower()
    onnx_path = None
    if custom_output == 'y':
        onnx_path = input("请输入输出的.onnx文件路径: ").strip()
        if not onnx_path:
            onnx_path = None
            print("使用默认输出路径")

    # 执行转换
    print("\n" + "=" * 60)
    success = convert_pth_to_onnx(pth_path, onnx_path)
    print("=" * 60)

    if success:
        print("\n✅ 转换完成！现在您可以使用ONNX文件进行推理了。")
    else:
        print("\n❌ 转换失败，请检查错误信息。")
        print("\n可能的解决方案：")
        print("1. 检查.pth文件是否正确保存了model_state_dict")
        print("2. 尝试重新训练模型")
        print("3. 确认模型结构与保存时一致")


if __name__ == "__main__":
    main()