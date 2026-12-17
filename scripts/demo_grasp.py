"""
完整抓取演示脚本
整合：仿真 + 视觉检测 + 指令解析

用法：
  python scripts/demo_grasp.py              # 仿真模式，抓取杯子
  python scripts/demo_grasp.py --sort       # 分拣模式
  python scripts/demo_grasp.py --cmd "帮我拿红色的杯子"  # 指令模式
"""
import sys
import os
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.grasp_scene import GraspScene
from nlp.command_parser import CommandParser


def demo_single_grasp(scene, obj_name='cup'):
    """演示：抓取单个物体"""
    print(f"\n{'='*50}")
    print(f"🎯 演示：抓取 {obj_name}")
    print(f"{'='*50}")
    
    # 获取物体位置
    try:
        obj_pos = scene.get_object_pos(obj_name)
        print(f"检测到物体: {obj_name}")
        print(f"位置: ({obj_pos[0]:.3f}, {obj_pos[1]:.3f}, {obj_pos[2]:.3f})")
    except:
        print(f"❌ 找不到物体: {obj_name}")
        return False
    
    # 抓取
    scene.pick_and_place(
        pick_x=obj_pos[0], pick_y=obj_pos[1], pick_z=obj_pos[2],
        place_x=0.3, place_y=-0.25, place_z=0.06,
        lift_height=0.15
    )
    
    print(f"\n✅ {obj_name} 抓取完成!")
    return True


def demo_sort(scene):
    """演示：多物体分拣"""
    print(f"\n{'='*50}")
    print(f"📦 演示：多物体分拣")
    print(f"{'='*50}")
    
    # 待分拣的物体（模拟检测结果）
    objects = [
        {'name': 'cup', 'color': 'blue', 'pos': None},
        {'name': 'bottle', 'color': 'orange', 'pos': None},
        {'name': 'box_green', 'color': 'green', 'pos': None},
        {'name': 'box_red', 'color': 'red', 'pos': None},
    ]
    
    # 获取每个物体的位置
    for obj in objects:
        try:
            obj['pos'] = scene.get_object_pos(obj['name'])
        except:
            print(f"⚠️  找不到物体: {obj['name']}")
            obj['pos'] = None
    
    # 分拣规则：暖色（红/橙）放左边，冷色（蓝/绿）放右边
    left_color = {'red', 'orange'}
    right_color = {'blue', 'green'}
    
    left_x, right_x = 0.25, 0.5
    base_y = -0.2
    count = 0
    
    for obj in objects:
        if obj['pos'] is None:
            continue
        
        # 确定放置位置
        if obj['color'] in left_color:
            place_x = left_x
            side = '左边'
        else:
            place_x = right_x
            side = '右边'
        
        place_y = base_y + count * 0.08
        
        print(f"\n分拣 {obj['color']}色的 {obj['name']} → {side}")
        
        scene.pick_and_place(
            pick_x=obj['pos'][0], pick_y=obj['pos'][1], pick_z=obj['pos'][2],
            place_x=place_x, place_y=place_y, place_z=0.06,
            lift_height=0.15
        )
        count += 1
    
    print(f"\n✅ 分拣完成! 共处理 {count} 个物体")
    return True


def demo_command(scene, command):
    """演示：语音/文字指令抓取"""
    print(f"\n{'='*50}")
    print(f"🎤 指令演示")
    print(f"{'='*50}")
    print(f"指令: \"{command}\"")
    
    # 解析指令
    parser = CommandParser()
    result, explanation = parser.parse_and_explain(command)
    print(f"理解: {explanation}")
    
    if result['action'] == 'unknown':
        print("❌ 无法理解指令")
        return False
    
    if result['object'] is None:
        print("⚠️  未指定物体，默认抓取杯子")
        obj_name = 'cup'
    else:
        # YOLO 类别名 → 仿真物体名映射
        name_map = {
            'cup': 'cup',
            'bottle': 'bottle',
            'book': 'box_green',  # 用绿色方块代替书本
            'cell phone': 'box_red',  # 用红色方块代替手机
            'mouse': 'box_green',
            'box': 'box_green',
        }
        obj_name = name_map.get(result['object'], 'cup')
    
    # 模拟"检测到目标"
    try:
        obj_pos = scene.get_object_pos(obj_name)
        print(f"定位到目标: {obj_name}")
    except:
        print(f"❌ 找不到物体 {obj_name}")
        return False
    
    # 确定放置位置
    if result['target_position'] == 'left':
        place_x, place_y = 0.2, -0.2
    elif result['target_position'] == 'right':
        place_x, place_y = 0.5, -0.2
    else:
        place_x, place_y = 0.35, -0.2
    
    # 执行抓取
    print(f"\n开始执行...")
    scene.pick_and_place(
        pick_x=obj_pos[0], pick_y=obj_pos[1], pick_z=obj_pos[2],
        place_x=place_x, place_y=place_y, place_z=0.06,
        lift_height=0.15
    )
    
    print(f"\n✅ 指令执行完成!")
    return True


def main():
    parser = argparse.ArgumentParser(description='RoboGrasp 演示')
    parser.add_argument('--mode', choices=['single', 'sort', 'command'], default='single',
                       help='演示模式')
    parser.add_argument('--cmd', type=str, default='帮我拿杯子',
                       help='指令模式下的指令文字')
    parser.add_argument('--obj', type=str, default='cup',
                       help='单物体模式下的物体名')
    args = parser.parse_args()
    
    print("🦾 RoboGrasp 视觉抓取系统 - 仿真演示")
    print("=" * 50)
    
    # 初始化场景
    print("\n初始化仿真场景...")
    scene = GraspScene()
    print("✅ 场景初始化完成")
    
    start_time = time.time()
    
    if args.mode == 'single':
        demo_single_grasp(scene, args.obj)
    elif args.mode == 'sort':
        demo_sort(scene)
    elif args.mode == 'command':
        demo_command(scene, args.cmd)
    
    elapsed = time.time() - start_time
    print(f"\n⏱️  总耗时: {elapsed:.2f}s (仿真物理时间约 8-20s)")
    print("\n🎉 演示结束!")


if __name__ == "__main__":
    main()
