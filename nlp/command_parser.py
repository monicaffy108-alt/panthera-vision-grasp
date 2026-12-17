"""
自然语言指令解析模块
从语音/文字指令中提取抓取目标（物体 + 颜色 + 数量 + 位置等）
"""
import re


class CommandParser:
    """指令解析器"""
    
    # 常见物体名称映射（口语 → YOLO 类别名）
    OBJECT_MAP = {
        '杯子': 'cup',
        '水杯': 'cup',
        'cup': 'cup',
        '瓶子': 'bottle',
        '矿泉水': 'bottle',
        'bottle': 'bottle',
        '书': 'book',
        '书本': 'book',
        'book': 'book',
        '手机': 'cell phone',
        '电话': 'cell phone',
        'phone': 'cell phone',
        '鼠标': 'mouse',
        'mouse': 'mouse',
        '盒子': 'box',
        '方块': 'box',
        'box': 'box',
    }
    
    # 颜色映射
    COLOR_MAP = {
        '红色': 'red',
        '红': 'red',
        'red': 'red',
        '蓝色': 'blue',
        '蓝': 'blue',
        'blue': 'blue',
        '绿色': 'green',
        '绿': 'green',
        'green': 'green',
        '橙色': 'orange',
        '橙': 'orange',
        'orange': 'orange',
        '黄色': 'yellow',
        '黄': 'yellow',
        'yellow': 'yellow',
    }
    
    # 动作关键词
    ACTIONS = ['抓', '拿', '取', '捡', '递', 'pick', 'grab', 'get', 'take']
    SORT_ACTIONS = ['分类', '分拣', '整理', '放', '摆', 'sort', 'arrange']
    
    # 位置关键词
    POSITION_MAP = {
        '左边': 'left',
        '左面': 'left',
        '左': 'left',
        '右边': 'right',
        '右面': 'right',
        '右': 'right',
        '前面': 'front',
        '前面': 'front',
        '后面': 'back',
        '中间': 'center',
    }
    
    # 数量词
    QUANTITY_PATTERNS = [
        r'(\d+)\s*个',
        r'(\d+)\s*只',
        r'all',
        r'全部',
        r'所有',
        r'每一个',
    ]
    
    def parse(self, text):
        """
        解析指令
        返回 dict: {
            'action': 'grasp' | 'sort' | 'unknown',
            'object': 'cup' | None,
            'color': 'red' | None,
            'quantity': 1 | 'all',
            'position': 'left' | None,
            'target_position': 'right' | None,
            'raw_text': 原始文本
        }
        """
        text = text.lower().strip()
        result = {
            'action': 'unknown',
            'object': None,
            'color': None,
            'quantity': 1,
            'position': None,
            'target_position': None,
            'raw_text': text
        }
        
        # 判断动作类型
        if any(kw in text for kw in self.SORT_ACTIONS):
            result['action'] = 'sort'
        elif any(kw in text for kw in self.ACTIONS):
            result['action'] = 'grasp'
        
        # 提取物体
        for keyword, obj_name in self.OBJECT_MAP.items():
            if keyword.lower() in text:
                result['object'] = obj_name
                break
        
        # 提取颜色
        for keyword, color_name in self.COLOR_MAP.items():
            if keyword.lower() in text:
                result['color'] = color_name
                break
        
        # 提取数量
        for pattern in self.QUANTITY_PATTERNS:
            match = re.search(pattern, text)
            if match:
                if match.group(0) in ['all', '全部', '所有', '每一个']:
                    result['quantity'] = 'all'
                else:
                    result['quantity'] = int(match.group(1))
                break
        
        # 提取位置（简单处理：找"把...放到/移到/放到...左边/右边"模式）
        # 抓取目标位置
        for keyword, pos in self.POSITION_MAP.items():
            if keyword in text:
                if result['action'] == 'sort':
                    # 分拣动作：位置是目标位置
                    if '到' + keyword in text or '在' + keyword in text:
                        result['target_position'] = pos
                else:
                    # 抓取动作：位置描述物体在哪里
                    result['position'] = pos
                break
        
        # 特殊模式："把 A 放到 B"
        sort_pattern = r'把(.+?)(放|移|摆|放去|放到|移到).*?(左边|右边|前面|后面|中间)'
        match = re.search(sort_pattern, text)
        if match:
            result['action'] = 'sort'
            obj_part = match.group(1)
            pos_part = match.group(3)
            
            # 从物体部分提取物体和颜色
            for keyword, obj_name in self.OBJECT_MAP.items():
                if keyword in obj_part:
                    result['object'] = obj_name
                    break
            for keyword, color_name in self.COLOR_MAP.items():
                if keyword in obj_part:
                    result['color'] = color_name
                    break
            
            result['target_position'] = self.POSITION_MAP.get(pos_part, None)
        
        return result
    
    def parse_and_explain(self, text):
        """解析并返回人类可读的解释"""
        result = self.parse(text)
        
        action_cn = {'grasp': '抓取', 'sort': '分拣', 'unknown': '未知动作'}[result['action']]
        obj_cn = result['object'] or '未指定'
        color_cn = result['color'] or '任意颜色'
        qty_cn = '全部' if result['quantity'] == 'all' else f"{result['quantity']}个"
        
        explanation = f"理解为：{action_cn} {color_cn}的{obj_cn}，数量：{qty_cn}"
        if result['target_position']:
            explanation += f"，放到{result['target_position']}"
        
        return result, explanation


# ========== 测试 ==========
if __name__ == "__main__":
    parser = CommandParser()
    
    test_cases = [
        "帮我拿起杯子",
        "把红色的杯子拿给我",
        "抓一下那个蓝色的瓶子",
        "把所有红色的放到左边",
        "把杯子放到右边",
        "分拣一下这些方块，绿色的放左边，红色的放右边",
        "拿 3 个瓶子",
    ]
    
    for cmd in test_cases:
        result, explanation = parser.parse_and_explain(cmd)
        print(f"指令: {cmd}")
        print(f"  → {explanation}")
        print(f"  → 详情: {result}")
        print()
    
    print("✅ 指令解析模块测试完成")
