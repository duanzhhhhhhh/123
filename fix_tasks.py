# -*- coding: utf-8 -*-
"""
修复 BiFPN_Add parse_model 构建逻辑
问题：ultralytics用 m(*args) 构建模块，但BiFPN_Add需要c1_list
解决：改BiFPN_Add.__init__签名，让它能被 m(*args) 正确调用
"""

import os
import re

BASE = r"D:\YOLO系列\YOLOv11\ultralytics-8.3.23\ultralytics-8.3.23"
CONV_FILE = os.path.join(BASE, "ultralytics", "nn", "modules", "conv.py")
TASKS_FILE = os.path.join(BASE, "ultralytics", "nn", "tasks.py")


def fix_bifpn_class():
    """修改 BiFPN_Add 类 - 把 c1_list 改为在 forward 中动态获取"""
    print("[1] 修复 BiFPN_Add 类")
    with open(CONV_FILE, 'r', encoding='utf-8') as f:
        content = f.read()

    # 删除旧的 BiFPN_Add 类
    content = re.sub(
        r'\n\nclass BiFPN_Add\(nn\.Module\):.*?return self\.act\(self\.bn\(x\)\)\n',
        '', content, flags=re.DOTALL
    )

    # 新版：__init__只接收c2，投影层在第一次forward时懒初始化
    new_class = '''


class BiFPN_Add(nn.Module):
    """BiFPN加权特征融合 - 兼容ultralytics m(*args)调用方式，懒初始化投影层"""

    def __init__(self, c2, epsilon=1e-4):
        super().__init__()
        self.c2 = c2
        self.epsilon = epsilon
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)
        self._projections = None  # 懒初始化

    def _init_projections(self, x_list):
        """第一次forward时根据实际输入通道初始化投影层"""
        c1_list = [x.shape[1] for x in x_list]
        self._projections = nn.ModuleList([
            nn.Conv2d(c1, self.c2, 1, bias=False).to(x_list[0].device)
            for c1 in c1_list
        ])

    def forward(self, x_list):
        if self._projections is None:
            self._init_projections(x_list)
        w = torch.relu(self.weights)
        w = w / (torch.sum(w, dim=0, keepdim=True) + self.epsilon)
        projected = [proj(x) for proj, x in zip(self._projections, x_list)]
        x = sum(wi * xi for wi, xi in zip(w, projected))
        return self.act(self.bn(x))
'''
    content += new_class
    with open(CONV_FILE, 'w', encoding='utf-8') as f:
        f.write(content)
    print("  [✓] BiFPN_Add 类已修复")


def fix_parse_model():
    """简化 parse_model 中 BiFPN_Add 的构建逻辑"""
    print("\n[2] 修复 parse_model")
    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        if 'elif m is BiFPN_Add:' in line:
            indent = len(line) - len(line.lstrip())
            sp = ' ' * indent
            lines[i] = f'{sp}elif m is BiFPN_Add:\n'
            lines[i + 1] = f'{sp}    c2 = args[0]\n'
            lines[i + 2] = f'{sp}    m_ = BiFPN_Add(c2)\n'
            # 确保第4行是空行
            if i + 3 < len(lines):
                lines[i + 3] = f'{sp}\n'
            print(f"  [✓] 第{i+1}行 BiFPN_Add 构建逻辑已简化")
            break

    with open(TASKS_FILE, 'w', encoding='utf-8') as f:
        f.writelines(lines)

    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    try:
        compile(content, TASKS_FILE, 'exec')
        print("  [✓] 语法OK")
    except SyntaxError as e:
        print(f"  [✗] {e}")


def main():
    print("=" * 50)
    print("  修复 BiFPN_Add 构建逻辑")
    print("=" * 50)
    fix_bifpn_class()
    fix_parse_model()
    print("\n完成！重新训练")


if __name__ == '__main__':
    main()
