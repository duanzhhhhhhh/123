"""
YOLO-ESN 自动修改脚本
自动将ELA、SCConv模块集成到ultralytics源码

运行方法：
python auto_modify_ultralytics.py
"""

import os
import sys
import shutil
from pathlib import Path

# ==================== 配置 ====================

# 模块代码
ELA_CODE = '''
class ELA(nn.Module):
    """Enhanced Lightweight Attention - 增强轻量注意力
    
    论文：基于无人机低空近景图像的玉米螟虫害检测方法 (赵峻等, 2025)
    
    通过水平和垂直方向的一维卷积对特征图进行建模，
    增强对空间依赖关系的捕捉能力，同时减少计算量。
    """
    
    def __init__(self, channels, kernel_size=5):
        """
        Args:
            channels: 输入通道数
            kernel_size: 1D卷积核大小，默认5
        """
        super().__init__()
        self.conv_h = nn.Conv1d(channels, channels, kernel_size,
                               padding=(kernel_size-1)//2, bias=False)
        self.conv_w = nn.Conv1d(channels, channels, kernel_size,
                               padding=(kernel_size-1)//2, bias=False)
        self.gn = nn.GroupNorm(max(1, channels//16), channels)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, C, H, W]
        """
        B, C, H, W = x.shape
        # 水平方向：沿H维度平均池化
        x_h = self.conv_w(torch.mean(x, dim=2))
        x_h = self.gn(x_h.unsqueeze(2)).squeeze(2)
        y_w = self.sigmoid(x_h).unsqueeze(2)
        # 垂直方向：沿W维度平均池化
        x_w = self.conv_h(torch.mean(x, dim=3).permute(0, 1, 2))
        x_w = self.gn(x_w.unsqueeze(2)).squeeze(2)
        y_h = self.sigmoid(x_w).unsqueeze(3)
        # 空间加权
        return x * y_w * y_h

'''

SCCONV_CODE = '''
class SCConv(nn.Module):
    """Spatial and Channel Reconstruction Convolution - 空间与通道重构卷积
    
    论文：YOLO-ESN (赵峻等, 2025)
    通过空间重构和通道重构减少特征冗余，提升特征融合效率。
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        mid = int(out_channels * 0.5)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size, stride, kernel_size//2, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(mid*2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )
    
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        return self.conv3(torch.cat([x1, x2], 1))


class C3k2_SCConv(nn.Module):
    """C3k2 with SCConv - 论文中的轻量化模块"""
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Sequential(nn.Conv2d(c1, c_, 1, bias=False), nn.BatchNorm2d(c_), nn.SiLU())
        self.cv2 = nn.Sequential(nn.Conv2d(c1, c_, 1, bias=False), nn.BatchNorm2d(c_), nn.SiLU())
        self.cv3 = nn.Sequential(nn.Conv2d(2*c_, c2, 1, bias=False), nn.BatchNorm2d(c2), nn.SiLU())
        self.m = nn.ModuleList([
            nn.Sequential(
                SCConv(c_, c_),
                nn.Conv2d(c_, c_, 1, bias=False),
                nn.BatchNorm2d(c_),
                nn.SiLU()
            ) for _ in range(n)
        ])
        self.shortcut = shortcut
    
    def forward(self, x):
        y1 = self.cv1(x)
        y2 = self.cv2(x)
        for m in self.m:
            y1 = m(y1)
        if self.shortcut:
            y1 = y1 + y2
        return self.cv3(torch.cat([y1, y2], 1))

'''

# YAML配置
YAML_CONFIG = """# YOLO11n with ELA (Enhanced Lightweight Attention)
# 论文：基于无人机低空近景图像的玉米螟虫害检测方法 (赵峻等, 2025)

nc: 4  # 修改为你的类别数

# Backbone with ELA
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [128, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]]
  - [-1, 1, ELA, [1024]]  # ELA模块

# Head
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, False]]
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, False]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 12], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, False]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 9], 1, Concat, [1]]
  - [-1, 2, C3k2, [1024, True]]
  - [[15, 18, 21], 1, Detect, [nc]]
"""


# ==================== 主函数 ====================

def find_ultralytics_path():
    """查找ultralytics安装路径"""
    try:
        import ultralytics
        path = Path(ultralytics.__path__[0])
        print(f"✓ 找到ultralytics路径: {path}")
        return path
    except ImportError:
        print("✗ 未找到ultralytics，请先安装: pip install ultralytics")
        sys.exit(1)


def backup_file(file_path):
    """备份文件"""
    backup_path = file_path.with_suffix('.bak')
    if not backup_path.exists():
        shutil.copy(file_path, backup_path)
        print(f"✓ 已备份: {backup_path}")
    else:
        print(f"✓ 备份已存在: {backup_path}")


def modify_block_py(ultra_path):
    """修改block.py，添加ELA和SCConv"""
    block_path = ultra_path / "nn" / "modules" / "block.py"
    
    if not block_path.exists():
        print(f"✗ 文件不存在: {block_path}")
        return False
    
    # 备份
    backup_file(block_path)
    
    # 读取文件
    with open(block_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否已添加
    if 'class ELA(nn.Module):' in content:
        print("✓ ELA模块已存在，跳过")
        return True
    
    # 在文件末尾添加
    with open(block_path, 'a', encoding='utf-8') as f:
        f.write("\n\n# ==================== YOLO-ESN 新增模块 ====================\n")
        f.write(ELA_CODE)
        f.write(SCCONV_CODE)
    
    print(f"✓ 已添加ELA和SCConv到: {block_path}")
    return True


def modify_init_py(ultra_path):
    """修改__init__.py，注册模块"""
    init_path = ultra_path / "nn" / "modules" / "__init__.py"
    
    if not init_path.exists():
        print(f"✗ 文件不存在: {init_path}")
        return False
    
    backup_file(init_path)
    
    with open(init_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否已添加
    if 'ELA,' in content:
        print("✓ __init__.py已注册ELA，跳过")
        return True
    
    # 找到from .block import这一行
    lines = content.split('\n')
    for i, line in enumerate(lines):
        if line.startswith('from .block import'):
            # 在这一行的末尾添加
            if line.endswith(')'):
                # 多行导入，找到对应的)
                for j in range(i, len(lines)):
                    if ')' in lines[j]:
                        # 在)前添加
                        lines[j] = lines[j].replace(')', '    ELA,\n    SCConv,\n    C3k2_SCConv,\n)')
                        break
            else:
                # 单行导入，添加到末尾
                lines[i] = line.rstrip() + ', ELA, SCConv, C3k2_SCConv'
            break
    
    with open(init_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"✓ 已在__init__.py注册模块")
    return True


def modify_tasks_py(ultra_path):
    """修改tasks.py，添加解析逻辑"""
    tasks_path = ultra_path / "nn" / "tasks.py"
    
    if not tasks_path.exists():
        print(f"✗ 文件不存在: {tasks_path}")
        return False
    
    backup_file(tasks_path)
    
    with open(tasks_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否已添加
    if 'if m in {ELA}' in content:
        print("✓ tasks.py已添加ELA解析，跳过")
        return True
    
    # 找到parse_model函数中类似的位置
    # 添加ELA和C3k2_SCConv的解析
    
    # 方法：在if m in {C3k2, C3k2_EMA, ...}这类代码块附近添加
    ela_parse = '''
        elif m in {ELA}:
            c1, c2 = ch[f], args[0]
            args = [c1]
        
        elif m in {C3k2_SCConv}:
            c1, c2 = ch[f], args[0]
            args = [c1, c2, n, True]
'''
    
    # 找一个合适的位置插入
    # 在if m in {C3k2, ...}:这类判断附近
    lines = content.split('\n')
    insert_pos = -1
    
    for i, line in enumerate(lines):
        if 'if m in {C3k2' in line or 'elif m in {C3k2' in line:
            # 找到这个代码块的结束位置
            for j in range(i, min(i+20, len(lines))):
                if lines[j].strip() and not lines[j].strip().startswith('#'):
                    if 'elif m in' in lines[j] or 'if m in' in lines[j]:
                        insert_pos = j
                        break
    
    if insert_pos > 0:
        lines.insert(insert_pos, ela_parse)
        with open(tasks_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        print(f"✓ 已在tasks.py添加解析逻辑")
    else:
        print("⚠ 无法自动添加解析逻辑，请手动添加")
        print("请在parse_model函数中添加以下代码：")
        print(ela_parse)
    
    return True


def create_yaml_file():
    """创建yaml配置文件"""
    yaml_path = Path("yolo11n-ela.yaml")
    
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(YAML_CONFIG)
    
    print(f"✓ 已创建yaml配置文件: {yaml_path}")
    return yaml_path


def main():
    """主函数"""
    print("=" * 60)
    print("YOLO-ESN 自动修改脚本")
    print("=" * 60)
    print()
    
    # 1. 找到ultralytics路径
    ultra_path = find_ultralytics_path()
    print()
    
    # 2. 修改block.py
    print("步骤1: 修改block.py...")
    modify_block_py(ultra_path)
    print()
    
    # 3. 修改__init__.py
    print("步骤2: 修改__init__.py...")
    modify_init_py(ultra_path)
    print()
    
    # 4. 修改tasks.py
    print("步骤3: 修改tasks.py...")
    modify_tasks_py(ultra_path)
    print()
    
    # 5. 创建yaml文件
    print("步骤4: 创建yaml配置文件...")
    yaml_path = create_yaml_file()
    print()
    
    # 6. 测试
    print("步骤5: 测试模块...")
    try:
        from ultralytics.nn.modules import ELA, SCConv, C3k2_SCConv
        import torch
        
        x = torch.randn(1, 64, 32, 32)
        ela = ELA(64)
        y = ela(x)
        
        print(f"✓ ELA测试通过: 输入{x.shape} -> 输出{y.shape}")
        print(f"✓ ELA参数量: {sum(p.numel() for p in ela.parameters()):,}")
        print()
        print("=" * 60)
        print("✓ 所有修改完成！")
        print("=" * 60)
        print()
        print("使用方法：")
        print(f"  python train.py --model {yaml_path} --data your_data.yaml")
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        print("请检查修改是否正确")


if __name__ == "__main__":
    main()
