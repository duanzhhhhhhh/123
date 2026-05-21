"""
完整修复脚本 - 确保ELA模块正确注册
"""
import os

# 1. 检查block.py中是否有ELA
print("=" * 50)
print("检查模块定义...")
print("=" * 50)

block_path = 'ultralytics/nn/modules/block.py'
with open(block_path, 'r', encoding='utf-8') as f:
    block_content = f.read()

if 'class ELA' in block_content:
    print("✓ block.py中有ELA类定义")
else:
    print("✗ block.py中没有ELA类定义，需要添加")

# 2. 检查__init__.py中是否导入ELA
init_path = 'ultralytics/nn/modules/__init__.py'
with open(init_path, 'r', encoding='utf-8') as f:
    init_content = f.read()

if 'ELA' in init_content:
    print("✓ __init__.py中已导入ELA")
else:
    print("✗ __init__.py中未导入ELA")

# 3. 检查tasks.py中是否导入和解析
tasks_path = 'ultralytics/nn/tasks.py'
with open(tasks_path, 'r', encoding='utf-8') as f:
    tasks_content = f.read()

if 'from .modules import' in tasks_content and 'ELA' in tasks_content.split('from .modules import')[1].split('\n')[0]:
    print("✓ tasks.py中已从modules导入ELA")
elif 'ELA' in tasks_content:
    print("⚠ tasks.py中有ELA但可能导入方式不对")
else:
    print("✗ tasks.py中未导入ELA")

# 4. 测试能否导入
print("\n" + "=" * 50)
print("测试导入...")
print("=" * 50)
try:
    from ultralytics.nn.modules import ELA
    print("✓ 成功导入ELA模块")
except ImportError as e:
    print(f"✗ 导入失败: {e}")

# 5. 列出所有可用的模块
print("\n" + "=" * 50)
print("modules中可用的类:")
print("=" * 50)
try:
    import ultralytics.nn.modules as m
    available = [name for name in dir(m) if not name.startswith('_') and name[0].isupper()]
    print(', '.join(available[:30]))
    if 'ELA' in available:
        print("\n✓ ELA在可用模块列表中")
    else:
        print("\n✗ ELA不在可用模块列表中")
except Exception as e:
    print(f"错误: {e}")
