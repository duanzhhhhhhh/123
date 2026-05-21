import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 模型数据（严格对照原始代码）
models = {
    '原版YOLOv11n': {
        'params': 2624080,
        'gflops': 6.6,
        'layers': 319,
        'precision': 93.45,
        'recall': 95.16,
        'map50': 0.9647,
        'map50_95': 0.8905,
        'params_reduce': 0,
        'flops_reduce': 0,
        'color': '#4472C4'
    },
    'Ghost版': {
        'params': 2532416,
        'gflops': 6.1,
        'layers': 331,
        'precision': 92.43,
        'recall': 95.54,
        'map50': 0.9603,
        'map50_95': 0.8840,
        'params_reduce': 3.5,
        'flops_reduce': 7.6,
        'color': '#ED7D31'
    },
    'Ghost-Lite版': {
        'params': 2048656,
        'gflops': 5.6,
        'layers': 317,
        'precision': 92.78,
        'recall': 95.26,
        'map50': 0.9605,
        'map50_95': 0.8667,
        'params_reduce': 21.9,
        'flops_reduce': 15.2,
        'color': '#70AD47'
    },
    'ECA版': {
        'params': 2944664,
        'gflops': 8.9,
        'layers': 253,
        'precision': 90.20,
        'recall': 90.33,
        'map50': 0.9486,
        'map50_95': 0.8497,
        'params_reduce': -12.2,
        'flops_reduce': -34.8,
        'color': '#A020F0'
    },
    'ELA版': {
        'params': 2660000,
        'gflops': 6.8,
        'layers': 331,
        'precision': 97.52,
        'recall': 91.64,
        'map50': 0.9752,
        'map50_95': 0.8926,
        'params_reduce': 1.4,
        'flops_reduce': -3.0,
        'color': '#FF6B6B'
    },
    'ELA+Ghost版': {
        'params': 2825990,
        'gflops': 6.5,
        'layers': 331,
        'precision': 98.37,
        'recall': 93.68,
        'map50': 0.9624,
        'map50_95': 0.9030,
        'params_reduce': 7.7,
        'flops_reduce': 1.5,
        'color': '#00CED1'
    }
}

model_names = list(models.keys())
colors = [models[m]['color'] for m in model_names]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor('white')
plt.subplots_adjust(left=0.08, right=0.95, top=0.95, bottom=0.08, hspace=0.35, wspace=0.25)

# ========== 图1：参数量对比 ==========
ax1 = axes[0, 0]
params = [models[m]['params'] / 1000000 for m in model_names]
bars1 = ax1.bar(model_names, params, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_title('参数量对比 (M)', fontsize=12, fontweight='bold')
ax1.set_ylabel('参数量（百万）', fontsize=10)
ax1.tick_params(axis='x', labelsize=9, rotation=15)
for bar, val in zip(bars1, params):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
             f'{val:.2f}M', ha='center', fontsize=9, fontweight='bold')
ax1.set_ylim(0, max(params) * 1.15)

# ========== 图2：计算量对比 ==========
ax2 = axes[0, 1]
gflops = [models[m]['gflops'] for m in model_names]
bars2 = ax2.bar(model_names, gflops, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_title('计算量对比 (GFLOPs)', fontsize=12, fontweight='bold')
ax2.set_ylabel('GFLOPs', fontsize=10)
ax2.tick_params(axis='x', labelsize=9, rotation=15)
for bar, val in zip(bars2, gflops):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
             f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')
ax2.set_ylim(0, max(gflops) * 1.15)

# ========== 图3：检测精度对比（多指标） ==========
ax3 = axes[1, 0]
x = np.arange(len(model_names))
width = 0.25

precision = [models[m]['precision'] for m in model_names]
recall = [models[m]['recall'] for m in model_names]
map50 = [models[m]['map50'] * 100 for m in model_names]

rects1 = ax3.bar(x - width, precision, width, label='Precision', color='#5B9BD5', edgecolor='black')
rects2 = ax3.bar(x, recall, width, label='Recall', color='#ED7D31', edgecolor='black')
rects3 = ax3.bar(x + width, map50, width, label='mAP@0.5', color='#70AD47', edgecolor='black')

# 标注数值
for rects in [rects1, rects2, rects3]:
    for rect in rects:
        height = rect.get_height()
        ax3.text(rect.get_x() + rect.get_width() / 2., height + 0.2,
                 f'{height:.1f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

ax3.set_title('检测精度对比 (%)', fontsize=12, fontweight='bold')
ax3.set_ylabel('指标值 (%)', fontsize=10)
ax3.set_xticks(x)
ax3.set_xticklabels(model_names, fontsize=9, rotation=15)
ax3.legend(fontsize=9)
ax3.set_ylim(85, 102)

# ========== 图4：mAP@50-95对比 ==========
ax4 = axes[1, 1]
map50_95 = [models[m]['map50_95'] * 100 for m in model_names]
bars4 = ax4.bar(model_names, map50_95, color=colors, edgecolor='black', linewidth=1.5)

# 基线参考线
baseline = models['原版YOLOv11n']['map50_95'] * 100
ax4.axhline(y=baseline, color='red', linestyle='--', linewidth=1.5, label=f'基线 {baseline:.2f}%')

for bar, val in zip(bars4, map50_95):
    ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
             f'{val:.2f}%', ha='center', fontsize=9, fontweight='bold')

ax4.set_title('mAP@50-95对比 (%)', fontsize=12, fontweight='bold')
ax4.set_ylabel('mAP@50-95 (%)', fontsize=10)
ax4.tick_params(axis='x', labelsize=9, rotation=15)
ax4.legend(fontsize=9)
ax4.set_ylim(82, 93)



# 导出JPG
output_path = '消融实验对比图.jpg'
fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f'已保存: {output_path}')

# 同时导出PDF矢量图
pdf_path = '消融实验对比图.pdf'
fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
print(f'已保存: {pdf_path}')

plt.close()
