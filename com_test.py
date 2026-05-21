import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class YOLOCompareGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv11 模型对比工具")
        self.root.geometry("1600x950")
        self.root.configure(bg='#f0f0f0')

        # 真实模型数据 - 4个模型
        self.models = {
            '原版 YOLOv11n': {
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

        self.create_widgets()

    def create_widgets(self):
        # 标题栏
        title_frame = tk.Frame(self.root, bg='#2E75B6', height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)

        title_label = tk.Label(title_frame,
                               text="YOLOv11 模型效果对比分析",
                               font=('微软雅黑', 20, 'bold'),
                               fg='white', bg='#2E75B6')
        title_label.pack(pady=15)

        # 主内容区域
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # 左侧：数据表格
        self.create_table(main_frame)

        # 右侧：图表
        self.create_charts(main_frame)

    def create_table(self, parent):
        table_frame = tk.LabelFrame(parent, text=" 参数对比表 ",
                                    font=('微软雅黑', 12, 'bold'),
                                    bg='white', fg='#333')
        table_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10)

        # 表格样式
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Custom.Treeview',
                        font=('微软雅黑', 10),
                        rowheight=32,
                        background='white')
        style.configure('Custom.Treeview.Heading',
                        font=('微软雅黑', 10, 'bold'),
                        background='#2E75B6',
                        foreground='white')

        # 创建表格
        columns = ('模型版本', '参数量', 'GFLOPs', '层数', 'Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95', '参数变化', '计算变化')
        tree = ttk.Treeview(table_frame, columns=columns, show='headings',
                            style='Custom.Treeview', height=6)

        # 设置列 - 缩小表格宽度
        col_widths = [100, 70, 55, 40, 65, 60, 65, 85, 65, 65]
        for col, width in zip(columns, col_widths):
            tree.heading(col, text=col)
            tree.column(col, width=width, anchor='center')

        # 填充数据
        for name, data in self.models.items():
            tree.insert('', 'end', values=(
                name,
                f'{data["params"]:,}',
                f'{data["gflops"]:.1f}',
                data['layers'],
                f'{data["precision"]:.2f}%',
                f'{data["recall"]:.2f}%',
                f'{data["map50"]:.4f}',
                f'{data["map50_95"]:.4f}',
                f'{data["params_reduce"]:+.1f}%' if data["params_reduce"] != 0 else '-',
                f'{data["flops_reduce"]:+.1f}%' if data["flops_reduce"] != 0 else '-'
            ))

        tree.pack(padx=10, pady=10)

        # 结论框
        conclusion_frame = tk.LabelFrame(table_frame, text=" 分析结论 ",
                                         font=('微软雅黑', 11, 'bold'),
                                         bg='white', fg='#333')
        conclusion_frame.pack(fill=tk.X, padx=10, pady=10)

        conclusions = [
            "🏆 mAP@50最高：ELA版 (97.52%)",
            "🏆 mAP@50-95最高：ELA+Ghost版 (90.30%)",
            "⚡ 最轻量化：Ghost-Lite版 (参数减少21.9%)",
            "✅ 综合最佳：ELA+Ghost版 (精度高、轻量化)"
        ]

        for text in conclusions:
            lbl = tk.Label(conclusion_frame, text=text,
                           font=('微软雅黑', 10),
                           fg='#2E75B6', bg='white',
                           anchor='w')
            lbl.pack(fill=tk.X, padx=10, pady=3)

    def create_charts(self, parent):
        chart_frame = tk.LabelFrame(parent, text=" 可视化对比 ",
                                    font=('微软雅黑', 12, 'bold'),
                                    bg='white', fg='#333')
        chart_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 创建Figure - 增大尺寸
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.patch.set_facecolor('white')
        plt.subplots_adjust(left=0.08, right=0.95, top=0.95, bottom=0.1, hspace=0.35, wspace=0.25)

        model_names = list(self.models.keys())
        colors = [self.models[m]['color'] for m in model_names]

        # 图1：参数量对比
        ax1 = axes[0, 0]
        params = [self.models[m]['params'] / 1000000 for m in model_names]
        bars1 = ax1.bar(model_names, params, color=colors, edgecolor='black', linewidth=1.5)
        ax1.set_title('参数量对比 (M)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('参数量 (百万)', fontsize=10)
        ax1.tick_params(axis='x', labelsize=9, rotation=10)
        for bar, val in zip(bars1, params):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{val:.2f}M', ha='center', fontsize=9, fontweight='bold')
        ax1.set_ylim(0, max(params) * 1.15)

        # 图2：计算量对比
        ax2 = axes[0, 1]
        gflops = [self.models[m]['gflops'] for m in model_names]
        bars2 = ax2.bar(model_names, gflops, color=colors, edgecolor='black', linewidth=1.5)
        ax2.set_title('计算量对比 (GFLOPs)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('GFLOPs', fontsize=10)
        ax2.tick_params(axis='x', labelsize=9, rotation=10)
        for bar, val in zip(bars2, gflops):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')
        ax2.set_ylim(0, max(gflops) * 1.15)

        # 图3：精度对比（多指标）
        ax3 = axes[1, 0]
        x = np.arange(len(model_names))
        width = 0.25

        precision = [self.models[m]['precision'] for m in model_names]
        recall = [self.models[m]['recall'] for m in model_names]
        map50 = [self.models[m]['map50'] * 100 for m in model_names]

        rects1 = ax3.bar(x - width, precision, width, label='Precision', color='#5B9BD5', edgecolor='black')
        rects2 = ax3.bar(x, recall, width, label='Recall', color='#ED7D31', edgecolor='black')
        rects3 = ax3.bar(x + width, map50, width, label='mAP@0.5×100', color='#70AD47', edgecolor='black')

        ax3.set_title('检测性能对比 (%)', fontsize=12, fontweight='bold')
        ax3.set_ylabel('指标值 (%)', fontsize=10)
        ax3.set_xticks(x)
        ax3.set_xticklabels(model_names, fontsize=9, rotation=10)
        ax3.legend(fontsize=9)
        ax3.set_ylim(85, 100)

        # 图4：轻量化效果对比
        ax4 = axes[1, 1]
        params_reduce = [max(0, self.models[m]['params_reduce']) for m in model_names]
        flops_reduce = [max(0, self.models[m]['flops_reduce']) for m in model_names]

        rects1 = ax4.bar(x - width / 2, params_reduce, width, label='参数减少',
                         color='#5B9BD5', edgecolor='black')
        rects2 = ax4.bar(x + width / 2, flops_reduce, width, label='计算量减少',
                         color='#ED7D31', edgecolor='black')

        ax4.set_title('轻量化效果对比 (%)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('减少比例 (%)', fontsize=10)
        ax4.set_xticks(x)
        ax4.set_xticklabels(model_names, fontsize=9, rotation=10)
        ax4.legend(fontsize=9)
        ax4.set_ylim(0, 25)

        plt.tight_layout()

        # 嵌入到Tkinter
        canvas = FigureCanvasTkAgg(fig, chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)


if __name__ == '__main__':
    root = tk.Tk()
    app = YOLOCompareGUI(root)
    root.mainloop()