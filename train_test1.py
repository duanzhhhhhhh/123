import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 修改这里选择模型配置
    # 'ultralytics/cfg/models/11/yolo11n-p2.yaml'       → 全改进版（P2+ELA+WIoU+Focal Loss+HSV）
    # 'ultralytics/cfg/models/11/yolo11n_ela_ghost.yaml' → 你之前的ELA+Ghost版
    # 'ultralytics/cfg/models/11/yolo11n.yaml'           → baseline对比用
    model = YOLO('ultralytics/cfg/models/11/yolo11n-ela-ghost.yaml')

    # 加载预训练权重（P2版不能直接加载yolo11n.pt，层不匹配会报错，用不到就注释掉）
    model.load('yolo11n.pt')

    results = model.train(
        data='data.yaml',
        epochs=200,
        batch=8,
        imgsz=640,
        workers=8,
        device=0,
        optimizer='SGD',
        amp=True,
        cache=False,
        close_mosaic=50,
        # === HSV光照增强（方案1）===
        hsv_h=0.015,  # 色相扰动，默认0.015不变
        hsv_s=0.6,  # 饱和度扰动，默认0.5→0.7
        hsv_v=0.45,  # 亮度扰动，默认0.5→0.4（避免过曝）
    )
