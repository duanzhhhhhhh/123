import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

model = YOLO('runs/detect/train10/weights/best.pt')
model.export(format='onnx', imgsz=320)
print("导出完成！")