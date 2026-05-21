import sys, os
import numpy as np
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
import cv2
from ultralytics import YOLO
from collections import Counter

# ===================== 你的最优权重文件路径【已配置好，不用改】 =====================
BEST_MODEL_PATH = r"D:\YOLO系列\YOLOv11\ultralytics-8.3.23\ultralytics-8.3.23\runs\detect\train5\weights\best.pt"

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.xiaolian_ui()
        self.con = 0.4  # 玉米叶病害最优置信度
        self.current_annotated_image = None
        self.detection_type = None
        self.result = None
        self.model = None
        self.flag = 0
        # 自动加载最优模型
        self.auto_load_best_model()

    # 解决OpenCV中文路径读取失败
    def cv_imread(self, img_path):
        cv_img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), -1)
        return cv_img if len(cv_img.shape) == 3 else cv2.cvtColor(cv_img, cv2.COLOR_GRAY2BGR)

    # 自动加载最优权重模型
    def auto_load_best_model(self):
        if os.path.exists(BEST_MODEL_PATH):
            try:
                self.model = YOLO(BEST_MODEL_PATH)
                QMessageBox.information(self, "加载成功", "✅ 玉米叶病害最优权重模型加载完成！\n可直接进行检测！")
            except Exception as e:
                QMessageBox.critical(self, "加载失败", f"❌ 模型加载出错：{str(e)}\n请检查权重文件路径！")
                self.model = None
        else:
            QMessageBox.warning(self, "路径错误", f"❌ 未找到权重文件！\n{str(BEST_MODEL_PATH)}")
            self.model = None

    def xiaolian_ui(self):
        self.setWindowTitle("玉米叶病害识别系统 - YOLOv11")
        self.setFixedSize(1380, 590)

        main_layout = QHBoxLayout()
        left_panel = QVBoxLayout()
        left_panel.setContentsMargins(10, 20, 10, 20)
        left_panel.setSpacing(15)

        button_layout = QVBoxLayout()
        button_layout.setSpacing(12)

        self.load_model_button = QPushButton("📁 更换模型")
        self.image_detect_button = QPushButton("🖼️ 图片检测")
        self.folder_detect_button = QPushButton("📂 文件夹检测")
        self.save_button = QPushButton("💾 保存结果")
        self.exit_button = QPushButton("❌ 退出程序")

        for btn in [self.load_model_button, self.image_detect_button,
                    self.folder_detect_button, self.save_button, self.exit_button]:
            btn.setFixedSize(145, 35)
            btn.setCursor(Qt.PointingHandCursor)
            button_layout.addWidget(btn)

        button_layout.addStretch(1)

        status_group = QGroupBox("玉米叶病害统计信息")
        status_group.setStyleSheet("""
            QGroupBox {border: none;background: rgba(245, 245, 245, 0.9);border-radius: 8px;padding: 10px;}
            QGroupBox::title {subcontrol-origin: margin;left: 10px;padding: 0 5px;color: #2980b9;font: bold 14px "Segoe UI";background: transparent;}
        """)
        status_layout = QVBoxLayout()
        self.output_text = QTextEdit(self)
        self.output_text.setReadOnly(True)
        self.output_text.setStyleSheet("""
            background: white;border: 1px solid #dcdcdc;border-radius: 5px;padding: 8px;font: 13px "Segoe UI";color: #2c3e50;min-height: 150px;
        """)
        status_layout.addWidget(self.output_text)
        status_group.setLayout(status_layout)
        status_layout.addStretch()

        left_panel.addLayout(button_layout)
        left_panel.addWidget(status_group)

        right_panel = QHBoxLayout()
        right_panel.setContentsMargins(10, 0, 10, 0)

        self.label1 = QLabel()
        self.label1.setAlignment(Qt.AlignCenter)
        self.label1.setMinimumSize(580, 560)
        self.label1.setMaximumSize(580, 560)
        self.label1.setStyleSheet('''border:3px solid #6950a1; background-color: black;border-radius: 8px;''')

        self.label2 = QLabel()
        self.label2.setAlignment(Qt.AlignCenter)
        self.label2.setMinimumSize(580, 560)
        self.label2.setMaximumSize(580, 560)
        self.label2.setStyleSheet('''border:3px solid #6950a1; background-color: black;border-radius: 8px;''')

        right_panel.addWidget(self.label1)
        right_panel.addSpacing(15)
        right_panel.addWidget(self.label2)

        main_layout.addLayout(left_panel, 1)
        main_layout.addLayout(right_panel, 3)

        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        self.load_model_button.clicked.connect(self.load_model)
        self.image_detect_button.clicked.connect(self.select_image)
        self.folder_detect_button.clicked.connect(self.detect_folder)
        self.save_button.clicked.connect(self.save_detection)
        self.exit_button.clicked.connect(self.exit_application)

        button_style = """
        QPushButton {background-color: #f0f0f0;border: 2px solid #d0d0d0;border-radius: 6px;color: #404040;font: bold 13px "Microsoft YaHei";padding: 8px 12px;text-align: center;transition: all 0.3s;}
        QPushButton:hover {background-color: #e0e0e0;border-color: #c0c0c0;color: #202020;}
        QPushButton:pressed {background-color: #d0d0d0;border-color: #b0b0b0;}
        """
        for btn in [self.load_model_button, self.image_detect_button,
                    self.folder_detect_button, self.save_button, self.exit_button]:
            btn.setStyleSheet(button_style)

    def save_detection(self):
        if self.detection_type != "image" or self.current_annotated_image is None:
            QMessageBox.warning(self, "温馨提示", "暂无检测结果可保存！")
            return
        self.save_image(self.current_annotated_image)

    def save_image(self, image):
        file_name, _ = QFileDialog.getSaveFileName(None, "保存病害检测结果", "", "JPEG图片 (*.jpg);;PNG图片 (*.png);;所有文件 (*)")
        if file_name:
            cv2.imencode(os.path.splitext(file_name)[1], image)[1].tofile(file_name)
            QMessageBox.information(self, "保存成功", "玉米叶病害检测结果已保存！")

    def detect_folder(self):
        if self.model is None:
            QMessageBox.warning(self, "温馨提示", "请先加载玉米叶病害YOLOv11模型！")
            return
        self.label1.clear()
        self.label2.clear()
        self.output_text.clear()
        folder_path = QFileDialog.getExistingDirectory(self, "选择玉米叶图片文件夹")
        self.flag = 1
        if folder_path:
            image_suffix = (".jpg", ".jpeg", ".png", ".bmp")
            image_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(image_suffix)]
            if not image_paths:
                QMessageBox.warning(self, "温馨提示", "该文件夹下无图片文件！")
                return
            for image_path in image_paths:
                self.detect_image(image_path)
                QApplication.processEvents()

    def select_image(self):
        if self.model is None:
            QMessageBox.warning(self, "温馨提示", "请先加载玉米叶病害YOLOv11模型！")
            return
        image_path, _ = QFileDialog.getOpenFileName(None, "选择玉米叶图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
        self.flag = 0
        if image_path:
            self.detect_image(image_path)

    def detect_image(self, image_path):
        try:
            image = self.cv_imread(image_path)
            if image is None or len(image) == 0:
                return
            self.detection_type = "image"
            if self.flag == 0:
                results = self.model.predict(image, conf=self.con, verbose=False)
            elif self.flag == 1:
                results = self.model.predict(image, save=False, conf=self.con, verbose=False)

            annotated_image = results[0].plot()
            self.current_annotated_image = annotated_image.copy()
            self.result = results

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            qimage1 = QImage(image_rgb.data, image_rgb.shape[1], image_rgb.shape[0], QImage.Format_RGB888)
            self.label1.setPixmap(QPixmap.fromImage(qimage1).scaled(self.label1.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

            anno_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            qimage2 = QImage(anno_rgb.data, anno_rgb.shape[1], anno_rgb.shape[0], QImage.Format_RGB888)
            self.label2.setPixmap(QPixmap.fromImage(qimage2).scaled(self.label2.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

            self.display_statistics()
        except Exception as e:
            QMessageBox.warning(self, "检测失败", f"图片检测出错：{str(e)}")

    def stat(self):
        detected_classes = []
        target_range = {0, 1, 2, 3}  # 精准对应你的data.yaml 4类ID
        if self.result is None:
            return None
        for r in self.result:
            classes = r.boxes.cls.cpu().numpy().astype(int).tolist()
            detected_classes.extend([cls for cls in classes if cls in target_range])
        class_counts = Counter(detected_classes)
        return dict(class_counts)

    def display_statistics(self):
        class_counts = self.stat()
        if class_counts is None or not class_counts:
            self.output_text.setText('未检测到玉米叶片！')
            return
        # 精准对应你的data.yaml：0=大斑病 1=锈病 2=灰斑病 3=健康叶
        class_labels = {
            0: "玉米大斑病",
            1: "玉米锈病",
            2: "玉米灰斑病",
            3: "健康玉米叶"
        }
        output_string = ""
        total_num = 0
        for class_id, count in class_counts.items():
            label = class_labels.get(class_id, f"未知类别{class_id}")
            output_string += f"{label}: {count} 片\n"
            total_num += count
        output_string += f"\n总计检测叶片: {total_num} 片"
        self.output_text.setText(output_string)

    def load_model(self):
        model_path, _ = QFileDialog.getOpenFileName(None, "选择玉米叶病害YOLOv11模型", "", "YOLO模型 (*.pt);;所有文件 (*)")
        if model_path:
            try:
                self.model = YOLO(model_path)
                QMessageBox.information(self, "加载成功", "✅ 玉米叶病害YOLOv11模型加载完成！")
            except Exception as e:
                QMessageBox.critical(self, "加载失败", f"❌ 模型加载出错：{str(e)}")
                self.model = None

    def exit_application(self):
        self.close()
        sys.exit(app.exec_())

# ===================== 程序入口【无登录、无密码，直接启动】 =====================
if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())