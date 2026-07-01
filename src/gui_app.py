import sys

import cv2
import torch
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget
from ultralytics import YOLO


class VideoPlayer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv8 Helmet/Person Detection")
        self.setFixedSize(860, 520)

        self.model = YOLO("weights/best.pt")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

        self.capture = None
        self.video_file = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.image_label = QLabel()
        self.image_label.setFixedSize(640, 480)
        self.image_label.setStyleSheet("background-color: black;")

        self.open_camera_button = QPushButton("打开摄像头")
        self.open_video_button = QPushButton("选择视频")
        self.play_button = QPushButton("开始检测")
        self.stop_button = QPushButton("停止")

        self.open_camera_button.clicked.connect(self.start_camera)
        self.open_video_button.clicked.connect(self.select_video)
        self.play_button.clicked.connect(self.start_video)
        self.stop_button.clicked.connect(self.stop)

        button_layout = QVBoxLayout()
        button_layout.addWidget(self.open_camera_button)
        button_layout.addWidget(self.open_video_button)
        button_layout.addWidget(self.play_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addStretch()

        layout = QHBoxLayout()
        layout.addWidget(self.image_label)
        layout.addLayout(button_layout)
        self.setLayout(layout)

    def start_camera(self):
        self.stop()
        self.capture = cv2.VideoCapture(0)
        self.timer.start(30)

    def select_video(self):
        self.video_file, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Video Files (*.mp4 *.avi *.mov)")

    def start_video(self):
        if not self.video_file:
            return
        self.stop()
        self.capture = cv2.VideoCapture(self.video_file)
        self.timer.start(30)

    def stop(self):
        self.timer.stop()
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def update_frame(self):
        if self.capture is None or not self.capture.isOpened():
            return
        ok, frame = self.capture.read()
        if not ok:
            self.stop()
            return

        frame = cv2.resize(frame, (640, 480))
        results = self.model.predict(frame, conf=0.6, verbose=False)
        annotated = results[0].plot()
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, c = rgb.shape
        image = QImage(rgb.data, w, h, c * w, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(image))

    def closeEvent(self, event):
        self.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    player = VideoPlayer()
    player.show()
    sys.exit(app.exec())

