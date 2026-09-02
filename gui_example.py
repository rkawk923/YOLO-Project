import sys
import cv2
import math
from ultralytics import YOLO

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel,
    QPushButton, QTextEdit,
    QVBoxLayout, QHBoxLayout
)

from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import QTimer, Qt


class SafetyGUI(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Forklift Safety Monitoring")
        self.setGeometry(100, 100, 1200, 700)

        # ======================
        # YOLO 모델
        # ======================
        self.person_model = YOLO("yolov8s.pt")
        self.forklift_model = YOLO("best.pt")

        # ======================
        # 영상 출력
        # ======================
        self.video_label = QLabel()
        self.video_label.setFixedSize(900, 600)
        self.video_label.setStyleSheet("""
            background-color: black;
            border: 2px solid #333;
        """)

        # ======================
        # 상태 표시
        # ======================
        self.status_label = QLabel("SAFE")

        self.status_label.setFont(QFont("Arial", 24))

        self.status_label.setAlignment(Qt.AlignCenter)

        self.status_label.setStyleSheet("""
            background-color: green;
            color: white;
            padding: 15px;
            border-radius: 10px;
        """)

        # ======================
        # 객체 개수 표시
        # ======================
        self.object_label = QLabel()

        self.object_label.setFont(QFont("Arial", 16))

        self.object_label.setStyleSheet("""
            background-color: #222;
            color: white;
            padding: 15px;
            border-radius: 10px;
        """)

        self.object_label.setAlignment(Qt.AlignLeft)

        self.object_label.setText(
            "Person : 0\n"
            "Forklift : 0"
        )

        # ======================
        # 로그창
        # ======================
        self.log_box = QTextEdit()

        self.log_box.setReadOnly(True)

        self.log_box.setStyleSheet("""
            background-color: #1e1e1e;
            color: white;
            font-size: 14px;
            border-radius: 10px;
            padding: 10px;
        """)

        # ======================
        # 버튼
        # ======================
        self.start_btn = QPushButton("START")
        self.stop_btn = QPushButton("STOP")

        self.start_btn.clicked.connect(self.start_video)
        self.stop_btn.clicked.connect(self.stop_video)

        button_style = """
            QPushButton {
                background-color: #333;
                color: white;
                font-size: 16px;
                padding: 12px;
                border-radius: 8px;
            }

            QPushButton:hover {
                background-color: #555;
            }
        """

        self.start_btn.setStyleSheet(button_style)
        self.stop_btn.setStyleSheet(button_style)

        # ======================
        # 오른쪽 레이아웃
        # ======================
        right_layout = QVBoxLayout()

        right_layout.addWidget(self.status_label)
        right_layout.addWidget(self.object_label)
        right_layout.addWidget(self.log_box)
        right_layout.addWidget(self.start_btn)
        right_layout.addWidget(self.stop_btn)

        # ======================
        # 메인 레이아웃
        # ======================
        main_layout = QHBoxLayout()

        main_layout.addWidget(self.video_label)
        main_layout.addLayout(right_layout)

        self.setLayout(main_layout)

        # ======================
        # OpenCV
        # ======================
        self.cap = None

        self.timer = QTimer()

        self.timer.timeout.connect(self.update_frame)

        # ======================
        # 전체 다크 테마
        # ======================
        self.setStyleSheet("""
            QWidget {
                background-color: #121212;
            }
        """)

    # ======================
    # 영상 시작
    # ======================
    def start_video(self):

        # 카메라 사용
        # self.cap = cv2.VideoCapture(0)

        # 영상 파일 사용
        self.cap = cv2.VideoCapture("test.mp4")

        self.timer.start(30)

        self.add_log("영상 시작")

    # ======================
    # 영상 종료
    # ======================
    def stop_video(self):

        self.timer.stop()

        if self.cap:
            self.cap.release()

        self.add_log("영상 종료")

    # ======================
    # 발 위치 계산
    # ======================
    def foot(self, box):

        x1, y1, x2, y2 = box

        return ((x1 + x2) // 2, y2)

    # ======================
    # 거리 계산
    # ======================
    def dist(self, p1, p2):

        return math.sqrt(
            (p1[0] - p2[0]) ** 2 +
            (p1[1] - p2[1]) ** 2
        )

    # ======================
    # 운전자 여부
    # ======================
    def inside(self, p, f):

        x, y = self.foot(p)

        x1, y1, x2, y2 = f

        return x1 <= x <= x2 and y1 <= y <= y2 * 0.7

    # ======================
    # 프레임 업데이트
    # ======================
    def update_frame(self):

        ret, frame = self.cap.read()

        if not ret:
            self.stop_video()
            return

        danger = False

        # ======================
        # YOLO 탐지
        # ======================
        persons = self.person_model(frame, conf=0.5)[0].boxes

        forklifts = self.forklift_model(frame, conf=0.25)[0].boxes

        # 객체 개수
        person_count = 0
        forklift_count = 0

        # ======================
        # 사람 탐지
        # ======================
        for p in persons:

            if int(p.cls[0]) != 0:
                continue

            person_count += 1

            p_box = tuple(map(int, p.xyxy[0]))

            p_foot = self.foot(p_box)

            # ======================
            # 지게차 탐지
            # ======================
            for f in forklifts:

                if int(f.cls[0]) != 0:
                    continue

                forklift_count += 1

                f_box = tuple(map(int, f.xyxy[0]))

                f_foot = self.foot(f_box)

                # 운전자 제외
                if self.inside(p_box, f_box):
                    continue

                d = self.dist(p_foot, f_foot)

                color = (0, 255, 0)

                # 위험
                if d < 120:

                    color = (0, 0, 255)

                    danger = True

                # 주의
                elif d < 200:

                    color = (0, 255, 255)

                # 박스
                cv2.rectangle(
                    frame,
                    (p_box[0], p_box[1]),
                    (p_box[2], p_box[3]),
                    color,
                    2
                )

                cv2.rectangle(
                    frame,
                    (f_box[0], f_box[1]),
                    (f_box[2], f_box[3]),
                    color,
                    2
                )

                # 거리선
                cv2.line(
                    frame,
                    p_foot,
                    f_foot,
                    color,
                    2
                )

        # ======================
        # 상태 표시
        # ======================
        if danger:

            self.status_label.setText("DANGER")

            self.status_label.setStyleSheet("""
                background-color: red;
                color: white;
                padding: 15px;
                border-radius: 10px;
            """)

        else:

            self.status_label.setText("SAFE")

            self.status_label.setStyleSheet("""
                background-color: green;
                color: white;
                padding: 15px;
                border-radius: 10px;
            """)

        # ======================
        # 객체 개수 표시
        # ======================
        self.object_label.setText(
            f"Person : {person_count}\n"
            f"Forklift : {forklift_count}"
        )

        # ======================
        # OpenCV → PyQt
        # ======================
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w, ch = rgb.shape

        qt_image = QImage(
            rgb.data,
            w,
            h,
            ch * w,
            QImage.Format_RGB888
        )

        pixmap = QPixmap.fromImage(qt_image)

        self.video_label.setPixmap(
            pixmap.scaled(
                self.video_label.width(),
                self.video_label.height(),
                Qt.KeepAspectRatio
            )
        )

    # ======================
    # 로그 추가
    # ======================
    def add_log(self, text):

        self.log_box.append(text)


# ======================
# 실행
# ======================
app = QApplication(sys.argv)

window = SafetyGUI()

window.show()

sys.exit(app.exec_())