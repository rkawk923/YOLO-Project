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
        # 설정값
        # ======================
        self.MODEL_PATH = "best.pt"
        self.VIDEO_PATH = "test.mp4"

        self.CONF = 0.35

        # 히스테리시스 기준
        self.DANGER_ENTER = 120
        self.DANGER_EXIT = 150
        self.WARNING_ENTER = 200
        self.WARNING_EXIT = 230

        # EMA 안정화
        self.EMA_ALPHA = 0.35
        self.ema_distance = None

        # 위험 상태 유지
        self.HOLD_FRAMES = 8
        self.hold_count = 0

        self.current_state = "SAFE"

        # ======================
        # YOLO 모델 하나만 사용
        # ======================
        self.model = YOLO(self.MODEL_PATH)

        # ======================
        # UI
        # ======================
        self.video_label = QLabel()
        self.video_label.setFixedSize(900, 600)
        self.video_label.setStyleSheet("""
            background-color: black;
            border: 2px solid #333;
        """)

        self.status_label = QLabel("SAFE")
        self.status_label.setFont(QFont("Arial", 24))
        self.status_label.setAlignment(Qt.AlignCenter)

        self.object_label = QLabel("Person : 0\nForklift : 0")
        self.object_label.setFont(QFont("Arial", 16))
        self.object_label.setAlignment(Qt.AlignLeft)
        self.object_label.setStyleSheet("""
            background-color: #222;
            color: white;
            padding: 15px;
            border-radius: 10px;
        """)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet("""
            background-color: #1e1e1e;
            color: white;
            font-size: 14px;
            border-radius: 10px;
            padding: 10px;
        """)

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

        right_layout = QVBoxLayout()
        right_layout.addWidget(self.status_label)
        right_layout.addWidget(self.object_label)
        right_layout.addWidget(self.log_box)
        right_layout.addWidget(self.start_btn)
        right_layout.addWidget(self.stop_btn)

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.video_label)
        main_layout.addLayout(right_layout)

        self.setLayout(main_layout)

        self.setStyleSheet("""
            QWidget {
                background-color: #121212;
            }
        """)

        # ======================
        # OpenCV
        # ======================
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.update_status("SAFE")

    # ======================
    # 영상 시작
    # ======================
    def start_video(self):
        if self.cap:
            self.cap.release()

        self.cap = cv2.VideoCapture(self.VIDEO_PATH)

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        delay = int(1000 / fps) if fps and fps > 0 else 30

        self.timer.start(delay)
        self.add_log("영상 시작")

    # ======================
    # 영상 종료
    # ======================
    def stop_video(self):
        self.timer.stop()

        if self.cap:
            self.cap.release()
            self.cap = None

        self.add_log("영상 종료")

    # ======================
    # 발 위치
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
    # 운전자 판단
    # ======================
    def is_driver(self, person_box, forklift_box):
        px, py = self.foot(person_box)

        fx1, fy1, fx2, fy2 = forklift_box

        driver_limit_y = fy1 + (fy2 - fy1) * 0.7

        return fx1 <= px <= fx2 and fy1 <= py <= driver_limit_y

    # ======================
    # 클래스 이름 확인
    # ======================
    def get_class_name(self, cls_id):
        return self.model.names[int(cls_id)].lower()

    # ======================
    # EMA 거리 안정화
    # ======================
    def smooth_distance(self, distance):
        if self.ema_distance is None:
            self.ema_distance = distance
        else:
            self.ema_distance = (
                self.EMA_ALPHA * distance +
                (1 - self.EMA_ALPHA) * self.ema_distance
            )

        return self.ema_distance

    # ======================
    # 히스테리시스 상태 판단
    # ======================
    def judge_state(self, distance):
        if distance is None:
            if self.hold_count > 0:
                self.hold_count -= 1
                return self.current_state

            self.ema_distance = None
            self.current_state = "SAFE"
            return "SAFE"

        distance = self.smooth_distance(distance)

        if self.current_state == "DANGER":
            if distance > self.DANGER_EXIT:
                self.current_state = "WARNING"
        elif self.current_state == "WARNING":
            if distance < self.DANGER_ENTER:
                self.current_state = "DANGER"
            elif distance > self.WARNING_EXIT:
                self.current_state = "SAFE"
        else:
            if distance < self.DANGER_ENTER:
                self.current_state = "DANGER"
            elif distance < self.WARNING_ENTER:
                self.current_state = "WARNING"

        if self.current_state in ["DANGER", "WARNING"]:
            self.hold_count = self.HOLD_FRAMES

        return self.current_state

    # ======================
    # 상태 UI 변경
    # ======================
    def update_status(self, state):
        self.status_label.setText(state)

        if state == "DANGER":
            color = "red"
        elif state == "WARNING":
            color = "orange"
        else:
            color = "green"

        self.status_label.setStyleSheet(f"""
            background-color: {color};
            color: white;
            padding: 15px;
            border-radius: 10px;
        """)

    # ======================
    # 프레임 업데이트
    # ======================
    def update_frame(self):
        if self.cap is None:
            return

        ret, frame = self.cap.read()

        if not ret:
            self.stop_video()
            return

        persons = []
        forklifts = []

        # ======================
        # YOLO 탐지
        # ======================
        results = self.model(frame, conf=self.CONF, verbose=False)[0]

        for box in results.boxes:
            cls_name = self.get_class_name(box.cls[0])
            xyxy = tuple(map(int, box.xyxy[0]))

            if cls_name == "person":
                persons.append(xyxy)

            elif cls_name == "forklift":
                forklifts.append(xyxy)

        # ======================
        # 지게차 먼저 그림
        # ======================
        for f_box in forklifts:
            cv2.rectangle(
                frame,
                (f_box[0], f_box[1]),
                (f_box[2], f_box[3]),
                (255, 180, 0),
                2
            )
            cv2.putText(
                frame,
                "Forklift",
                (f_box[0], f_box[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 180, 0),
                2
            )

        nearest_distance = None
        nearest_pair = None

        # ======================
        # 사람별 최근접 지게차 1대만 계산
        # ======================
        for p_box in persons:
            p_foot = self.foot(p_box)

            nearest_forklift = None
            min_dist = None

            for f_box in forklifts:
                if self.is_driver(p_box, f_box):
                    continue

                f_foot = self.foot(f_box)
                d = self.dist(p_foot, f_foot)

                if min_dist is None or d < min_dist:
                    min_dist = d
                    nearest_forklift = f_box

            if nearest_forklift is None:
                cv2.rectangle(
                    frame,
                    (p_box[0], p_box[1]),
                    (p_box[2], p_box[3]),
                    (120, 120, 120),
                    2
                )
                cv2.putText(
                    frame,
                    "Driver/Person",
                    (p_box[0], p_box[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (120, 120, 120),
                    2
                )
                continue

            if nearest_distance is None or min_dist < nearest_distance:
                nearest_distance = min_dist
                nearest_pair = (p_box, nearest_forklift)

        # ======================
        # 상태 판단
        # ======================
        state = self.judge_state(nearest_distance)
        self.update_status(state)

        # ======================
        # 사람 박스 및 거리선 표시
        # SAFE일 때는 거리선 안 그림
        # ======================
        for p_box in persons:
            color = (0, 255, 0)

            if state == "DANGER":
                color = (0, 0, 255)
            elif state == "WARNING":
                color = (0, 255, 255)

            cv2.rectangle(
                frame,
                (p_box[0], p_box[1]),
                (p_box[2], p_box[3]),
                color,
                2
            )

        if nearest_pair and state != "SAFE":
            p_box, f_box = nearest_pair

            p_foot = self.foot(p_box)
            f_foot = self.foot(f_box)

            color = (0, 0, 255) if state == "DANGER" else (0, 255, 255)

            cv2.line(frame, p_foot, f_foot, color, 2)

            if self.ema_distance is not None:
                cv2.putText(
                    frame,
                    f"{int(self.ema_distance)} px",
                    (
                        (p_foot[0] + f_foot[0]) // 2,
                        (p_foot[1] + f_foot[1]) // 2
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        # ======================
        # 객체 개수 표시
        # ======================
        self.object_label.setText(
            f"Person : {len(persons)}\n"
            f"Forklift : {len(forklifts)}"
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
if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = SafetyGUI()
    window.show()

    sys.exit(app.exec_())