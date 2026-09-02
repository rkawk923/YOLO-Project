import sys
import cv2
import math
import time
from ultralytics import YOLO

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QTextEdit,
    QVBoxLayout, QHBoxLayout, QSlider
)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal


class VideoWorker(QThread):
    frame_signal = pyqtSignal(object)
    info_signal = pyqtSignal(dict)
    log_signal = pyqtSignal(str)

    def __init__(self, model_path="best.pt", video_path="test.mp4"):
        super().__init__()

        self.model_path = model_path
        self.video_path = video_path

        self.running = True
        self.paused = True

        self.model = None
        self.cap = None

        self.DANGER_ENTER = 120
        self.DANGER_EXIT = 150
        self.WARNING_ENTER = 220
        self.WARNING_EXIT = 260

        self.confidence = 0.35

        self.EMA_ALPHA = 0.45
        self.ema_distance = None

        self.current_state = "SAFE"
        self.hold_frames = 10
        self.hold_count = 0

    def set_danger_distance(self, value):
        self.DANGER_ENTER = value
        self.DANGER_EXIT = value + 30

    def set_warning_distance(self, value):
        self.WARNING_ENTER = value
        self.WARNING_EXIT = value + 40

    def set_confidence(self, value):
        self.confidence = value / 100

    def restart_video(self):
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.ema_distance = None
            self.current_state = "SAFE"
            self.hold_count = 0
            self.log_signal.emit("영상 처음부터 재시작")

    def foot(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, y2)

    def center(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def distance_to_forklift_bottom(self, person_box, forklift_box):
        px, py = self.foot(person_box)
        fx1, fy1, fx2, fy2 = forklift_box

        closest_x = max(fx1, min(px, fx2))
        closest_y = fy2

        distance = math.sqrt((px - closest_x) ** 2 + (py - closest_y) ** 2)

        return distance, (px, py), (closest_x, closest_y)

    def overlap_ratio(self, person_box, forklift_box):
        px1, py1, px2, py2 = person_box
        fx1, fy1, fx2, fy2 = forklift_box

        ix1 = max(px1, fx1)
        iy1 = max(py1, fy1)
        ix2 = min(px2, fx2)
        iy2 = min(py2, fy2)

        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)

        inter = iw * ih
        person_area = max(1, (px2 - px1) * (py2 - py1))

        return inter / person_area

    def is_driver(self, person_box, forklift_box):
        fx1, fy1, fx2, fy2 = forklift_box

        pcx, pcy = self.center(person_box)
        pfx, pfy = self.foot(person_box)

        fh = fy2 - fy1

        center_inside = fx1 <= pcx <= fx2 and fy1 <= pcy <= fy2
        foot_inside = fx1 <= pfx <= fx2 and fy1 <= pfy <= fy2 + int(fh * 0.08)

        cabin_y1 = fy1
        cabin_y2 = fy1 + int(fh * 0.75)
        cabin_zone = cabin_y1 <= pcy <= cabin_y2

        overlap = self.overlap_ratio(person_box, forklift_box)

        return center_inside and foot_inside and cabin_zone and overlap > 0.30

    def smooth_distance(self, distance):
        if distance is None:
            return None

        if self.ema_distance is None:
            self.ema_distance = distance
        else:
            self.ema_distance = (
                self.EMA_ALPHA * distance +
                (1 - self.EMA_ALPHA) * self.ema_distance
            )

        return self.ema_distance

    def judge_state(self, distance):
        if distance is None:
            if self.hold_count > 0:
                self.hold_count -= 1
                return self.current_state

            self.current_state = "SAFE"
            self.ema_distance = None
            return "SAFE"

        d = self.smooth_distance(distance)

        if self.current_state == "DANGER":
            if d > self.DANGER_EXIT:
                self.current_state = "WARNING"

        elif self.current_state == "WARNING":
            if d < self.DANGER_ENTER:
                self.current_state = "DANGER"
            elif d > self.WARNING_EXIT:
                self.current_state = "SAFE"

        else:
            if d < self.DANGER_ENTER:
                self.current_state = "DANGER"
            elif d < self.WARNING_ENTER:
                self.current_state = "WARNING"
            else:
                self.current_state = "SAFE"

        if self.current_state in ["DANGER", "WARNING"]:
            self.hold_count = self.hold_frames

        return self.current_state

    def get_color(self, state):
        if state == "DANGER":
            return (0, 0, 255)
        if state == "WARNING":
            return (0, 255, 255)
        return (0, 255, 0)

    def pause(self):
        self.paused = True
        self.log_signal.emit("영상 일시정지")

    def resume(self):
        self.paused = False
        self.log_signal.emit("영상 재생")

    def shutdown(self):
        self.running = False
        self.paused = False
        self.wait()

    def run(self):
        self.model = YOLO(self.model_path)
        self.cap = cv2.VideoCapture(self.video_path)

        if not self.cap.isOpened():
            self.log_signal.emit("영상을 열 수 없습니다.")
            return

        video_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0:
            video_fps = 30

        frame_delay = 1000 / video_fps
        self.log_signal.emit(f"영상 FPS 기준 재생: {video_fps:.1f} FPS")

        prev_time = time.time()

        while self.running:
            if self.paused:
                self.msleep(30)
                continue

            frame_start = time.time()

            ret, frame = self.cap.read()

            if not ret:
                self.paused = True
                self.log_signal.emit("영상 끝")
                continue

            persons = []
            forklifts = []

            results = self.model(frame, conf=self.confidence, verbose=False)[0]

            for box in results.boxes:
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id].lower()
                xyxy = tuple(map(int, box.xyxy[0]))

                if cls_name == "person":
                    persons.append(xyxy)
                elif cls_name == "forklift":
                    forklifts.append(xyxy)

            nearest_distance = None
            nearest_points = None
            driver_count = 0

            for f_box in forklifts:
                cv2.rectangle(
                    frame,
                    (f_box[0], f_box[1]),
                    (f_box[2], f_box[3]),
                    (255, 180, 0),
                    2
                )

                cv2.line(
                    frame,
                    (f_box[0], f_box[3]),
                    (f_box[2], f_box[3]),
                    (255, 80, 0),
                    4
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

            for p_box in persons:
                is_driver_person = False
                person_nearest_distance = None
                person_nearest_points = None

                for f_box in forklifts:
                    if self.is_driver(p_box, f_box):
                        is_driver_person = True
                        continue

                    d, person_point, forklift_bottom_point = self.distance_to_forklift_bottom(
                        p_box,
                        f_box
                    )

                    if person_nearest_distance is None or d < person_nearest_distance:
                        person_nearest_distance = d
                        person_nearest_points = (person_point, forklift_bottom_point)

                if is_driver_person and person_nearest_distance is None:
                    driver_count += 1

                    cv2.rectangle(
                        frame,
                        (p_box[0], p_box[1]),
                        (p_box[2], p_box[3]),
                        (160, 160, 160),
                        2
                    )

                    cv2.putText(
                        frame,
                        "DRIVER",
                        (p_box[0], p_box[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (160, 160, 160),
                        2
                    )
                    continue

                cv2.rectangle(
                    frame,
                    (p_box[0], p_box[1]),
                    (p_box[2], p_box[3]),
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    self.foot(p_box),
                    5,
                    (0, 255, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    "Person",
                    (p_box[0], p_box[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                if person_nearest_distance is not None:
                    if nearest_distance is None or person_nearest_distance < nearest_distance:
                        nearest_distance = person_nearest_distance
                        nearest_points = person_nearest_points

            state = self.judge_state(nearest_distance)
            color = self.get_color(state)

            if nearest_points is not None and state != "SAFE":
                p1, p2 = nearest_points

                cv2.line(frame, p1, p2, color, 3)
                cv2.circle(frame, p2, 6, color, -1)

                if self.ema_distance is not None:
                    cv2.putText(
                        frame,
                        f"{int(self.ema_distance)} px",
                        ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2
                    )

            now = time.time()
            fps = 1 / max(0.001, now - prev_time)
            prev_time = now

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            self.frame_signal.emit(rgb)

            self.info_signal.emit({
                "state": state,
                "person_count": len(persons),
                "forklift_count": len(forklifts),
                "driver_count": driver_count,
                "distance": int(self.ema_distance) if self.ema_distance is not None else None,
                "danger_distance": self.DANGER_ENTER,
                "warning_distance": self.WARNING_ENTER,
                "confidence": self.confidence
            })

            elapsed = (time.time() - frame_start) * 1000
            sleep_time = max(1, int(frame_delay - elapsed))
            self.msleep(sleep_time)

        if self.cap:
            self.cap.release()


class SafetyGUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Forklift Safety Monitoring")
        self.setGeometry(100, 100, 1280, 760)

        self.worker = VideoWorker(
            "ai_best.pt",
            "Worker_and_forklift_passing_202606081037 (1).mp4"
        )

        self.video_label = QLabel()
        self.video_label.setFixedSize(900, 600)
        self.video_label.setStyleSheet(
            "background-color: black; border: 2px solid #333;"
        )

        self.status_label = QLabel("SAFE")
        self.status_label.setFont(QFont("Arial", 26))
        self.status_label.setAlignment(Qt.AlignCenter)

        self.object_label = QLabel()
        self.object_label.setFont(QFont("Arial", 15))
        self.object_label.setStyleSheet("""
            background-color: #222;
            color: white;
            padding: 15px;
            border-radius: 10px;
        """)

        self.distance_label = QLabel()
        self.distance_label.setFont(QFont("Arial", 18))
        self.distance_label.setAlignment(Qt.AlignCenter)
        self.distance_label.setStyleSheet("""
            background-color: #222;
            color: white;
            padding: 15px;
            border-radius: 10px;
        """)

        self.danger_value_label = QLabel("Danger Distance: 120 px")
        self.danger_value_label.setStyleSheet("color: white; font-size: 14px;")

        self.danger_slider = QSlider(Qt.Horizontal)
        self.danger_slider.setMinimum(50)
        self.danger_slider.setMaximum(300)
        self.danger_slider.setValue(120)
        self.danger_slider.valueChanged.connect(self.change_danger_distance)
        self.danger_slider.sliderReleased.connect(self.log_danger_distance)

        self.warning_value_label = QLabel("Warning Distance: 220 px")
        self.warning_value_label.setStyleSheet("color: white; font-size: 14px;")

        self.warning_slider = QSlider(Qt.Horizontal)
        self.warning_slider.setMinimum(100)
        self.warning_slider.setMaximum(500)
        self.warning_slider.setValue(220)
        self.warning_slider.valueChanged.connect(self.change_warning_distance)
        self.warning_slider.sliderReleased.connect(self.log_warning_distance)

        self.conf_value_label = QLabel("Detection Confidence: 0.35")
        self.conf_value_label.setStyleSheet("color: white; font-size: 14px;")

        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(20)
        self.conf_slider.setMaximum(70)
        self.conf_slider.setValue(35)
        self.conf_slider.valueChanged.connect(self.change_confidence)
        self.conf_slider.sliderReleased.connect(self.log_confidence)

        slider_style = """
            QSlider::groove:horizontal {
                height: 8px;
                background: #444;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: white;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
        """

        self.danger_slider.setStyleSheet(slider_style)
        self.warning_slider.setStyleSheet(slider_style)
        self.conf_slider.setStyleSheet(slider_style)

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
        self.restart_btn = QPushButton("RESTART")

        self.start_btn.clicked.connect(self.start_video)
        self.stop_btn.clicked.connect(self.stop_video)
        self.restart_btn.clicked.connect(self.restart_video)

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
        self.restart_btn.setStyleSheet(button_style)

        right_layout = QVBoxLayout()
        right_layout.addWidget(self.status_label)
        right_layout.addWidget(self.object_label)
        right_layout.addWidget(self.distance_label)

        right_layout.addWidget(self.danger_value_label)
        right_layout.addWidget(self.danger_slider)

        right_layout.addWidget(self.warning_value_label)
        right_layout.addWidget(self.warning_slider)

        right_layout.addWidget(self.conf_value_label)
        right_layout.addWidget(self.conf_slider)

        right_layout.addWidget(self.log_box)
        right_layout.addWidget(self.start_btn)
        right_layout.addWidget(self.stop_btn)
        right_layout.addWidget(self.restart_btn)

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.video_label)
        main_layout.addLayout(right_layout)

        self.setLayout(main_layout)
        self.setStyleSheet("QWidget { background-color: #121212; }")

        self.worker.frame_signal.connect(self.update_frame)
        self.worker.info_signal.connect(self.update_info)
        self.worker.log_signal.connect(self.add_log)
        self.worker.start()

        self.update_status("SAFE")
        self.update_info({
            "person_count": 0,
            "forklift_count": 0,
            "driver_count": 0,
            "distance": None
        })

    def start_video(self):
        self.worker.resume()

    def stop_video(self):
        self.worker.pause()

    def restart_video(self):
        self.worker.restart_video()

    def change_danger_distance(self, value):
        self.danger_value_label.setText(f"Danger Distance: {value} px")
        self.worker.set_danger_distance(value)

        if value >= self.warning_slider.value():
            self.warning_slider.setValue(value + 50)

    def change_warning_distance(self, value):
        self.warning_value_label.setText(f"Warning Distance: {value} px")
        self.worker.set_warning_distance(value)

        if value <= self.danger_slider.value():
            self.danger_slider.setValue(max(50, value - 50))

    def change_confidence(self, value):
        conf = value / 100
        self.conf_value_label.setText(f"Detection Confidence: {conf:.2f}")
        self.worker.set_confidence(value)

    def update_frame(self, rgb):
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

    def update_status(self, state):
        self.status_label.setText(state)

        if state == "DANGER":
            bg = "red"
        elif state == "WARNING":
            bg = "orange"
        else:
            bg = "green"

        self.status_label.setStyleSheet(f"""
            background-color: {bg};
            color: white;
            padding: 15px;
            border-radius: 10px;
        """)

    def update_info(self, info):
        self.update_status(info.get("state", "SAFE"))

        distance = info.get("distance")
        distance_text = f"{distance} px" if distance is not None else "None"

        self.object_label.setText(
            f"Person : {info.get('person_count', 0)}\n"
            f"Forklift : {info.get('forklift_count', 0)}\n"
            f"Driver : {info.get('driver_count', 0)}"
        )

        self.distance_label.setText(
            f"Bottom Distance\n{distance_text}"
        )

    def add_log(self, text):
        self.log_box.append(text)

    def log_danger_distance(self):
        value = self.danger_slider.value()
        self.add_log(f"Danger Distance 변경 완료: {value}px")

    def log_warning_distance(self):
        value = self.warning_slider.value()
        self.add_log(f"Warning Distance 변경 완료: {value}px")

    def log_confidence(self):
        value = self.conf_slider.value() / 100
        self.add_log(f"Detection Confidence 변경 완료: {value:.2f}")

    def closeEvent(self, event):
        self.worker.shutdown()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = SafetyGUI()
    window.show()

    sys.exit(app.exec_())