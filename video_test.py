import cv2
from ultralytics import YOLO

# 모델 로드
model = YOLO("best.pt")

# 영상 파일 경로
video_path = "test.mp4"

cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO 추론
    results = model(frame)

    # 결과 그리기
    annotated_frame = results[0].plot()

    cv2.imshow("Video Detection", annotated_frame)

    # ESC 누르면 종료
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()