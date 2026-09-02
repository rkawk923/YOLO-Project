import cv2
from ultralytics import YOLO

# =========================================
# 모델
# =========================================
model = YOLO("best.pt")

# =========================================
# 영상
# =========================================
cap = cv2.VideoCapture("test.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps == 0:
    fps = 30

delay = int(1000 / fps)

# =========================================
# 클래스 이름
# 반드시 네 모델 이름과 동일해야 함
# =========================================
PERSON_CLASS = "person"
FORKLIFT_CLASS = "forklift"

# =========================================
# 발 좌표
# =========================================
def foot(box):

    x1, y1, x2, y2 = box

    x = int((x1 + x2) / 2)
    y = int(y2)

    return (x, y)

# =========================================
# 거리 계산
# X축 중심 + 원근 보정
# =========================================
def calc_distance(p1, p2, frame_h):

    dx = abs(p1[0] - p2[0])

    y_avg = (p1[1] + p2[1]) / 2

    scale = 1 + (y_avg / frame_h)

    return dx / scale

# =========================================
# 운전자 판단
# 사람 발 좌표가 지게차 내부 상단 영역에 있으면
# 운전자로 판단
# =========================================
def is_driver(person_box, forklift_box):

    px, py = foot(person_box)

    x1, y1, x2, y2 = forklift_box

    driver_bottom = int(y1 + (y2 - y1) * 0.75)

    return (
        x1 <= px <= x2
        and
        y1 <= py <= driver_bottom
    )

# =========================================
# 메인 루프
# =========================================
while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w = frame.shape[:2]

    # =========================================
    # 객체 탐지
    # =========================================
    results = model(frame, conf=0.4)[0]

    persons = []
    forklifts = []

    # =========================================
    # 객체 분리
    # =========================================
    for box in results.boxes:

        cls = int(box.cls[0])

        name = model.names[cls]

        xyxy = tuple(map(int, box.xyxy[0]))

        if name == PERSON_CLASS:
            persons.append(xyxy)

        elif name == FORKLIFT_CLASS:
            forklifts.append(xyxy)

    # =========================================
    # 지게차 먼저 그리기
    # =========================================
    for f_box in forklifts:

        cv2.rectangle(
            frame,
            (f_box[0], f_box[1]),
            (f_box[2], f_box[3]),
            (0, 255, 0),
            2
        )

    # =========================================
    # 사람 기준 거리 계산
    # =========================================
    for p_box in persons:

        # =========================================
        # 운전자 여부 먼저 확인
        # =========================================
        driver = False

        for f_box in forklifts:

            if is_driver(p_box, f_box):

                driver = True
                break

        # =========================================
        # 운전자면 제외
        # =========================================
        if driver:
            continue

        p_foot = foot(p_box)

        nearest_dist = 999999
        nearest_forklift = None
        nearest_foot = None

        # =========================================
        # 가장 가까운 지게차 찾기
        # =========================================
        for f_box in forklifts:

            f_foot = foot(f_box)

            d = calc_distance(
                p_foot,
                f_foot,
                h
            )

            if d < nearest_dist:

                nearest_dist = d
                nearest_forklift = f_box
                nearest_foot = f_foot

        # =========================================
        # 가까운 지게차 없으면 스킵
        # =========================================
        if nearest_forklift is None:
            continue

        # =========================================
        # 기본 색상
        # =========================================
        person_color = (255, 0, 0)
        forklift_color = (0, 255, 0)

        status = "SAFE"

        # =========================================
        # 위험도
        # =========================================
        if nearest_dist < 80:

            person_color = (0, 0, 255)
            forklift_color = (0, 0, 255)

            status = "DANGER"

        elif nearest_dist < 150:

            person_color = (0, 255, 255)
            forklift_color = (0, 255, 255)

            status = "WARNING"

        # =========================================
        # 사람 박스
        # =========================================
        cv2.rectangle(
            frame,
            (p_box[0], p_box[1]),
            (p_box[2], p_box[3]),
            person_color,
            2
        )

        # =========================================
        # 가장 가까운 지게차 색상 변경
        # =========================================
        f_box = nearest_forklift

        cv2.rectangle(
            frame,
            (f_box[0], f_box[1]),
            (f_box[2], f_box[3]),
            forklift_color,
            2
        )

        # =========================================
        # 위험할 때만 거리선
        # =========================================
        if status != "SAFE":

            cv2.line(
                frame,
                p_foot,
                nearest_foot,
                forklift_color,
                2
            )

        # =========================================
        # 상태 텍스트
        # =========================================
        cv2.putText(
            frame,
            f"{status} {int(nearest_dist)}",
            (p_box[0], p_box[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            person_color,
            2
        )

    # =========================================
    # 출력
    # =========================================
    cv2.imshow("SAFE", frame)

    key = cv2.waitKey(delay)

    if key == ord("q"):
        break

# =========================================
# 종료
# =========================================
cap.release()
cv2.destroyAllWindows()