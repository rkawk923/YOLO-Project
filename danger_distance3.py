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
# =========================================
PERSON_CLASS = "person"
FORKLIFT_CLASS = "forklift"

# =========================================
# 거리 안정화 변수
# =========================================
smooth_distance = None

ALPHA = 0.3

current_state = "SAFE"

danger_count = 0
warning_count = 0
safe_count = 0

# =========================================
# YOLO 프레임 스킵
# =========================================
frame_count = 0

cached_results = None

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
# =========================================
def calc_distance(p1, p2, frame_h):

    dx = abs(p1[0] - p2[0])

    y_avg = (p1[1] + p2[1]) / 2

    scale = 1 + (y_avg / frame_h)

    return dx / scale

# =========================================
# 운전자 판단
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
    # YOLO 프레임 스킵
    # 2프레임마다만 추론
    # =========================================
    frame_count += 1

    if frame_count % 2 == 0 or cached_results is None:

        cached_results = model(
            frame,
            conf=0.4,
            imgsz=640
        )[0]

    results = cached_results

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
    # 기본 지게차 먼저 출력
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
        # 운전자 제외
        # =========================================
        driver = False

        for f_box in forklifts:

            if is_driver(p_box, f_box):

                driver = True
                break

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
        # EMA 거리 안정화
        # =========================================
        if smooth_distance is None:

            smooth_distance = nearest_dist

        else:

            smooth_distance = (
                ALPHA * nearest_dist
                +
                (1 - ALPHA) * smooth_distance
            )

        dist = smooth_distance

        # =========================================
        # 상태 카운트
        # =========================================

        # -----------------------------------------
        # DANGER 조건
        # -----------------------------------------
        if dist < 80:

            danger_count += 1

        else:

            danger_count = 0

        # -----------------------------------------
        # WARNING 조건
        # -----------------------------------------
        if 80 <= dist < 150:

            warning_count += 1

        else:

            warning_count = 0

        # -----------------------------------------
        # SAFE 조건
        # -----------------------------------------
        if dist > 170:

            safe_count += 1

        else:

            safe_count = 0

        # =========================================
        # 상태 전환
        # =========================================

        # -----------------------------------------
        # DANGER 진입
        # -----------------------------------------
        if danger_count >= 3:

            current_state = "DANGER"

        # -----------------------------------------
        # WARNING 진입
        # -----------------------------------------
        elif warning_count >= 3:

            if current_state != "DANGER":

                current_state = "WARNING"

        # -----------------------------------------
        # SAFE 복귀
        # -----------------------------------------
        if safe_count >= 5:

            current_state = "SAFE"

        status = current_state

        # =========================================
        # 색상 설정
        # =========================================
        if status == "DANGER":

            person_color = (0, 0, 255)
            forklift_color = (0, 0, 255)

        elif status == "WARNING":

            person_color = (0, 255, 255)
            forklift_color = (0, 255, 255)

        else:

            person_color = (255, 0, 0)
            forklift_color = (0, 255, 0)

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
        # 위험 시 거리선 표시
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
            f"{status} {int(dist)}",
            (p_box[0], p_box[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            person_color,
            2
        )

    # =========================================
    # 화면 출력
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