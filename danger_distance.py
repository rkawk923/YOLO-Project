import cv2
import math
from ultralytics import YOLO

# person_model = YOLO("yolov8s.pt")
# forklift_model = YOLO("runs/detect/safety_model/weights/best.pt")

person_model = YOLO("best.pt")
forklift_model = YOLO("best.pt")

cap = cv2.VideoCapture("test.mp4")

def foot(box):
    x1,y1,x2,y2 = box
    return ((x1+x2)//2, y2)

def dist(p1,p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def inside(p, f):
    x,y = foot(p)
    x1,y1,x2,y2 = f
    return x1 <= x <= x2 and y1 <= y <= y2 * 0.7  # 운전자 영역
#
# while True:
#     ret, frame = cap.read()
#     if not ret: break
#
#     persons = person_model(frame, conf=0.5)[0].boxes
#     forklifts = forklift_model(frame, conf=0.25)[0].boxes
#
#     for p in persons:
#         if int(p.cls[0]) != 0: continue
#         p_box = tuple(map(int, p.xyxy[0]))
#         p_foot = foot(p_box)
#
#         for f in forklifts:
#             f_box = tuple(map(int, f.xyxy[0]))
#             f_foot = foot(f_box)
#
#             if inside(p_box, f_box):
#                 continue  # 운전자 제외
#
#             d = dist(p_foot, f_foot)
#
#             color = (0,255,0)
#             if d < 120: color = (0,0,255)
#             elif d < 200: color = (0,255,255)
#
#             cv2.rectangle(frame,(p_box[0],p_box[1]),(p_box[2],p_box[3]),color,2)
#             cv2.rectangle(frame,(f_box[0],f_box[1]),(f_box[2],f_box[3]),color,2)
#             cv2.line(frame, p_foot, f_foot, color, 2)
#
#     cv2.imshow("SAFE", frame)
#     if cv2.waitKey(1) == ord('q'):
#         break
#
# cap.release()
# cv2.destroyAllWindows()

fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    persons = person_model(frame, conf=0.5)[0].boxes
    forklifts = forklift_model(frame, conf=0.25)[0].boxes

    for p in persons:
        if int(p.cls[0]) != 0:
            continue

        p_box = tuple(map(int, p.xyxy[0]))
        p_foot = foot(p_box)

        for f in forklifts:
            # cls = int(f.cls[0])
            #
            # # forklift 클래스만 사용
            # if cls != 0:
            #     continue

            f_box = tuple(map(int, f.xyxy[0]))
            f_foot = foot(f_box)

            if inside(p_box, f_box):
                continue

            d = dist(p_foot, f_foot)

            color = (0,255,0)
            if d < 120:
                color = (0,0,255)
            elif d < 200:
                color = (0,255,255)

            cv2.rectangle(frame,(p_box[0],p_box[1]),(p_box[2],p_box[3]),color,2)
            cv2.rectangle(frame,(f_box[0],f_box[1]),(f_box[2],f_box[3]),color,2)
            cv2.line(frame, p_foot, f_foot, color, 2)

    cv2.imshow("SAFE", frame)

    if cv2.waitKey(delay) == ord('q'):
        break