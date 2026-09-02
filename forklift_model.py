from ultralytics import YOLO

if __name__ == '__main__':

    model = YOLO("yolov8m.pt")

    model.train(
        data="forklift.v3i.yolov8/data.yaml",

        # ===== 학습 =====
        epochs=300,
        imgsz=640,
        batch=16,
        workers=4,

        # ===== 저장 =====
        project="runs/detect",
        name="forklift_ai_extend",

        # ===== 증강 =====
        degrees=10,
        fliplr=0.5,
        flipud=0.0,

        scale=0.3,
        translate=0.1,

        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,

        mosaic=0.7,
        mixup=0.0,

        # ===== 안정화 =====
        pretrained=True,
        patience=50,
        cos_lr=True,

        optimizer="AdamW",

        # ===== 메모리 =====
        cache=False,
        amp=True,

        close_mosaic=20
    )
