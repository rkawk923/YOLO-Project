from ultralytics import YOLO

if __name__ == '__main__':

    model = YOLO("yolov8m.pt")

    model.train(
        data="forklift.v3i.yolov8/data.yaml",

        epochs=300,
        imgsz=640,
        batch=16,
        workers=4,

        project="runs/detect",
        name="forklift_ai_extend",

        # 증강
        degrees=5,          # 10 -> 5
        fliplr=0.5,
        flipud=0.0,

        scale=0.2,          # 0.3 -> 0.2
        translate=0.1,

        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,

        mosaic=0.5,         # 0.7 -> 0.5
        mixup=0.0,

        pretrained=True,
        patience=50,
        cos_lr=True,

        optimizer="AdamW",

        cache=False,
        amp=True,

        close_mosaic=20
    )