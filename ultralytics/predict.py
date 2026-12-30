from ultralytics import YOLO

model = YOLO(".pt文件路径")


results = model.predict(
    source="数据集路径",
    save=True,
)

