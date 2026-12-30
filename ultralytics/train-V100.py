import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO
import torch
import time

if __name__ == '__main__':
    start_time = time.time()

    model = YOLO('.yaml路径')

    results = model.train(
        data='dataset路径',
        epochs=300,
        imgsz=640,
        batch=64,
        device=0 if torch.cuda.is_available() else 'cpu',
        workers=4,
        amp=True,
        optimizer='AdamW',
        lr0=0.01,
        project='runs/train',
        name='名称',
        patience=20,
        cache=False
    )

    time.sleep(2)
    end_time = time.time()
    print(f"程序运行时长: {end_time - start_time:.2f} 秒")