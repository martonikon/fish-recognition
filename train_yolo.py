"""
YOLO Detector Training — fine-tunes YOLO26n on zebrafish dataset.
"""

from ultralytics import YOLO
from pathlib import Path

def main():
    BASE_DIR = Path(__file__).resolve().parent
    YAML_PATH = BASE_DIR / 'yolo_data' / 'data.yaml'

    model = YOLO('yolo26n.pt')

    model.train(
        data=str(YAML_PATH),
        epochs=20,
        device=0,
        project=str(BASE_DIR / 'runs'),
        name='fish_det',
        imgsz=640
    )

    print("Training complete. Weights saved in: runs/fish_det/weights/best.pt")

if __name__ == '__main__':
    main()
