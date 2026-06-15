"""
Data Preparation — splits frames into train/val, creates YOLO labels and ReID crops.
"""

import os
import cv2
import pandas as pd
import numpy as np
import shutil
import random
from pathlib import Path
from tqdm import tqdm

def main():
    BASE_DIR = Path(__file__).resolve().parent
    RAW_DATA_DIR = BASE_DIR / 'raw_data' / 'archive' / 'data'
    ANNOTATIONS_FILE = BASE_DIR / 'raw_data' / 'archive' / 'annotations.csv'

    YOLO_DATA_DIR = BASE_DIR / 'yolo_data'
    REID_DATA_DIR = BASE_DIR / 'reid_data'

    for split in ['train', 'val']:
        (YOLO_DATA_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DATA_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)
        (REID_DATA_DIR / split).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ANNOTATIONS_FILE, sep=';')
    df.columns = [col.strip() for col in df.columns]

    filenames = df['Filename'].unique().tolist()
    random.seed(42)
    random.shuffle(filenames)

    split_idx = int(len(filenames) * 0.8)
    train_files = set(filenames[:split_idx])

    df_grouped = df.groupby('Filename')

    print("Processing images, creating YOLO labels, and extracting ReID crops...")
    for filename, group in tqdm(df_grouped, total=len(filenames)):
        img_path = RAW_DATA_DIR / filename
        if not img_path.exists():
            continue
        
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        h, w, _ = img.shape
        split = 'train' if filename in train_files else 'val'
        
        shutil.copy(img_path, YOLO_DATA_DIR / 'images' / split / filename)
        
        yolo_labels = []
        
        for idx, row in group.iterrows():
            obj_id = int(row['Object ID'])
            x1 = float(row['Upper left corner X'])
            y1 = float(row['Upper left corner Y'])
            x2 = float(row['Lower right corner X'])
            y2 = float(row['Lower right corner Y'])
            
            x_center = np.clip((x1 + x2) / 2.0 / w, 0, 1)
            y_center = np.clip((y1 + y2) / 2.0 / h, 0, 1)
            box_w = np.clip((x2 - x1) / w, 0, 1)
            box_h = np.clip((y2 - y1) / h, 0, 1)
            
            yolo_labels.append(f"0 {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
            
            crop_x1, crop_y1 = int(max(0, x1)), int(max(0, y1))
            crop_x2, crop_y2 = int(min(w, x2)), int(min(h, y2))
            
            if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                crop = img[crop_y1:crop_y2, crop_x1:crop_x2]
                reid_id_dir = REID_DATA_DIR / split / f"ID_{obj_id}"
                reid_id_dir.mkdir(parents=True, exist_ok=True)
                crop_filename = f"{Path(filename).stem}_ID_{obj_id}.png"
                cv2.imwrite(str(reid_id_dir / crop_filename), crop)
                
        label_filename = Path(filename).with_suffix('.txt').name
        label_path = YOLO_DATA_DIR / 'labels' / split / label_filename
        with open(label_path, 'w') as f:
            f.write("\n".join(yolo_labels) + "\n")

    yaml_content = f"""path: {YOLO_DATA_DIR.absolute()}
train: images/train
val: images/val

names:
  0: Zebrafish
"""
    with open(YOLO_DATA_DIR / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"Done. YOLO data: {YOLO_DATA_DIR} | ReID data: {REID_DATA_DIR}")

if __name__ == "__main__":
    main()
