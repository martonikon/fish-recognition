"""
V2 Inference — YOLO + ByteTrack + V2 BNNeck Re-ID (256D, hybrid spatial-visual tracker).
"""

import os
import cv2
import csv
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from ultralytics import YOLO
from pathlib import Path
from train_reid_v2 import FishReIDNet


def get_reid_model(weights_path, device, embed_dim=256):
    model = FishReIDNet(embed_dim=embed_dim)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def main():
    BASE_DIR = Path(__file__).resolve().parent

    YOLO_WEIGHTS = BASE_DIR / 'runs' / 'fish_det2' / 'weights' / 'best.pt'
    if not YOLO_WEIGHTS.exists():
        YOLO_WEIGHTS = BASE_DIR / 'runs' / 'fish_det' / 'weights' / 'best.pt'

    REID_WEIGHTS = BASE_DIR / 'best_reid_v2.pth'
    RAW_DATA_DIR = BASE_DIR / 'raw_data' / 'archive' / 'data'
    OUTPUT_VIDEO = str(BASE_DIR / 'final_output_v2.mp4')
    METRICS_CSV = BASE_DIR / 'metrics_v2.csv'

    if not YOLO_WEIGHTS.exists() or not REID_WEIGHTS.exists():
        print(f"Error: Missing weights.\nYOLO: {YOLO_WEIGHTS}\nReID: {REID_WEIGHTS}")
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    yolo_model = YOLO(str(YOLO_WEIGHTS))
    reid_model = get_reid_model(str(REID_WEIGHTS), device)

    reid_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image_paths = sorted([str(p) for p in RAW_DATA_DIR.glob('Vid2_*.png')])
    first_frame = cv2.imread(image_paths[0])
    h, w, _ = first_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 30.0, (w, h))

    gallery_embeddings = {}
    gallery_last_positions = {}
    track_to_bio = {}
    track_embedding_buffer = {}
    WINDOW_SIZE = 3  # V2 needs fewer frames than V1
    next_bio_id = 1
    SIMILARITY_THRESHOLD = 0.75

    with open(METRICS_CSV, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'FrameNum', 'ByteTrack_ID', 'Biometric_ID',
            'BBox_X1', 'BBox_Y1', 'BBox_X2', 'BBox_Y2', 'Cosine_Sim'
        ])

        for frame_idx, img_path in enumerate(image_paths):
            frame = cv2.imread(img_path)

            # Synthetic occlusion pillar
            pillar_width = 400
            start_x = (w - pillar_width) // 2
            end_x = start_x + pillar_width
            cv2.rectangle(frame, (start_x, 0), (end_x, h), (0, 0, 0), -1)

            results = yolo_model.track(
                source=frame, tracker="bytetrack.yaml",
                persist=True, verbose=False
            )
            result = results[0]
            frame = result.orig_img.copy()

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                track_ids = result.boxes.id.cpu().numpy().astype(int)

                # Exclude Bio IDs already visible on screen
                active_bio_ids = set([
                    track_to_bio[t_id] for t_id in track_ids
                    if t_id in track_to_bio
                ])

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    crop_x1, crop_y1 = max(0, x1), max(0, y1)
                    crop_x2, crop_y2 = min(w, x2), min(h, y2)

                    bio_id = "Scanning..."
                    max_sim = 0.0

                    if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                        if track_id not in track_to_bio:
                            # Gatekeeper 1: Spatial isolation (zero overlap)
                            has_intersection = False
                            for other_box, other_id in zip(boxes, track_ids):
                                if other_id != track_id:
                                    ox1, oy1, ox2, oy2 = map(int, other_box)
                                    if (max(x1, ox1) < min(x2, ox2) and
                                            max(y1, oy1) < min(y2, oy2)):
                                        has_intersection = True
                                        break

                            # Gatekeeper 2: Aspect ratio
                            box_w = crop_x2 - crop_x1
                            box_h = crop_y2 - crop_y1
                            aspect_ratio = max(box_w, box_h) / max(min(box_w, box_h), 1)
                            valid_geometry = 1.5 <= aspect_ratio <= 3.5

                            # Gatekeeper 3: Sharpness (Laplacian variance)
                            crop = result.orig_img[crop_y1:crop_y2, crop_x1:crop_x2]
                            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                            sharpness = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
                            valid_sharpness = sharpness > 150.0

                            if not has_intersection and valid_geometry and valid_sharpness:
                                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                crop_tensor = reid_transform(crop_rgb).unsqueeze(0).to(device)

                                with torch.no_grad():
                                    _, bn_emb = reid_model(crop_tensor)
                                    emb = F.normalize(bn_emb, p=2, dim=1)

                                if track_id not in track_embedding_buffer:
                                    track_embedding_buffer[track_id] = []
                                track_embedding_buffer[track_id].append(emb)

                                if len(track_embedding_buffer[track_id]) >= WINDOW_SIZE:
                                    all_embs = torch.cat(
                                        track_embedding_buffer[track_id], dim=0
                                    )
                                    avg_emb = F.normalize(
                                        torch.mean(all_embs, dim=0, keepdim=True), p=2, dim=1
                                    )

                                    best_match_id = None
                                    available_gallery = {
                                        g_id: g_emb
                                        for g_id, g_emb in gallery_embeddings.items()
                                        if g_id not in active_bio_ids
                                    }

                                    if len(available_gallery) > 0:
                                        similarities = {}
                                        for g_id, g_emb in available_gallery.items():
                                            vis_sim = F.cosine_similarity(
                                                avg_emb, g_emb
                                            ).item()

                                            spatial_score = 0.0
                                            if g_id in gallery_last_positions:
                                                last_x, last_y = gallery_last_positions[g_id]
                                                dist = math.hypot(
                                                    center_x - last_x, center_y - last_y
                                                )
                                                spatial_score = max(0, 1.0 - (dist / 300.0))

                                            # Hybrid: visual + spatial boost (max +0.2)
                                            similarities[g_id] = vis_sim + (spatial_score * 0.2)

                                        best_match_id = max(similarities, key=similarities.get)
                                        max_sim = similarities[best_match_id]

                                    if max_sim > SIMILARITY_THRESHOLD:
                                        bio_id = best_match_id
                                        track_to_bio[track_id] = bio_id
                                        # EMA gallery update
                                        gallery_embeddings[bio_id] = F.normalize(
                                            0.9 * gallery_embeddings[bio_id] + 0.1 * avg_emb,
                                            p=2, dim=1
                                        )
                                        del track_embedding_buffer[track_id]

                                        proof_dir = BASE_DIR / 'reid_proof_v2' / f'id_{bio_id}'
                                        proof_dir.mkdir(parents=True, exist_ok=True)
                                        cv2.imwrite(
                                            str(proof_dir / f'recovery_frame_{frame_idx}_sim_{max_sim:.4f}.jpg'),
                                            crop
                                        )
                                    else:
                                        bio_id = next_bio_id
                                        gallery_embeddings[bio_id] = avg_emb
                                        track_to_bio[track_id] = bio_id
                                        next_bio_id += 1
                                        del track_embedding_buffer[track_id]

                                        proof_dir = BASE_DIR / 'reid_proof_v2' / f'id_{bio_id}'
                                        proof_dir.mkdir(parents=True, exist_ok=True)
                                        cv2.imwrite(
                                            str(proof_dir / f'master_reference_frame_{frame_idx}.jpg'),
                                            crop
                                        )
                        else:
                            bio_id = track_to_bio[track_id]

                    writer.writerow([
                        frame_idx, track_id, bio_id,
                        x1, y1, x2, y2, round(max_sim, 4)
                    ])

                    gallery_last_positions[bio_id] = (center_x, center_y)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"Bio ID: {bio_id} (TRK: {track_id})"
                    cv2.putText(
                        frame, label, (x1, max(y1 - 10, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                    )

            total_indexed = len(gallery_embeddings)
            cv2.putText(
                frame, f"Total Unique Indexed: {total_indexed}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
            )

            out.write(frame)

    out.release()
    print(f"\nTotal Unique Biometric IDs: {len(gallery_embeddings)}")
    print(f"Data: {METRICS_CSV} | Video: {OUTPUT_VIDEO}")


if __name__ == '__main__':
    main()
