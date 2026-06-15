"""
V1 Validation — generates similarity matrix, PCA clusters, distance histogram, CMC curve.
"""

import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import swin_t
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path

def compute_cmc_map(embeddings, labels):
    num = len(embeddings)
    sim_matrix = embeddings @ embeddings.T

    ranks = []
    aps = []

    for i in range(num):
        sims = np.delete(sim_matrix[i], i)
        gallery_labels = np.delete(labels, i)
        query_label = labels[i]

        sorted_idx = np.argsort(-sims)
        sorted_labels = gallery_labels[sorted_idx]

        matches = (sorted_labels == query_label)
        first_match = np.where(matches)[0]
        if len(first_match) > 0:
            ranks.append(first_match[0] + 1)
        else:
            ranks.append(num)

        num_correct = 0
        sum_precision = 0
        for j, is_match in enumerate(matches):
            if is_match:
                num_correct += 1
                sum_precision += num_correct / (j + 1)
        ap = sum_precision / max(1, matches.sum())
        aps.append(ap)

    ranks = np.array(ranks)
    max_rank = min(20, num)
    cmc = np.zeros(max_rank)
    for k in range(max_rank):
        cmc[k] = (ranks <= (k + 1)).sum() / num

    mAP = np.mean(aps)
    return cmc, mAP

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    model = swin_t(weights=None)
    model.head = nn.Sequential(
        nn.Linear(model.head.in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 128)
    )
    weights_path = Path('best_reid.pth')
    if not weights_path.exists():
        print(f"Error: {weights_path} not found.")
        return

    model.load_state_dict(torch.load(str(weights_path), map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    proof_dir = Path('reid_proof')
    if not proof_dir.exists():
        print(f"Error: {proof_dir} not found.")
        return

    embeddings = []
    labels = []

    for bio_id in sorted(os.listdir(proof_dir)):
        id_dir = proof_dir / bio_id
        if id_dir.is_dir():
            for img_name in sorted(os.listdir(id_dir)):
                img = cv2.imread(str(id_dir / img_name))
                if img is not None:
                    crop_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    crop_tensor = transform(crop_rgb).unsqueeze(0).to(device)
                    with torch.no_grad():
                        emb = model(crop_tensor)
                        emb = F.normalize(emb, p=2, dim=1)
                    embeddings.append(emb.cpu().numpy().flatten())
                    labels.append(bio_id)

    embeddings = np.array(embeddings)
    labels = np.array(labels)
    unique_labels = np.unique(labels)

    print(f"Collected {len(embeddings)} embeddings across {len(unique_labels)} IDs.\n")

    # 1. Cosine Similarity Matrix
    print("1/4: Cosine Similarity Matrix...")
    sim_matrix = embeddings @ embeddings.T

    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(sim_matrix, cmap='viridis')
    fig.colorbar(cax)

    counts = np.array([np.sum(labels == lbl) for lbl in unique_labels])
    cumulative = np.cumsum(counts)
    for idx in cumulative[:-1]:
        ax.axhline(idx - 0.5, color='red', linewidth=2)
        ax.axvline(idx - 0.5, color='red', linewidth=2)

    ticks = []
    prev = 0
    for count in counts:
        ticks.append(prev + count / 2)
        prev += count
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(unique_labels)
    ax.set_yticklabels(unique_labels)
    plt.title('V1: Cosine Similarity Matrix (128D Embeddings)')
    plt.savefig('similarity_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 2. PCA Clustering
    print("2/4: PCA Clustering...")
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown']
    for i, label in enumerate(unique_labels):
        idx = np.where(labels == label)
        plt.scatter(
            pca_result[idx, 0], pca_result[idx, 1],
            label=label, color=colors[i % len(colors)], s=50, alpha=0.8
        )
    plt.title('V1: PCA Clustering of 128D Embeddings')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend()
    plt.grid(True)
    plt.savefig('pca_clusters.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 3. Distance Distribution Histogram
    print("3/4: Distance Distribution Histogram...")
    intra_sims = []
    inter_sims = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sim = sim_matrix[i, j]
            if labels[i] == labels[j]:
                intra_sims.append(sim)
            else:
                inter_sims.append(sim)

    plt.figure(figsize=(10, 6))
    plt.hist(inter_sims, bins=50, alpha=0.6, color='red',
             label=f'Different fish (n={len(inter_sims)})', density=True)
    plt.hist(intra_sims, bins=50, alpha=0.6, color='green',
             label=f'Same fish (n={len(intra_sims)})', density=True)
    plt.axvline(x=0.85, color='black', linestyle='--', linewidth=2, label='Threshold (0.85)')
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Density')
    plt.title('V1: Same-Fish vs Different-Fish Similarity Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('distance_histogram.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 4. CMC Curve & mAP
    print("4/4: CMC Curve & mAP...")
    cmc, mAP = compute_cmc_map(embeddings, labels)

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(cmc) + 1), cmc * 100, 'b-o', markersize=4)
    plt.xlabel('Rank')
    plt.ylabel('Matching Rate (%)')
    plt.title(f'V1: CMC Curve (Rank-1={cmc[0]*100:.1f}%, mAP={mAP*100:.1f}%)')
    plt.xticks(range(1, len(cmc) + 1))
    plt.ylim([0, 105])
    plt.grid(True, alpha=0.3)
    plt.savefig('cmc_curve.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n{'='*50}")
    print(f"  Rank-1: {cmc[0]*100:.1f}%  |  mAP: {mAP*100:.1f}%")
    print(f"  Intra-class sim: {np.mean(intra_sims):.4f} ± {np.std(intra_sims):.4f}")
    print(f"  Inter-class sim: {np.mean(inter_sims):.4f} ± {np.std(inter_sims):.4f}")
    print(f"  Separation gap:  {np.mean(intra_sims) - np.mean(inter_sims):.4f}")

if __name__ == '__main__':
    main()
