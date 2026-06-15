"""
V2 Re-ID Training — Swin-T + BNNeck + ArcFace + TripletLoss + CenterLoss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import swin_t, Swin_T_Weights
from torch.utils.data import DataLoader
from pytorch_metric_learning import losses, miners
from pytorch_metric_learning.samplers import MPerClassSampler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from pathlib import Path
from tqdm import tqdm


class FishReIDNet(nn.Module):
    """
    Swin-T + BNNeck (Luo et al. 2019).
    Returns raw embeddings (for Triplet/Center) and BN embeddings (for ArcFace).
    """

    def __init__(self, embed_dim=256):
        super().__init__()

        backbone = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        self.in_features = backbone.head.in_features  # 768
        backbone.head = nn.Identity()
        self.backbone = backbone

        self.bottleneck = nn.Linear(self.in_features, embed_dim)
        nn.init.kaiming_normal_(self.bottleneck.weight, mode='fan_out')
        nn.init.constant_(self.bottleneck.bias, 0)

        self.bn_neck = nn.BatchNorm1d(embed_dim)
        self.bn_neck.bias.requires_grad_(False)

    def forward(self, x):
        features = self.backbone(x)
        raw_emb = self.bottleneck(features)
        bn_emb = self.bn_neck(raw_emb)
        return raw_emb, bn_emb


class CenterLoss(nn.Module):
    """Center Loss (Wen et al. 2016) — penalizes distance from learned class centers."""

    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, x, labels):
        centers_batch = self.centers[labels]
        return ((x - centers_batch) ** 2).sum() / (2.0 * x.size(0))


def main():
    BASE_DIR = Path(__file__).resolve().parent
    TRAIN_DIR = BASE_DIR / 'reid_data' / 'train'
    VAL_DIR = BASE_DIR / 'reid_data' / 'val'
    WEIGHTS_OUT = BASE_DIR / 'best_reid_v2.pth'

    if not TRAIN_DIR.exists():
        print(f"Error: {TRAIN_DIR} not found.")
        return

    embed_dim = 256
    batch_size = 32
    num_epochs = 30
    base_lr = 3.5e-4
    warmup_epochs = 3
    patience = 10

    arcface_s = 30.0
    arcface_m = 0.30
    w_arcface = 1.0
    w_triplet = 1.0
    w_center = 0.005

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(360),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.4), ratio=(0.3, 3.3)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("Loading datasets...")
    train_dataset = datasets.ImageFolder(root=str(TRAIN_DIR), transform=train_transform)
    num_classes = len(train_dataset.classes)

    sampler = MPerClassSampler(
        train_dataset.targets, m=4, length_before_new_iter=len(train_dataset)
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=sampler,
        num_workers=4, pin_memory=True
    )

    has_val = VAL_DIR.exists()
    if has_val:
        val_dataset = datasets.ImageFolder(root=str(VAL_DIR), transform=val_transform)
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=4, pin_memory=True
        )

    print(f"Loaded {len(train_dataset)} crops across {num_classes} fish IDs.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = FishReIDNet(embed_dim=embed_dim).to(device)
    print(f"\nSwin-T + BNNeck initialized (embed_dim={embed_dim}) on {device}")

    arcface_loss_fn = losses.ArcFaceLoss(
        num_classes=num_classes, embedding_size=embed_dim,
        margin=arcface_m, scale=arcface_s,
    ).to(device)

    triplet_miner = miners.TripletMarginMiner(margin=0.3, type_of_triplets="hard")
    triplet_loss_fn = losses.TripletMarginLoss(margin=0.3)
    center_loss_fn = CenterLoss(num_classes=num_classes, feat_dim=embed_dim).to(device)

    optimizer = optim.AdamW(
        [{"params": model.parameters()}, {"params": arcface_loss_fn.parameters()}],
        lr=base_lr, weight_decay=1e-4,
    )
    # Center Loss needs its own SGD optimizer with high LR (Wen et al.)
    center_optimizer = optim.SGD(center_loss_fn.parameters(), lr=0.5)

    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])

    best_val_loss = float('inf')
    no_improve = 0

    print(f"\nV2 Training: {num_epochs} epochs (patience={patience})")
    print(f"Losses: ArcFace(s={arcface_s}, m={arcface_m}) + Triplet(m=0.3) + Center(w={w_center})")
    print("=" * 60)

    for epoch in range(num_epochs):
        model.train()
        sums = {"total": 0, "arc": 0, "tri": 0, "cen": 0}

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            center_optimizer.zero_grad()

            raw_emb, bn_emb = model(images)

            loss_arc = arcface_loss_fn(bn_emb, labels)

            hard_triplets = triplet_miner(raw_emb, labels)
            loss_tri = triplet_loss_fn(raw_emb, labels, hard_triplets)
            if not (torch.is_tensor(loss_tri) and loss_tri.requires_grad):
                loss_tri = torch.tensor(0.0, device=device)

            loss_cen = center_loss_fn(raw_emb, labels)

            total = w_arcface * loss_arc + w_triplet * loss_tri + w_center * loss_cen

            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            center_optimizer.step()

            sums["total"] += total.item()
            sums["arc"] += loss_arc.item()
            sums["tri"] += (loss_tri.item() if torch.is_tensor(loss_tri) else 0)
            sums["cen"] += loss_cen.item()

            loop.set_postfix(
                arc=f"{loss_arc.item():.3f}",
                tri=f"{loss_tri.item():.3f}",
                cen=f"{loss_cen.item():.3f}",
            )

        n = len(train_loader)
        avg = {k: v / n for k, v in sums.items()}

        if has_val:
            model.eval()
            val_total = 0.0
            with torch.no_grad():
                val_loop = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val  ]")
                for images, labels in val_loop:
                    images, labels = images.to(device), labels.to(device)
                    raw_emb, bn_emb = model(images)
                    loss_arc = arcface_loss_fn(bn_emb, labels)
                    hard_triplets = triplet_miner(raw_emb, labels)
                    loss_tri = triplet_loss_fn(raw_emb, labels, hard_triplets)
                    if not torch.is_tensor(loss_tri):
                        loss_tri = torch.tensor(0.0, device=device)
                    val_total += (loss_arc.item() + loss_tri.item())

            avg_val = val_total / max(1, len(val_loader))
            improved = avg_val < best_val_loss
            if improved:
                best_val_loss = avg_val
                torch.save(model.state_dict(), str(WEIGHTS_OUT))
                no_improve = 0
            else:
                no_improve += 1

            status = " [SAVED]" if improved else ""
            print(
                f"--> Train: {avg['total']:.4f} "
                f"(arc={avg['arc']:.4f} tri={avg['tri']:.4f} cen={avg['cen']:.4f}) "
                f"| Val: {avg_val:.4f}{status}"
            )
        else:
            improved = avg['total'] < best_val_loss
            if improved:
                best_val_loss = avg['total']
                torch.save(model.state_dict(), str(WEIGHTS_OUT))
                no_improve = 0
            else:
                no_improve += 1

            status = " [SAVED]" if improved else ""
            print(
                f"--> Train: {avg['total']:.4f} "
                f"(arc={avg['arc']:.4f} tri={avg['tri']:.4f} cen={avg['cen']:.4f}){status}"
            )

        scheduler.step()

        if no_improve >= patience:
            print(f"\nEarly stopping after {patience} epochs without improvement.")
            break

    print(f"\n{'='*60}")
    print(f"V2 Training Complete! Best weights: {WEIGHTS_OUT}")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == '__main__':
    main()
