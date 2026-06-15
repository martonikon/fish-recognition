"""
V1 Re-ID Training (Baseline) — Swin-T + TripletMarginLoss
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import swin_t, Swin_T_Weights
from torch.utils.data import DataLoader
from pytorch_metric_learning import losses, miners
from pytorch_metric_learning.samplers import MPerClassSampler
from pathlib import Path
from tqdm import tqdm

def main():
    BASE_DIR = Path(__file__).resolve().parent
    TRAIN_DIR = BASE_DIR / 'reid_data' / 'train'
    VAL_DIR = BASE_DIR / 'reid_data' / 'val'
    WEIGHTS_OUT = BASE_DIR / 'best_reid.pth'

    if not TRAIN_DIR.exists():
        print(f"Error: {TRAIN_DIR} not found.")
        return

    batch_size = 32
    num_epochs = 5
    learning_rate = 1e-4

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(360),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(root=str(TRAIN_DIR), transform=train_transform)
    
    # m=4 guarantees enough positives per class for triplet mining
    sampler = MPerClassSampler(train_dataset.targets, m=4, length_before_new_iter=len(train_dataset))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4)

    has_val = VAL_DIR.exists()
    if has_val:
        val_dataset = datasets.ImageFolder(root=str(VAL_DIR), transform=val_transform)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    print(f"Loaded {len(train_dataset)} crops across {len(train_dataset.classes)} fish IDs.")

    # Swin-T backbone with 128D embedding head
    model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
    model.head = nn.Sequential(
        nn.Linear(model.head.in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 128)
    )
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    miner = miners.TripletMarginMiner(margin=0.2, type_of_triplets="hard")
    loss_func = losses.TripletMarginLoss(margin=0.2)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    best_loss = float('inf')

    print(f"\nTraining on {device}")
    print("-" * 50)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            embeddings = model(images)
            hard_triplets = miner(embeddings, labels)
            loss = loss_func(embeddings, labels, hard_triplets)
            
            if torch.is_tensor(loss) and loss.requires_grad:
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                loop.set_postfix(loss=f"{loss.item():.4f}")
            else:
                loop.set_postfix(loss="0.0")
            
        avg_train_loss = running_loss / len(train_loader)
        
        if has_val:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                val_loop = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val  ]")
                for images, labels in val_loop:
                    images, labels = images.to(device), labels.to(device)
                    embeddings = model(images)
                    hard_triplets = miner(embeddings, labels)
                    loss = loss_func(embeddings, labels, hard_triplets)
                    if torch.is_tensor(loss):
                        val_loss += loss.item()
                    
            avg_val_loss = val_loss / max(1, len(val_loader))
            improved = avg_val_loss < best_loss
            if improved:
                best_loss = avg_val_loss
                torch.save(model.state_dict(), str(WEIGHTS_OUT))
            print(f"--> Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}" + (" [SAVED BEST]" if improved else ""))
        else:
            improved = avg_train_loss < best_loss
            if improved:
                best_loss = avg_train_loss
                torch.save(model.state_dict(), str(WEIGHTS_OUT))
            print(f"--> Train Loss: {avg_train_loss:.4f}" + (" [SAVED BEST]" if improved else ""))

    print(f"\nTraining complete. Best weights saved to: {WEIGHTS_OUT}")

if __name__ == '__main__':
    main()
