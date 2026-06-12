import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torch.utils.data import DataLoader


# ResNet18 without final FC layer — outputs 512-d from avgpool
def build_resnet18_extractor(device):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model = nn.Sequential(*list(model.children())[:-1])   # output: [B, 512, 1, 1]
    model = model.to(device)
    model.eval()
    print(f"[ResNet18] loaded → 512-d embeddings | device={device}")
    return model


# extract features — each of 5 crops is a separate row, no averaging
def extract_features(dataset, model, device, batch_size=16, num_workers=0):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda')
    )

    all_features = []
    all_labels   = []

    model.eval()
    total_batches = len(loader)

    with torch.no_grad():
        for batch_idx, (crops, labels) in enumerate(loader):
            # crops: [B, 5, 3, 224, 224] for five-crop, [B, 3, 224, 224] for single
            if crops.dim() == 5:
                B, num_crops, C, H, W = crops.shape
                crops_flat = crops.view(B * num_crops, C, H, W).to(device)

                feat = model(crops_flat)                        # [B*5, 512, 1, 1]
                feat = feat.view(B * num_crops, -1)             # [B*5, 512]

                labels_expanded = labels.unsqueeze(1).repeat(1, num_crops).view(-1)

                all_features.append(feat.cpu().numpy())
                all_labels.extend(labels_expanded.numpy().tolist())
            else:
                crops = crops.to(device)
                feat  = model(crops)
                feat  = feat.view(crops.size(0), -1)
                all_features.append(feat.cpu().numpy())
                all_labels.extend(labels.numpy().tolist())

            if (batch_idx + 1) % max(1, total_batches // 10) == 0 or (batch_idx + 1) == total_batches:
                pct = (batch_idx + 1) / total_batches * 100
                rows_so_far = sum(f.shape[0] for f in all_features)
                print(f"  [extract] batch {batch_idx+1}/{total_batches} ({pct:.0f}%)  rows={rows_so_far}")

    X = np.vstack(all_features)
    y = np.array(all_labels)
    print(f"[extract] done — X={X.shape}, y={y.shape}")
    return X, y


def save_embeddings(X, y, prefix="X_resnet"):
    np.save(f"{prefix}.npy", X)
    np.save("y_resnet.npy", y)
    print(f"[save] {prefix}.npy {X.shape} | y_resnet.npy {y.shape}")


def load_embeddings(prefix="X_resnet"):
    x_path = f"{prefix}.npy"
    y_path = "y_resnet.npy"
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        return None, None
    X = np.load(x_path)
    y = np.load(y_path)
    print(f"[load] {x_path} {X.shape} | {y_path} {y.shape}")
    return X, y


# main entry point — uses cache if available
def run_feature_extraction(dataset_root, prefix="X_resnet",
                            batch_size=16, force_reextract=False):
    from dataset import HandwritingDataset

    if not force_reextract:
        X, y = load_embeddings(prefix)
        if X is not None:
            print("[run_feature_extraction] using cached embeddings")
            return X, y

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        print(f"[run_feature_extraction] GPU: {torch.cuda.get_device_name(0)}")

    model   = build_resnet18_extractor(device)
    dataset = HandwritingDataset(dataset_root, use_five_crops=True)

    X, y = extract_features(dataset, model, device, batch_size=batch_size)
    save_embeddings(X, y, prefix=prefix)
    return X, y


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python cnn.py <path_to_ML_DATASET>")
    else:
        X, y = run_feature_extraction(sys.argv[1])
        print(f"Final shapes → X: {X.shape}, y: {y.shape}")