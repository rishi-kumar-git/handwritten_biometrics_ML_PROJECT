import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# single center crop — used when five_crops=False
def get_base_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# 5 square crops (4 corners + center), each kept as a separate sample
def get_five_crop_transform():
    to_tensor_normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    def five_crop_transform(img):
        img    = transforms.Resize(256)(img)
        crops  = transforms.FiveCrop(224)(img)
        tensors = torch.stack([to_tensor_normalize(c) for c in crops])  # [5, 3, 224, 224]
        return tensors

    return transforms.Lambda(five_crop_transform)


def load_image_paths(dataset_root):
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    class_names = sorted([
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d))
    ])

    image_paths, labels = [], []
    skipped = 0

    for label_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(dataset_root, class_name)
        files = sorted([
            f for f in os.listdir(class_dir)
            if os.path.splitext(f)[1].lower() in valid_exts
        ])

        if len(files) == 0:
            print(f"  [WARNING] no images in '{class_name}', skipping.")
            skipped += 1
            continue

        for fname in files:
            image_paths.append(os.path.join(class_dir, fname))
            labels.append(label_idx)

    print(f"[dataset] {len(class_names)} classes, {len(image_paths)} images, {skipped} skipped")
    return image_paths, labels, class_names


class HandwritingDataset(Dataset):
    # each image returns [5, 3, 224, 224] tensor; cnn.py treats each crop as a separate row
    def __init__(self, dataset_root, use_five_crops=True):
        self.image_paths, self.labels, self.class_names = load_image_paths(dataset_root)
        self.use_five_crops = use_five_crops
        self.transform      = get_five_crop_transform() if use_five_crops else get_base_transform()
        self.num_classes    = len(self.class_names)
        print(f"[HandwritingDataset] {len(self.image_paths)} images | {self.num_classes} classes | five_crop={use_five_crops}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label    = self.labels[idx]

        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"  [ERROR] cannot open {img_path}: {e}")
            dummy = torch.zeros(5, 3, 224, 224) if self.use_five_crops else torch.zeros(3, 224, 224)
            return dummy, label

        crops = self.transform(img)
        return crops, label


# intraclass spread and interclass centroid distances
def compute_class_statistics(X, y):
    classes   = np.unique(y)
    centroids = {}
    spreads   = {}

    for cls in classes:
        mask           = (y == cls)
        feat_vecs      = X[mask]
        centroids[cls] = feat_vecs.mean(axis=0)
        spreads[cls]   = feat_vecs.std(axis=0)

    distances = {}
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            ci, cj = classes[i], classes[j]
            distances[(ci, cj)] = np.linalg.norm(centroids[ci] - centroids[cj])

    avg_intra = np.mean([spreads[c].mean() for c in classes])
    avg_inter = np.mean(list(distances.values())) if distances else 0.0

    print(f"[stats] intraclass spread={avg_intra:.4f}  interclass dist={avg_inter:.4f}  "
          f"separability={avg_inter / (avg_intra + 1e-9):.4f}")
    return centroids, spreads, distances


# Shannon entropy of label distribution
def compute_entropy(y):
    y = np.array(y)
    classes, counts = np.unique(y, return_counts=True)
    probs   = counts / len(y)
    entropy = -np.sum(probs * np.log2(probs + 1e-12))
    print(f"[entropy] classes={len(classes)}  entropy={entropy:.4f} bits")
    return entropy


# Gini = 1 - Σ p²
def compute_gini(y):
    y = np.array(y)
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    gini  = 1.0 - np.sum(probs ** 2)
    print(f"[gini] {gini:.4f}")
    return gini


def cosine_similarity(a, b):
    dot  = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return dot / (norm + 1e-12)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python dataset.py <path_to_ML_DATASET>")
    else:
        ds = HandwritingDataset(sys.argv[1], use_five_crops=True)
        crops, lbl = ds[0]
        print(f"crops={crops.shape}  label={lbl} ({ds.class_names[lbl]})")