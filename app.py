import os
import io
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import joblib
from flask import Flask, request, jsonify, send_from_directory

DATASET_ROOT = "ML_DATASET"
MODEL_CACHE  = "scriptum_model.pkl"
THIS_DIR     = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=THIS_DIR)

STATE = {
    "ready":        False,
    "error":        None,
    "scaler":       None,
    "meta_lr":      None,
    "base_models":  None,
    "class_names":  None,
    "le":           None,
    "extractor":    None,
}


# ResNet18 feature extractor — FiveCrop, 5 independent 512-d rows per image, no averaging
def load_extractor():
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as T
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base  = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model = nn.Sequential(*list(base.children())[:-1])  # strip FC → [B, 512, 1, 1]
    model = model.to(device).eval()

    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD  = [0.229, 0.224, 0.225]

    to_tensor_normalize = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    def five_crop_transform(img):
        img   = T.Resize(256)(img)
        crops = T.FiveCrop(224)(img)
        return torch.stack([to_tensor_normalize(c) for c in crops])  # [5, 3, 224, 224]

    def extract(image_bytes_or_path):
        if isinstance(image_bytes_or_path, (str, os.PathLike)):
            img = Image.open(image_bytes_or_path).convert("RGB")
        else:
            img = Image.open(io.BytesIO(image_bytes_or_path)).convert("RGB")

        crops = five_crop_transform(img).to(device)  # [5, 3, 224, 224]

        with torch.no_grad():
            feats = model(crops)          # [5, 512, 1, 1]
            feats = feats.view(5, -1)     # [5, 512]

        return feats.cpu().numpy()        # (5, 512), no averaging

    return extract


# stacking pipeline — mirrors main.py (OOF meta-features, LR meta-learner)
def train_pipeline():
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score

    dataset_root = os.path.join(THIS_DIR, DATASET_ROOT)
    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_root}\n"
            f"Make sure ML_DATASET is in the same folder as app.py"
        )

    class_names = sorted([
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d))
    ])
    print(f"[train] {len(class_names)} writers: {class_names}")

    extractor = load_extractor()
    print("[train] extracting features (5 crops per image)...")

    X_list, y_str_list = [], []
    for label in class_names:
        folder = os.path.join(dataset_root, label)
        imgs   = [f for f in os.listdir(folder)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]
        if not imgs:
            print(f"  [warn] no images in {label}, skipping.")
            continue
        for fname in imgs:
            path = os.path.join(folder, fname)
            try:
                feats = extractor(path)   # (5, 512)
                for crop_feat in feats:
                    X_list.append(crop_feat)
                    y_str_list.append(label)
            except Exception as e:
                print(f"  [warn] skipping {path}: {e}")

    X     = np.array(X_list, dtype=np.float32)  # [N*5, 512]
    y_str = np.array(y_str_list)

    # encode string labels → integers (fixes MLP isnan bug with string labels)
    le = LabelEncoder()
    y  = le.fit_transform(y_str)

    print(f"[train] X={X.shape}  ({X.shape[0]//5} images × 5 crops)")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    base_defs = {
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs',
                                                   multi_class='multinomial',
                                                   random_state=42, n_jobs=-1),
        "SVM":                SVC(kernel='rbf', C=10, gamma='scale',
                                  probability=True, random_state=42),
        "MLP":                MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu',
                                            max_iter=1000, early_stopping=True,
                                            random_state=42),
        "RandomForest":       RandomForestClassifier(n_estimators=200, max_depth=15,
                                                      n_jobs=-1, random_state=42),
        "kNN":                KNeighborsClassifier(n_neighbors=3, n_jobs=-1),
    }

    # OOF predictions → meta-train features (no data leakage)
    print("[train] generating OOF predictions (3-fold)...")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    meta_tr_cols = []
    for name, mdl in base_defs.items():
        print(f"  OOF: {name}...")
        oof = cross_val_predict(mdl, X_tr_sc, y_tr,
                                cv=skf, method='predict_proba', n_jobs=-1)
        meta_tr_cols.append(oof)
    X_meta_tr = np.hstack(meta_tr_cols)

    # meta-learner trained on OOF
    meta_lr = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs',
                                  multi_class='multinomial', random_state=42, n_jobs=-1)
    meta_lr.fit(X_meta_tr, y_tr)

    # refit base models on full training set
    print("[train] refitting base models on full train set...")
    base_fitted = {}
    for name, mdl in base_defs.items():
        mdl.fit(X_tr_sc, y_tr)
        base_fitted[name] = mdl

    meta_te_cols = [base_fitted[n].predict_proba(X_te_sc) for n in base_defs]
    X_meta_te = np.hstack(meta_te_cols)
    acc = accuracy_score(y_te, meta_lr.predict(X_meta_te))
    print(f"[train] stacking test accuracy: {acc:.4f}")

    return extractor, scaler, meta_lr, base_fitted, class_names, le


def startup():
    t0         = time.time()
    cache_path = os.path.join(THIS_DIR, MODEL_CACHE)

    try:
        if os.path.exists(cache_path):
            print(f"[startup] loading from cache: {cache_path}")
            saved       = joblib.load(cache_path)
            scaler      = saved["scaler"]
            meta_lr     = saved["meta_lr"]
            base_fitted = saved["base_models"]
            class_names = saved["class_names"]
            le          = saved["le"]
            extractor   = load_extractor()   # PyTorch model can't be pickled, always reload
            print(f"[startup] loaded in {time.time()-t0:.1f}s")
        else:
            print("[startup] no cache — training from scratch...")
            extractor, scaler, meta_lr, base_fitted, class_names, le = train_pipeline()
            joblib.dump({
                "scaler":      scaler,
                "meta_lr":     meta_lr,
                "base_models": base_fitted,
                "class_names": class_names,
                "le":          le,
            }, cache_path)
            print(f"[startup] cache saved → {cache_path} (delete to force retrain)")

        STATE["extractor"]   = extractor
        STATE["scaler"]      = scaler
        STATE["meta_lr"]     = meta_lr
        STATE["base_models"] = base_fitted
        STATE["class_names"] = class_names
        STATE["le"]          = le
        STATE["ready"]       = True
        print(f"[startup] ready in {time.time()-t0:.1f}s — {len(class_names)} writers")
        print("[startup] http://127.0.0.1:5000")

    except Exception as e:
        STATE["error"] = str(e)
        print(f"[startup] FAILED: {e}")
        raise


@app.route("/")
def index():
    return send_from_directory(THIS_DIR, "scriptum.html")


@app.route("/status")
def status():
    return jsonify({"ready": STATE["ready"], "error": STATE["error"],
                    "writers": STATE["class_names"]})


@app.route("/predict", methods=["POST"])
def predict():
    if not STATE["ready"]:
        return jsonify({"error": "Model not ready yet. Try again in a moment."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    img_bytes = request.files["image"].read()

    try:
        # 1. extract 5 crop embeddings — (5, 512), no averaging
        feats_5    = STATE["extractor"](img_bytes)
        feats_5_sc = STATE["scaler"].transform(feats_5)

        # 2. base model probabilities for each crop → stack → meta-learner
        base_probas = [STATE["base_models"][n].predict_proba(feats_5_sc)
                       for n in STATE["base_models"]]
        X_meta_5 = np.hstack(base_probas)             # (5, 5*n_classes)
        proba_5  = STATE["meta_lr"].predict_proba(X_meta_5)  # (5, n_classes)

        # 3. average crop probabilities → single image-level decision
        proba = proba_5.mean(axis=0)                   # (n_classes,)

        # 4. decode integer class indices back to writer names
        le           = STATE["le"]
        int_classes  = STATE["meta_lr"].classes_
        writer_names = le.inverse_transform(int_classes)
        pred_idx     = int(np.argmax(proba))

        ranked = sorted(enumerate(proba), key=lambda x: x[1], reverse=True)

        return jsonify({
            "prediction":  writer_names[pred_idx],
            "confidence":  float(proba[pred_idx]),
            "all_classes": list(writer_names),
            "all_probs":   [float(p) for p in proba],
            "top5": [
                {"writer": writer_names[i], "prob": float(p)}
                for i, p in ranked[:5]
            ]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    startup()
    app.run(debug=False, port=5000)