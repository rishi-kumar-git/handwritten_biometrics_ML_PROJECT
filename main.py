import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, GridSearchCV,
                                     RandomizedSearchCV, cross_val_predict)
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector

from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                               GradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix,
                              classification_report)

np.random.seed(42)

DATASET_ROOT    = "ML_DATASET"
FORCE_REEXTRACT = True


# stratified split + standard scaling
def preprocess_features(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    return X_train_sc, X_test_sc, y_train, y_test, scaler


# PCA dimensionality reduction
def apply_pca(X_train, X_test, variance_threshold=0.99):
    pca = PCA(n_components=variance_threshold, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)
    print(f"[PCA{int(variance_threshold*100)}] {X_train.shape[1]}d → {X_train_pca.shape[1]}d  "
          f"({pca.explained_variance_ratio_.sum()*100:.2f}% var explained)")
    return X_train_pca, X_test_pca, pca


# sequential forward selection on PCA95 features
def apply_sfs(X_train_pca95, X_test_pca95, y_train, n_features_to_select=20):
    n_select = min(n_features_to_select, X_train_pca95.shape[1])
    print(f"[SFS] {X_train_pca95.shape[1]} → {n_select} features (this may take several minutes)...")
    sfs = SequentialFeatureSelector(
        LinearSVC(C=0.01, max_iter=3000, random_state=42),
        n_features_to_select=n_select,
        direction='forward',
        scoring='accuracy',
        cv=3,
        n_jobs=-1
    )
    sfs.fit(X_train_pca95, y_train)
    X_train_sfs = sfs.transform(X_train_pca95)
    X_test_sfs  = sfs.transform(X_test_pca95)
    return X_train_sfs, X_test_sfs, sfs


# 9 classifiers
def get_individual_models():
    models = {
        "SVM": SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=15,
                                               min_samples_split=2, n_jobs=-1, random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu',
                             max_iter=1000, early_stopping=True, validation_fraction=0.1,
                             learning_rate_init=0.001, random_state=42),
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs',
                                                  multi_class='multinomial',
                                                  random_state=42, n_jobs=-1),
        "kNN": KNeighborsClassifier(n_neighbors=3, metric='minkowski', p=2, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(criterion='gini', max_depth=20,
                                               min_samples_split=2, random_state=42),
        "GaussianNB": GaussianNB(var_smoothing=1e-9),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                                        max_depth=4, random_state=42),
    }
    return models


def _clone_model(name):
    clones = {
        "SVM": SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=15,
                                               n_jobs=-1, random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu',
                             max_iter=1000, early_stopping=True, random_state=42),
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs',
                                                  multi_class='multinomial',
                                                  random_state=42, n_jobs=-1),
        "kNN": KNeighborsClassifier(n_neighbors=3, metric='minkowski', p=2, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(criterion='gini', max_depth=20, random_state=42),
        "GaussianNB": GaussianNB(var_smoothing=1e-9),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                                        max_depth=4, random_state=42),
    }
    if name not in clones:
        raise ValueError(f"Unknown model name: {name}")
    return clones[name]


# GridSearchCV on SVM, RF; RandomizedSearch on MLP
def tune_best_models(X_train, y_train):
    print("[tuning] GridSearchCV (3-fold) — SVM, RandomForest, MLP...")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    tuned = {}

    svm_gs = GridSearchCV(
        SVC(kernel='rbf', probability=True, random_state=42),
        {'C': [1, 10, 50], 'gamma': ['scale', 'auto']},
        cv=skf, scoring='accuracy', n_jobs=-1, verbose=1
    )
    svm_gs.fit(X_train, y_train)
    tuned['SVM'] = svm_gs.best_estimator_
    print(f"[SVM] best: {svm_gs.best_params_}  CV={svm_gs.best_score_:.4f}")

    rf_gs = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {'n_estimators': [100, 200, 300], 'max_depth': [10, 15, None]},
        cv=skf, scoring='accuracy', n_jobs=-1, verbose=1
    )
    rf_gs.fit(X_train, y_train)
    tuned['RandomForest'] = rf_gs.best_estimator_
    print(f"[RF] best: {rf_gs.best_params_}  CV={rf_gs.best_score_:.4f}")

    mlp_rs = RandomizedSearchCV(
        MLPClassifier(max_iter=1000, early_stopping=True, random_state=42),
        {'hidden_layer_sizes': [(128, 64), (256, 128), (256, 128, 64)],
         'learning_rate_init': [0.001, 0.0005],
         'alpha': [1e-4, 1e-3]},
        n_iter=10, cv=skf, scoring='accuracy', random_state=42, n_jobs=-1, verbose=1
    )
    mlp_rs.fit(X_train, y_train)
    tuned['MLP'] = mlp_rs.best_estimator_
    print(f"[MLP] best: {mlp_rs.best_params_}  CV={mlp_rs.best_score_:.4f}")

    return tuned


def evaluate_model(name, model, X_train, X_test, y_train, y_test, cv_folds=3):
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_train_pred = model.predict(X_train)
    y_pred       = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc  = accuracy_score(y_test,  y_pred)
    prec      = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec       = recall_score(y_test,   y_pred, average='macro', zero_division=0)
    f1        = f1_score(y_test,       y_pred, average='macro', zero_division=0)

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=skf, scoring='f1_macro', n_jobs=-1)
    cv_mean = cv_scores.mean()
    cv_std  = cv_scores.std()

    print(f"  [{name}] TrainAcc={train_acc:.4f}  TestAcc={test_acc:.4f}  "
          f"F1={f1:.4f}  CV_F1={cv_mean:.4f}±{cv_std:.4f}  Time={elapsed:.1f}s")

    return {
        "Model":          name,
        "Train Accuracy": round(train_acc, 4),
        "Test Accuracy":  round(test_acc,  4),
        "Precision":      round(prec, 4),
        "Recall":         round(rec,  4),
        "F1":             round(f1,   4),
        "CV Mean F1":     round(cv_mean, 4),
        "CV Std":         round(cv_std,  4),
        "Train Time(s)":  round(elapsed, 2),
        "_model":         model,
        "_y_pred":        y_pred,
    }


def run_all_individual_models(X_train, X_test, y_train, y_test, feature_label="Original"):
    models  = get_individual_models()
    results = []
    trained = {}

    for i, (name, model) in enumerate(models.items(), 1):
        print(f"  [{i}/{len(models)}] {name}")
        res = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results.append(res)
        trained[name] = res.pop("_model")
        res.pop("_y_pred", None)

    results_sorted = sorted(results, key=lambda r: r["Test Accuracy"], reverse=True)

    df = pd.DataFrame(results_sorted)
    cols = ["Model", "Train Accuracy", "Test Accuracy", "Precision",
            "Recall", "F1", "CV Mean F1", "CV Std", "Train Time(s)"]
    print(f"\n[{feature_label}] Results:")
    print(df[cols].to_string(index=False))

    return results_sorted, trained


# stacking with OOF meta-features — no data leakage
def build_and_evaluate_stacking(X_train, X_test, y_train, y_test,
                                 individual_results, individual_trained,
                                 feature_label="Original"):
    # top 3-5 base learners
    n_base    = min(5, max(3, len(individual_results)))
    top_info  = individual_results[:n_base]
    top_names = [r["Model"] for r in top_info]

    # OOF predictions on X_train (3-fold cross_val_predict)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    meta_train_cols = []
    for name in top_names:
        fresh = _clone_model(name)
        oof = cross_val_predict(fresh, X_train, y_train,
                                cv=skf, method='predict_proba', n_jobs=-1)
        meta_train_cols.append(oof)

    X_meta_train = np.hstack(meta_train_cols)

    # meta-learner trained on OOF
    meta_lr = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs',
                                  multi_class='multinomial', random_state=42, n_jobs=-1)
    meta_lr.fit(X_meta_train, y_train)

    # refit base models on full X_train
    base_fitted = {}
    for name in top_names:
        m = _clone_model(name)
        m.fit(X_train, y_train)
        base_fitted[name] = m

    # test meta-features
    meta_test_cols = [base_fitted[n].predict_proba(X_test) for n in top_names]
    X_meta_test = np.hstack(meta_test_cols)

    t0 = time.time()
    y_pred_stack  = meta_lr.predict(X_meta_test)
    y_train_stack = meta_lr.predict(X_meta_train)
    elapsed = time.time() - t0

    train_acc = accuracy_score(y_train, y_train_stack)
    test_acc  = accuracy_score(y_test,  y_pred_stack)
    prec      = precision_score(y_test, y_pred_stack, average='macro', zero_division=0)
    rec       = recall_score(y_test,   y_pred_stack, average='macro', zero_division=0)
    f1        = f1_score(y_test,       y_pred_stack, average='macro', zero_division=0)

    print(f"  [Stacking/{feature_label}] TrainAcc={train_acc:.4f}  TestAcc={test_acc:.4f}  "
          f"F1={f1:.4f}  Base={top_names}")

    return {
        "Model":          "StackingClassifier",
        "Base Models":    str(top_names),
        "Train Accuracy": round(train_acc, 4),
        "Test Accuracy":  round(test_acc,  4),
        "Precision":      round(prec, 4),
        "Recall":         round(rec,  4),
        "F1":             round(f1,   4),
        "CV Mean F1":     "OOF",
        "CV Std":         "OOF",
        "Train Time(s)":  round(elapsed, 4),
        "_meta_lr":       meta_lr,
        "_base_models":   base_fitted,
        "_y_pred":        y_pred_stack,
    }


def print_class_statistics(X, y):
    from dataset import compute_class_statistics, compute_entropy, compute_gini
    centroids, spreads, distances = compute_class_statistics(X, y)
    compute_entropy(y)
    compute_gini(y)
    return centroids, spreads, distances


def plot_correlation_heatmap(X, n_features=30, save_path="correlation_heatmap.png"):
    n    = min(n_features, X.shape[1])
    corr = np.corrcoef(X[:, :n].T)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr, ax=ax, cmap='coolwarm', center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.3, cbar_kws={'shrink': 0.8})
    ax.set_title(f"Feature Correlation Heatmap (Top {n} ResNet18 Embeddings)",
                 fontsize=14, fontweight='bold')
    ax.set_xlabel("Feature Index")
    ax.set_ylabel("Feature Index")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def _plot_accuracy_grid(all_results_dict, acc_col, title, xlabel, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    axes   = axes.flatten()
    colors = plt.cm.Set2(np.linspace(0, 1, 12))

    for ax_idx, (feat_label, results) in enumerate(all_results_dict.items()):
        if ax_idx >= 4:
            break
        df = pd.DataFrame(results)
        if acc_col not in df.columns:
            continue
        df_sorted = df.sort_values(acc_col, ascending=True)
        ax = axes[ax_idx]
        barh = ax.barh(df_sorted["Model"], df_sorted[acc_col],
                       color=colors[:len(df_sorted)], edgecolor='black', linewidth=0.5)
        for bar, val in zip(barh, df_sorted[acc_col]):
            try:
                ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                        f'{float(val):.3f}', va='center', ha='left', fontsize=8)
            except (ValueError, TypeError):
                pass
        ax.set_xlim(0, 1.18)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_title(f"Feature Method: {feat_label}", fontsize=12, fontweight='bold')
        ax.axvline(x=0.85, color='red', linestyle='--', alpha=0.5, label='0.85 target')
        ax.grid(axis='x', alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_model_comparison(all_results_dict, save_path="model_comparison.png"):
    _plot_accuracy_grid(
        all_results_dict,
        acc_col="Test Accuracy",
        title="Model Performance (Test Accuracy) — Handwriting Biometrics",
        xlabel="Test Accuracy",
        save_path=save_path
    )


def plot_train_accuracy_comparison(all_results_dict, save_path="model_comparison_train.png"):
    _plot_accuracy_grid(
        all_results_dict,
        acc_col="Train Accuracy",
        title="Model Performance (Train Accuracy) — Handwriting Biometrics",
        xlabel="Train Accuracy",
        save_path=save_path
    )


# sweep k=1..15 for kNN
def plot_knn_k_sweep(X_train, X_test, y_train, y_test, save_path="knn_k_sweep.png"):
    k_range    = range(1, 16)
    accuracies = []
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        knn.fit(X_train, y_train)
        acc = knn.score(X_test, y_test)
        accuracies.append(acc)
    best_k   = list(k_range)[np.argmax(accuracies)]
    best_acc = max(accuracies)
    print(f"[kNN sweep] best k={best_k}, acc={best_acc:.4f}")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(list(k_range), accuracies, 'bo-', linewidth=2, markersize=6)
    ax.axvline(best_k, color='red', linestyle='--', alpha=0.7, label=f'Best k={best_k}')
    ax.axhline(best_acc, color='green', linestyle=':', alpha=0.7)
    ax.set_xlabel("k"); ax.set_ylabel("Test Accuracy")
    ax.set_title("kNN: Accuracy vs k", fontsize=13, fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return best_k


def plot_confusion_matrix(y_test, y_pred, class_names, model_name,
                           save_path="confusion_matrix.png"):
    cm  = confusion_matrix(y_test, y_pred)
    sz  = max(10, len(class_names)//3)
    fig, ax = plt.subplots(figsize=(sz, sz))
    sns.heatmap(cm, annot=(len(class_names) <= 20), fmt='d', cmap='Blues',
                xticklabels=class_names if len(class_names) <= 20 else [],
                yticklabels=class_names if len(class_names) <= 20 else [], ax=ax)
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# SHAP for RandomForest
def run_shap(rf_model, X_test, save_path="shap_summary.png"):
    try:
        import shap
        n   = min(100, X_test.shape[0])
        Xs  = X_test[:n]
        exp = shap.TreeExplainer(rf_model)
        sv  = exp.shap_values(Xs)
        plt.figure(figsize=(12, 7))
        if isinstance(sv, list):
            mean_sv = np.mean([np.abs(s) for s in sv], axis=0)
            shap.summary_plot(mean_sv, Xs, max_display=20,
                              show=False, plot_type='bar', color='steelblue')
        else:
            shap.summary_plot(sv, Xs, max_display=20, show=False)
        plt.title("SHAP Feature Importance (RandomForest)", fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    except ImportError:
        _placeholder(save_path, "SHAP not installed\npip install shap")
    except Exception as e:
        _placeholder(save_path, f"SHAP error:\n{e}")


# LIME for best model
def run_lime(best_model, X_train, X_test, y_test, class_names,
             save_path="lime_explanation.png"):
    try:
        from lime.lime_tabular import LimeTabularExplainer
        explainer = LimeTabularExplainer(
            X_train, mode='classification',
            class_names=[str(c) for c in class_names],
            discretize_continuous=True, random_state=42
        )
        y_pred      = best_model.predict(X_test)
        correct_idx = np.where(y_pred == y_test)[0]
        idx         = correct_idx[0] if len(correct_idx) > 0 else 0
        exp = explainer.explain_instance(X_test[idx], best_model.predict_proba,
                                          num_features=10, top_labels=1)
        fig = exp.as_pyplot_figure(label=exp.top_labels[0])
        plt.title("LIME Explanation (Top 10 Features)", fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    except ImportError:
        _placeholder(save_path, "LIME not installed\npip install lime")
    except Exception as e:
        _placeholder(save_path, f"LIME error:\n{e}")


def _placeholder(path, msg):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.text(0.5, 0.5, msg, ha='center', va='center', fontsize=12,
            color='gray', transform=ax.transAxes)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def save_results_csv(all_results_dict, save_path="results.csv"):
    rows = []
    for feat_label, results in all_results_dict.items():
        for r in results:
            row = {k: v for k, v in r.items() if not k.startswith('_')}
            row["FeatureMethod"] = feat_label
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    return df


def print_final_summary(all_results_dict):
    print("\nFINAL RESULTS — ALL FEATURE METHODS")
    print(f"{'Feature':<10} {'Model':<22} {'Train Acc':>10} {'Test Acc':>10} "
          f"{'Precision':>10} {'Recall':>8} {'F1':>8} {'CV F1':>10} {'CV Std':>8}")

    best = {"Test Accuracy": 0}

    for feat_label, results in all_results_dict.items():
        for r in results:
            def fmt(v):
                try: return f"{float(v):.4f}"
                except: return str(v)
            print(f"{feat_label:<10} {r['Model']:<22} "
                  f"{fmt(r.get('Train Accuracy','N/A')):>10} "
                  f"{fmt(r.get('Test Accuracy', r.get('Accuracy','N/A'))):>10} "
                  f"{fmt(r.get('Precision','N/A')):>10} "
                  f"{fmt(r.get('Recall','N/A')):>8} "
                  f"{fmt(r.get('F1','N/A')):>8} "
                  f"{fmt(r.get('CV Mean F1','N/A')):>10} "
                  f"{fmt(r.get('CV Std','N/A')):>8}")
            try:
                if float(r.get("Test Accuracy", r.get("Accuracy", 0))) > float(best.get("Test Accuracy", 0)):
                    best = dict(r)
                    best["FeatureMethod"] = feat_label
            except (ValueError, TypeError):
                pass

    print("\nBEST MODEL OVERALL")
    print(f"  Feature Method : {best.get('FeatureMethod','N/A')}")
    print(f"  Model          : {best.get('Model','N/A')}")
    print(f"  Train Accuracy : {best.get('Train Accuracy','N/A')}")
    print(f"  Test  Accuracy : {best.get('Test Accuracy', best.get('Accuracy','N/A'))}")
    print(f"  F1 Score       : {best.get('F1','N/A')}")
    print(f"  CV Mean F1     : {best.get('CV Mean F1','N/A')}")
    return best


def main():
    t_start = time.time()

    dataset_root    = DATASET_ROOT
    force_reextract = FORCE_REEXTRACT

    # STEP 1 — ResNet18 feature extraction (FiveCrop, no averaging)
    print("\n[Step 1] CNN feature extraction...")
    from cnn import run_feature_extraction
    X, y = run_feature_extraction(dataset_root, prefix="X_resnet",
                                   batch_size=16, force_reextract=force_reextract)
    print(f"  X={X.shape}, y={y.shape}")

    # STEP 2 — dataset statistics
    print("\n[Step 2] Dataset statistics")
    print_class_statistics(X, y)

    # STEP 3 — preprocessing
    print("\n[Step 3] Preprocessing")
    X_train_sc, X_test_sc, y_train, y_test, scaler = preprocess_features(X, y)

    # STEP 4 — correlation heatmap
    print("\n[Step 4] Correlation heatmap")
    plot_correlation_heatmap(X_train_sc, n_features=30,
                              save_path="correlation_heatmap.png")

    # STEP 5 — PCA99 and PCA95
    print("\n[Step 5] PCA reduction")
    orig_dim = X_train_sc.shape[1]
    X_train_pca99, X_test_pca99, pca99 = apply_pca(X_train_sc, X_test_sc, 0.99)
    X_train_pca95, X_test_pca95, pca95 = apply_pca(X_train_sc, X_test_sc, 0.95)

    # STEP 6 — SFS on PCA95
    print("\n[Step 6] Sequential Feature Selection")
    X_train_sfs, X_test_sfs, sfs = apply_sfs(
        X_train_pca95, X_test_pca95, y_train, n_features_to_select=20
    )

    # STEP 7 — hyperparameter tuning
    print("\n[Step 7] Hyperparameter tuning")
    tuned_models = tune_best_models(X_train_sc, y_train)

    # STEP 8 — 9 models × 4 feature sets
    print("\n[Step 8] Training individual models")
    feature_sets = {
        "Original": (X_train_sc,    X_test_sc),
        "PCA99":    (X_train_pca99, X_test_pca99),
        "PCA95":    (X_train_pca95, X_test_pca95),
        "SFS":      (X_train_sfs,   X_test_sfs),
    }
    all_results = {}
    all_trained = {}
    for feat_label, (Xtr, Xte) in feature_sets.items():
        print(f"\n  [{feat_label}  {Xtr.shape[1]}d]")
        results, trained = run_all_individual_models(Xtr, Xte, y_train, y_test,
                                                      feature_label=feat_label)
        all_results[feat_label] = results
        all_trained[feat_label] = trained

    # STEP 9 — stacking on all 4 feature sets
    print("\n[Step 9] Stacking classifier (OOF)")
    for feat_label, (Xtr, Xte) in feature_sets.items():
        stack_result = build_and_evaluate_stacking(
            Xtr, Xte, y_train, y_test,
            individual_results=all_results[feat_label],
            individual_trained=all_trained[feat_label],
            feature_label=feat_label
        )
        stack_display = {k: v for k, v in stack_result.items() if not k.startswith('_')}
        all_results[feat_label].insert(0, stack_display)

    # STEP 10 — save CSV
    print("\n[Step 10] Saving results CSV")
    save_results_csv(all_results, save_path="results.csv")

    # STEP 11 — comparison plots
    print("\n[Step 11] Model comparison plots")
    plot_model_comparison(all_results, save_path="model_comparison.png")
    plot_train_accuracy_comparison(all_results, save_path="model_comparison_train.png")

    # STEP 12 — kNN k-sweep
    print("\n[Step 12] kNN k-sweep")
    plot_knn_k_sweep(X_train_pca99, X_test_pca99,
                     y_train, y_test, save_path="knn_k_sweep.png")

    # STEP 13 — confusion matrix for best model
    print("\n[Step 13] Confusion matrix")
    best_entry      = {"Test Accuracy": 0, "Model": None, "FeatureMethod": "Original"}
    best_feat_label = "Original"
    for feat_label, results in all_results.items():
        for r in results:
            if r["Model"] == "StackingClassifier":
                continue
            try:
                if float(r.get("Test Accuracy", 0)) > float(best_entry.get("Test Accuracy", 0)):
                    best_entry      = r
                    best_feat_label = feat_label
            except (ValueError, TypeError):
                pass

    best_name  = best_entry["Model"]
    best_model = all_trained[best_feat_label][best_name]

    feat_Xtest_map = {
        "Original": X_test_sc,
        "PCA99":    X_test_pca99,
        "PCA95":    X_test_pca95,
        "SFS":      X_test_sfs,
    }
    y_pred_best = best_model.predict(feat_Xtest_map[best_feat_label])
    print(f"  best: {best_name} / {best_feat_label}  acc={best_entry['Test Accuracy']}")
    class_names = sorted([d for d in os.listdir(dataset_root)
                          if os.path.isdir(os.path.join(dataset_root, d))])
    plot_confusion_matrix(y_test, y_pred_best, class_names, best_name,
                           save_path="confusion_matrix.png")
    print(classification_report(y_test, y_pred_best,
                                 target_names=class_names, zero_division=0))

    # STEP 14 — SHAP (RandomForest, original features)
    print("\n[Step 14] SHAP explanation")
    run_shap(all_trained["Original"]["RandomForest"], X_test_sc,
             save_path="shap_summary.png")

    # STEP 15 — LIME
    print("\n[Step 15] LIME explanation")
    lime_model = all_trained["Original"].get("LogisticRegression",
                 all_trained["Original"]["RandomForest"])
    run_lime(lime_model, X_train_sc, X_test_sc, y_test,
             class_names=class_names, save_path="lime_explanation.png")

    # STEP 16 — final summary
    print("\n[Step 16] Final summary")
    print_final_summary(all_results)

    print(f"\nOriginal: {orig_dim}d  →  PCA99: {X_train_pca99.shape[1]}d  "
          f"→  PCA95: {X_train_pca95.shape[1]}d  →  SFS: {X_train_sfs.shape[1]}d")

    total_time = time.time() - t_start
    print(f"\nTotal time: {total_time/60:.1f} min")
    for f in ["results.csv", "correlation_heatmap.png", "model_comparison.png",
              "model_comparison_train.png", "knn_k_sweep.png", "confusion_matrix.png",
              "shap_summary.png", "lime_explanation.png"]:
        print(f"  [{'OK' if os.path.exists(f) else 'MISSING'}] {f}")


if __name__ == "__main__":
    main()