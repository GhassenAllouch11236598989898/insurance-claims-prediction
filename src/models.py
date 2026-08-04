import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

def oversample_with_ratio(X: np.ndarray, y: np.ndarray, ratio: float = 0.8, random_state: int = 42):
    """
    Smart random oversampling of the minority class to achieve target ratio = count(class 1) / count(class 0).
    """
    np.random.seed(random_state)
    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]

    n0 = len(idx_0)
    n1 = len(idx_1)

    target_n1 = int(n0 * ratio)

    if target_n1 > n1:
        extra_idx_1 = np.random.choice(idx_1, size=(target_n1 - n1), replace=True)
        new_idx_1 = np.concatenate([idx_1, extra_idx_1])
    else:
        new_idx_1 = idx_1

    final_idx = np.concatenate([idx_0, new_idx_1])
    np.random.shuffle(final_idx)

    return X[final_idx], y[final_idx]

def get_candidate_models(random_state: int = 42):
    """
    Return dictionary of machine learning model candidates.
    """
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=random_state),
        "SVC_RBF": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=random_state),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=random_state, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=random_state),
        "Stacking_Ensemble": StackingClassifier(
            estimators=[
                ("dt", DecisionTreeClassifier(max_depth=5, random_state=random_state)),
                ("rf", RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)),
                ("knn", KNeighborsClassifier(n_neighbors=7))
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            n_jobs=-1
        )
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            eval_metric="logloss"
        )

    return models

def evaluate_models(models: dict, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    """
    Train and evaluate multiple models on validation set. Returns performance summary DataFrame.
    """
    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)

        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_proba)
        else:
            auc = np.nan

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": auc
        })

    return pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)

def optimize_threshold(model, X_val: np.ndarray, y_val: np.ndarray, thresholds=[0.5, 0.45, 0.4, 0.35, 0.3]):
    """
    Find best classification threshold to maximize F1-score / Recall on positive class.
    """
    y_proba = model.predict_proba(X_val)[:, 1]
    best_thr = 0.5
    best_f1 = 0.0

    for thr in thresholds:
        y_pred_thr = (y_proba >= thr).astype(int)
        f1 = f1_score(y_val, y_pred_thr, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    return best_thr, best_f1
