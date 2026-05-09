# ============================================================
# TRAINING OFFLINE: CatBoost + Bayesian Optimization
# Jalankan file ini sekali saja untuk membuat model_artifacts.
# Setelah model tersimpan, app.py tidak akan melatih ulang model.
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from bayes_opt import BayesianOptimization
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

DATA_PATH = "BankChurners.csv"
ARTIFACT_PATH = "model_artifacts/churn_catboost_artifacts.pkl"
TARGET_COL = "Attrition_Flag"
RANDOM_STATE = 42

DROP_COLS = [
    "CLIENTNUM",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2",
]

TARGET_MAP = {
    "Existing Customer": 0,
    "Attrited Customer": 1,
    "Existing": 0,
    "Attrited": 1,
    "0": 0,
    "1": 1,
    0: 0,
    1: 1,
}


def clean_dataset(data: pd.DataFrame, has_target: bool = True):
    df = data.copy()

    drop_existing = [col for col in DROP_COLS if col in df.columns]
    df = df.drop(columns=drop_existing)

    if has_target and TARGET_COL in df.columns:
        mapped_target = df[TARGET_COL].map(TARGET_MAP)
        if mapped_target.isna().any():
            unknown_values = df.loc[mapped_target.isna(), TARGET_COL].dropna().unique().tolist()
            raise ValueError(f"Nilai target tidak dikenali: {unknown_values}")
        df[TARGET_COL] = mapped_target.astype(int)

    numeric_cols = df.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    if has_target and TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)
    if has_target and TARGET_COL in categorical_cols:
        categorical_cols.remove(TARGET_COL)

    imputers = {"numeric": {}, "categorical": {}}

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median_value = float(df[col].median())
        df[col] = df[col].fillna(median_value)
        imputers["numeric"][col] = median_value

    for col in categorical_cols:
        df[col] = df[col].astype(str).replace({"nan": "Unknown", "None": "Unknown"})
        mode_value = df[col].mode(dropna=True)
        fill_value = mode_value.iloc[0] if len(mode_value) else "Unknown"
        df[col] = df[col].replace({"": fill_value}).fillna(fill_value)
        imputers["categorical"][col] = fill_value

    if has_target and TARGET_COL in df.columns:
        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]
        cat_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        return df, X, y, cat_features, imputers

    cat_features = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return df, cat_features, imputers


def train_best_model():
    print("Membaca dataset...")
    raw_df = pd.read_csv(DATA_PATH)
    clean_df, X, y, cat_features, imputers = clean_dataset(raw_df, has_target=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    def cv_f2(iterations, learning_rate, depth, l2_leaf_reg):
        iterations = int(round(iterations))
        depth = int(round(depth))
        scores = []

        for train_idx, valid_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[valid_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[valid_idx]

            model = CatBoostClassifier(
                iterations=iterations,
                learning_rate=learning_rate,
                depth=depth,
                l2_leaf_reg=l2_leaf_reg,
                loss_function="Logloss",
                auto_class_weights="Balanced",
                random_seed=RANDOM_STATE,
                verbose=0,
            )
            model.fit(
                X_tr, y_tr,
                cat_features=cat_features,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                use_best_model=True,
            )
            proba = model.predict_proba(X_val)[:, 1]
            pred = (proba >= 0.5).astype(int)
            scores.append(fbeta_score(y_val, pred, beta=2, pos_label=1))

        return float(np.mean(scores))

    print("Menjalankan Bayesian Optimization...")
    optimizer = BayesianOptimization(
        f=cv_f2,
        pbounds={
            "iterations": (100, 500),
            "learning_rate": (0.01, 0.10),
            "depth": (3, 8),
            "l2_leaf_reg": (3.0, 50.0),
        },
        random_state=RANDOM_STATE,
        verbose=2,
    )
    optimizer.maximize(init_points=3, n_iter=10)

    best_params = optimizer.max["params"]
    best_params["iterations"] = int(round(best_params["iterations"]))
    best_params["depth"] = int(round(best_params["depth"]))

    print("Mencari threshold optimal berdasarkan F2-score...")
    thresholds = np.arange(0.10, 0.91, 0.01)
    threshold_scores = []

    for threshold in thresholds:
        fold_scores = []
        for train_idx, valid_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[valid_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[valid_idx]

            model = CatBoostClassifier(
                auto_class_weights="Balanced",
                random_seed=RANDOM_STATE,
                verbose=0,
                **best_params,
            )
            model.fit(
                X_tr, y_tr,
                cat_features=cat_features,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                use_best_model=True,
            )
            proba = model.predict_proba(X_val)[:, 1]
            pred = (proba >= threshold).astype(int)
            fold_scores.append(fbeta_score(y_val, pred, beta=2, pos_label=1))
        threshold_scores.append(float(np.mean(fold_scores)))

    best_threshold = float(thresholds[int(np.argmax(threshold_scores))])

    print("Melatih model final dengan parameter terbaik...")
    X_tr_final, X_val_final, y_tr_final, y_val_final = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )

    final_model = CatBoostClassifier(
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        verbose=0,
        **best_params,
    )
    final_model.fit(
        X_tr_final, y_tr_final,
        cat_features=cat_features,
        eval_set=(X_val_final, y_val_final),
        early_stopping_rounds=50,
        use_best_model=True,
    )

    y_proba = final_model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "F2-Score": fbeta_score(y_test, y_pred, beta=2),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }

    artifacts = {
        "model": final_model,
        "best_params": best_params,
        "best_threshold": best_threshold,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, target_names=["Existing", "Attrited"], output_dict=True),
        "clean_df": clean_df,
        "X": X,
        "y": y,
        "X_test": X_test,
        "y_test": y_test,
        "cat_features": cat_features,
        "feature_columns": X.columns.tolist(),
        "raw_df": raw_df,
        "imputers": imputers,
    }

    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    joblib.dump(artifacts, ARTIFACT_PATH)

    print("\nSelesai!")
    print(f"Model berhasil disimpan di: {ARTIFACT_PATH}")
    print(f"Best params: {best_params}")
    print(f"Best threshold: {best_threshold:.2f}")
    print("Metrics:")
    for key, value in metrics.items():
        print(f"- {key}: {value:.4f}")


if __name__ == "__main__":
    train_best_model()
