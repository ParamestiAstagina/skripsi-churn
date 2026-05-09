# ============================================================
# STREAMLIT APP: Prediksi Churn Nasabah Kartu Kredit
# Model: CatBoost + Bayesian Optimization + SHAP Interpretation
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier
from bayes_opt import BayesianOptimization
import shap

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

# ============================================================
# KONFIGURASI DASAR
# ============================================================

st.set_page_config(
    page_title="Prediksi Churn Nasabah Kartu Kredit",
    page_icon="💳",
    layout="wide",
)

DATA_PATH = "BankChurners.csv"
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

LABEL_OUTPUT = {
    0: "Tidak Churn / Existing Customer",
    1: "Churn / Attrited Customer",
}

# ============================================================
# STYLE CSS
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #1f2937;
        margin-bottom: 0px;
    }
    .subtitle {
        font-size: 17px;
        color: #6b7280;
        margin-top: 4px;
        margin-bottom: 22px;
    }
    .metric-card {
        padding: 18px;
        background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0px 4px 14px rgba(0,0,0,0.04);
    }
    .info-box {
        padding: 18px;
        background-color: #f9fafb;
        border-left: 5px solid #6366f1;
        border-radius: 12px;
        color: #374151;
        margin-bottom: 15px;
    }
    .danger-box {
        padding: 18px;
        background-color: #fff1f2;
        border-left: 5px solid #e11d48;
        border-radius: 12px;
        color: #7f1d1d;
        margin-bottom: 15px;
    }
    .success-box {
        padding: 18px;
        background-color: #ecfdf5;
        border-left: 5px solid #10b981;
        border-radius: 12px;
        color: #064e3b;
        margin-bottom: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# FUNGSI DATA DAN PREPROCESSING
# ============================================================

@st.cache_data(show_spinner=False)
def load_raw_data(path: str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_dataset(data: pd.DataFrame, has_target: bool = True):
    """Membersihkan dataset agar konsisten dengan notebook penelitian.

    - Menghapus CLIENTNUM dan kolom Naive Bayes bawaan dataset Kaggle.
    - Mengubah target Existing Customer -> 0 dan Attrited Customer -> 1.
    - Mengisi missing value sederhana jika ditemukan.
    - Menjaga fitur kategorikal tetap bertipe string untuk CatBoost.
    """
    df = data.copy()

    drop_existing = [col for col in DROP_COLS if col in df.columns]
    df = df.drop(columns=drop_existing)

    if has_target and TARGET_COL in df.columns:
        mapped_target = df[TARGET_COL].map(TARGET_MAP)
        if mapped_target.isna().any():
            unknown_values = df.loc[mapped_target.isna(), TARGET_COL].dropna().unique().tolist()
            raise ValueError(f"Nilai target tidak dikenali: {unknown_values}")
        df[TARGET_COL] = mapped_target.astype(int)

    # Bersihkan missing value
    numeric_cols = df.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    if has_target and TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)
    if has_target and TARGET_COL in categorical_cols:
        categorical_cols.remove(TARGET_COL)

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        df[col] = df[col].astype(str).replace({"nan": "Unknown", "None": "Unknown"})
        mode_value = df[col].mode(dropna=True)
        fill_value = mode_value.iloc[0] if len(mode_value) else "Unknown"
        df[col] = df[col].replace({"": fill_value}).fillna(fill_value)

    if has_target and TARGET_COL in df.columns:
        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]
        cat_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        return df, X, y, cat_features

    cat_features = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return df, cat_features


@st.cache_resource(show_spinner=True)
def train_best_model():
    raw_df = load_raw_data(DATA_PATH)
    clean_df, X, y, cat_features = clean_dataset(raw_df, has_target=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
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
                X_tr,
                y_tr,
                cat_features=cat_features,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                use_best_model=True,
            )

            proba = model.predict_proba(X_val)[:, 1]
            pred = (proba >= 0.5).astype(int)
            scores.append(fbeta_score(y_val, pred, beta=2, pos_label=1))

        return float(np.mean(scores))

    optimizer = BayesianOptimization(
        f=cv_f2,
        pbounds={
            "iterations": (100, 500),
            "learning_rate": (0.01, 0.10),
            "depth": (3, 8),
            "l2_leaf_reg": (3.0, 50.0),
        },
        random_state=RANDOM_STATE,
        verbose=0,
    )
    optimizer.maximize(init_points=3, n_iter=10)

    best_params = optimizer.max["params"]
    best_params["iterations"] = int(round(best_params["iterations"]))
    best_params["depth"] = int(round(best_params["depth"]))

    # Cari threshold optimal berdasarkan F2-score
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
                X_tr,
                y_tr,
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

    X_tr_final, X_val_final, y_tr_final, y_val_final = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    final_model = CatBoostClassifier(
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        verbose=0,
        **best_params,
    )
    final_model.fit(
        X_tr_final,
        y_tr_final,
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

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Existing", "Attrited"], output_dict=True)

    return {
        "model": final_model,
        "best_params": best_params,
        "best_threshold": best_threshold,
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "clean_df": clean_df,
        "X": X,
        "y": y,
        "X_test": X_test,
        "y_test": y_test,
        "cat_features": cat_features,
        "feature_columns": X.columns.tolist(),
        "raw_df": raw_df,
    }


def predict_data(model, df_input: pd.DataFrame, feature_columns: list, threshold: float):
    X_input = df_input.copy()
    X_input = X_input[feature_columns]
    proba = model.predict_proba(X_input)[:, 1]
    pred = (proba >= threshold).astype(int)
    return pred, proba


def make_shap_bar(model, X_sample):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "Fitur": X_sample.columns,
        "Mean |SHAP|": mean_abs,
    }).sort_values("Mean |SHAP|", ascending=False).head(12)

    fig = px.bar(
        importance_df.sort_values("Mean |SHAP|"),
        x="Mean |SHAP|",
        y="Fitur",
        orientation="h",
        title="Fitur Paling Berpengaruh Berdasarkan SHAP",
    )
    fig.update_layout(height=480, margin=dict(l=20, r=20, t=60, b=20))
    return fig, importance_df


def make_local_shap_plot(model, one_row: pd.DataFrame):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(one_row)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    values = shap_values[0]
    local_df = pd.DataFrame({
        "Fitur": one_row.columns,
        "Nilai Input": one_row.iloc[0].values,
        "SHAP Value": values,
        "Pengaruh": np.where(values >= 0, "Menaikkan risiko churn", "Menurunkan risiko churn"),
    })
    local_df["Abs"] = np.abs(local_df["SHAP Value"])
    local_df = local_df.sort_values("Abs", ascending=False).head(10).drop(columns="Abs")
    return local_df


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("💳 Churn Prediction")
st.sidebar.caption("CatBoost + Bayesian Optimization + SHAP")

menu = st.sidebar.radio(
    "Pilih Menu",
    ["Beranda", "Informasi Dataset", "Prediksi Manual", "Prediksi Batch CSV"],
)

with st.spinner("Menyiapkan model terbaik CatBoost + Bayesian Optimization..."):
    artifacts = train_best_model()

model = artifacts["model"]
best_threshold = artifacts["best_threshold"]
feature_columns = artifacts["feature_columns"]
cat_features = artifacts["cat_features"]
clean_df = artifacts["clean_df"]
raw_df = artifacts["raw_df"]
X = artifacts["X"]

# ============================================================
# MENU 1: BERANDA
# ============================================================

if menu == "Beranda":
    st.markdown('<p class="main-title">Prediksi Churn Nasabah Kartu Kredit</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">Sistem prediksi churn menggunakan CatBoost yang dioptimasi dengan Bayesian Optimization dan dilengkapi interpretasi SHAP.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-box">
        Aplikasi ini membantu mengidentifikasi nasabah kartu kredit yang berpotensi berhenti menggunakan layanan.
        Model memberikan hasil berupa status prediksi, probabilitas churn, dan faktor-faktor yang memengaruhi prediksi.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    metrics = artifacts["metrics"]
    col1.metric("Accuracy", f"{metrics['Accuracy']:.3f}")
    col2.metric("Recall", f"{metrics['Recall']:.3f}")
    col3.metric("F1-Score", f"{metrics['F1-Score']:.3f}")
    col4.metric("ROC-AUC", f"{metrics['ROC-AUC']:.3f}")

    st.subheader("Alur Sistem")
    st.write(
        "Dataset dibersihkan sesuai preprocessing penelitian, kemudian data dibagi menjadi data latih dan data uji. "
        "Model CatBoost dilatih dengan pembobotan kelas seimbang, parameter terbaik dicari menggunakan Bayesian Optimization, "
        "lalu threshold prediksi ditentukan berdasarkan F2-score agar model lebih sensitif dalam mendeteksi nasabah churn."
    )

    st.subheader("Parameter Terbaik Model")
    params_df = pd.DataFrame([artifacts["best_params"]]).T.reset_index()
    params_df.columns = ["Parameter", "Nilai"]
    st.dataframe(params_df, use_container_width=True, hide_index=True)
    st.info(f"Threshold optimal yang digunakan untuk klasifikasi churn: {best_threshold:.2f}")

# ============================================================
# MENU 2: INFORMASI DATASET
# ============================================================

elif menu == "Informasi Dataset":
    st.markdown('<p class="main-title">Informasi Dataset</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Ringkasan data, distribusi target, dan interpretasi global model.</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Data", f"{len(raw_df):,}")
    col2.metric("Jumlah Fitur Setelah Seleksi", f"{len(feature_columns)}")
    col3.metric("Jumlah Fitur Kategorikal", f"{len(cat_features)}")

    st.subheader("Preview Dataset")
    st.dataframe(raw_df.head(20), use_container_width=True)

    st.subheader("Distribusi Target")
    target_count = raw_df[TARGET_COL].value_counts().reset_index()
    target_count.columns = ["Status Nasabah", "Jumlah"]
    fig_target = px.pie(
        target_count,
        names="Status Nasabah",
        values="Jumlah",
        hole=0.45,
        title="Proporsi Existing Customer dan Attrited Customer",
    )
    st.plotly_chart(fig_target, use_container_width=True)

    st.subheader("Statistik Deskriptif Fitur Numerik")
    st.dataframe(clean_df.describe().T, use_container_width=True)

    st.subheader("Confusion Matrix Model")
    cm = artifacts["confusion_matrix"]
    cm_fig = px.imshow(
        cm,
        text_auto=True,
        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
        x=["Existing", "Churn"],
        y=["Existing", "Churn"],
        title="Confusion Matrix - CatBoost + Bayesian Optimization",
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    st.subheader("Interpretasi Global SHAP")
    shap_sample = artifacts["X_test"].sample(n=min(500, len(artifacts["X_test"])), random_state=RANDOM_STATE)
    shap_fig, shap_importance = make_shap_bar(model, shap_sample)
    st.plotly_chart(shap_fig, use_container_width=True)
    with st.expander("Lihat tabel nilai SHAP"):
        st.dataframe(shap_importance, use_container_width=True, hide_index=True)

# ============================================================
# MENU 3: PREDIKSI MANUAL
# ============================================================

elif menu == "Prediksi Manual":
    st.markdown('<p class="main-title">Prediksi Manual</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Masukkan data nasabah secara manual untuk mengetahui risiko churn.</p>', unsafe_allow_html=True)

    input_data = {}
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    with st.form("manual_prediction_form"):
        st.write("Isi karakteristik nasabah berikut:")
        col_left, col_right = st.columns(2)

        for idx, col in enumerate(feature_columns):
            target_col_area = col_left if idx % 2 == 0 else col_right
            with target_col_area:
                if col in categorical_features:
                    options = sorted(raw_df[col].dropna().astype(str).unique().tolist()) if col in raw_df.columns else sorted(X[col].dropna().astype(str).unique().tolist())
                    input_data[col] = st.selectbox(col, options=options)
                else:
                    min_val = float(X[col].min())
                    max_val = float(X[col].max())
                    median_val = float(X[col].median())
                    input_data[col] = st.number_input(
                        col,
                        min_value=min_val,
                        max_value=max_val,
                        value=median_val,
                        step=1.0 if pd.api.types.is_integer_dtype(X[col]) else 0.01,
                    )

        submitted = st.form_submit_button("Prediksi Churn")

    if submitted:
        input_df = pd.DataFrame([input_data])
        input_df_clean, _ = clean_dataset(input_df, has_target=False)
        input_df_clean = input_df_clean[feature_columns]

        pred, proba = predict_data(model, input_df_clean, feature_columns, best_threshold)
        churn_prob = float(proba[0])
        result_label = LABEL_OUTPUT[int(pred[0])]

        st.subheader("Hasil Prediksi")
        col1, col2 = st.columns(2)
        col1.metric("Status Prediksi", result_label)
        col2.metric("Probabilitas Churn", f"{churn_prob:.2%}")

        if pred[0] == 1:
            st.markdown(
                f"""
                <div class="danger-box">
                Nasabah diprediksi berisiko churn. Probabilitas churn sebesar <b>{churn_prob:.2%}</b>,
                yaitu melewati threshold optimal model sebesar <b>{best_threshold:.2f}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="success-box">
                Nasabah diprediksi tidak churn. Probabilitas churn sebesar <b>{churn_prob:.2%}</b>,
                yaitu masih di bawah threshold optimal model sebesar <b>{best_threshold:.2f}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=churn_prob * 100,
            title={"text": "Risiko Churn (%)"},
            gauge={"axis": {"range": [0, 100]}, "threshold": {"line": {"width": 4}, "thickness": 0.75, "value": best_threshold * 100}},
        ))
        st.plotly_chart(gauge, use_container_width=True)

        st.subheader("Interpretasi Lokal SHAP")
        local_shap = make_local_shap_plot(model, input_df_clean)
        st.write("Tabel berikut menunjukkan fitur yang paling memengaruhi hasil prediksi untuk nasabah ini.")
        st.dataframe(local_shap, use_container_width=True, hide_index=True)

# ============================================================
# MENU 4: PREDIKSI BATCH CSV
# ============================================================

elif menu == "Prediksi Batch CSV":
    st.markdown('<p class="main-title">Prediksi Batch CSV</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Upload file CSV berisi banyak data nasabah untuk diprediksi sekaligus.</p>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="info-box">
        File CSV boleh berisi kolom target <b>Attrition_Flag</b> ataupun tidak. Jika ada kolom CLIENTNUM dan dua kolom Naive Bayes bawaan dataset,
        sistem akan otomatis menghapusnya sebelum prediksi.
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])

    if uploaded_file is not None:
        batch_raw = pd.read_csv(uploaded_file)
        st.subheader("Preview Data Upload")
        st.dataframe(batch_raw.head(20), use_container_width=True)

        has_target = TARGET_COL in batch_raw.columns
        if has_target:
            batch_clean, _, _, _ = clean_dataset(batch_raw, has_target=True)
            batch_features = batch_clean.drop(columns=[TARGET_COL])
        else:
            batch_features, _ = clean_dataset(batch_raw, has_target=False)

        missing_cols = [col for col in feature_columns if col not in batch_features.columns]
        if missing_cols:
            st.error("File upload belum memiliki kolom fitur yang lengkap.")
            st.write("Kolom yang belum ada:", missing_cols)
        else:
            batch_features = batch_features[feature_columns]
            pred, proba = predict_data(model, batch_features, feature_columns, best_threshold)

            result_df = batch_raw.copy()
            result_df["Probabilitas_Churn"] = proba
            result_df["Prediksi_Churn"] = pred
            result_df["Label_Prediksi"] = [LABEL_OUTPUT[int(x)] for x in pred]

            st.subheader("Ringkasan Hasil Prediksi")
            total_data = len(result_df)
            total_churn = int(result_df["Prediksi_Churn"].sum())
            churn_rate = total_churn / total_data if total_data else 0

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Data", f"{total_data:,}")
            col2.metric("Diprediksi Churn", f"{total_churn:,}")
            col3.metric("Churn Rate Prediksi", f"{churn_rate:.2%}")

            fig_batch = px.histogram(
                result_df,
                x="Probabilitas_Churn",
                nbins=30,
                title="Distribusi Probabilitas Churn pada Data Upload",
            )
            st.plotly_chart(fig_batch, use_container_width=True)

            st.subheader("Tabel Hasil Prediksi")
            st.dataframe(result_df, use_container_width=True)

            csv_result = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Hasil Prediksi CSV",
                data=csv_result,
                file_name="hasil_prediksi_churn.csv",
                mime="text/csv",
            )
