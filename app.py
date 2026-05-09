# ============================================================
# STREAMLIT APP: Prediksi Churn Nasabah Kartu Kredit
# Versi cepat: aplikasi hanya LOAD model, tidak training ulang.
# Training dilakukan sekali melalui train_model.py.
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap

st.set_page_config(
    page_title="Prediksi Churn Nasabah Kartu Kredit",
    page_icon="💳",
    layout="wide",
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

LABEL_OUTPUT = {
    0: "Tidak Churn / Existing Customer",
    1: "Churn / Attrited Customer",
}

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


@st.cache_data(show_spinner=False)
def load_raw_data(path: str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_artifacts(path: str = ARTIFACT_PATH):
    return joblib.load(path)


def clean_dataset_for_prediction(data: pd.DataFrame, artifacts: dict, has_target: bool = False):
    """Preprocessing untuk data prediksi agar konsisten dengan training."""
    df = data.copy()

    drop_existing = [col for col in DROP_COLS if col in df.columns]
    df = df.drop(columns=drop_existing)

    if has_target and TARGET_COL in df.columns:
        mapped_target = df[TARGET_COL].map(TARGET_MAP)
        if mapped_target.isna().any():
            unknown_values = df.loc[mapped_target.isna(), TARGET_COL].dropna().unique().tolist()
            raise ValueError(f"Nilai target tidak dikenali: {unknown_values}")
        df[TARGET_COL] = mapped_target.astype(int)
        df = df.drop(columns=[TARGET_COL])

    feature_columns = artifacts["feature_columns"]
    cat_features = artifacts["cat_features"]
    imputers = artifacts.get("imputers", {"numeric": {}, "categorical": {}})

    missing_cols = [col for col in feature_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom fitur belum lengkap: {missing_cols}")

    df = df[feature_columns]

    for col in feature_columns:
        if col in cat_features:
            fill_value = imputers.get("categorical", {}).get(col, "Unknown")
            df[col] = df[col].astype(str).replace({"nan": fill_value, "None": fill_value, "": fill_value}).fillna(fill_value)
        else:
            fill_value = imputers.get("numeric", {}).get(col, 0)
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(fill_value)

    return df


def predict_data(model, df_input: pd.DataFrame, threshold: float):
    proba = model.predict_proba(df_input)[:, 1]
    pred = (proba >= threshold).astype(int)
    return pred, proba


@st.cache_resource(show_spinner=False)
def get_shap_explainer(_model):
    return shap.TreeExplainer(_model)


def make_shap_bar(model, X_sample):
    explainer = get_shap_explainer(model)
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
    explainer = get_shap_explainer(model)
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


st.sidebar.title("💳 Churn Prediction")
st.sidebar.caption("CatBoost + Bayesian Optimization + SHAP")

menu = st.sidebar.radio(
    "Pilih Menu",
    ["Beranda", "Informasi Dataset", "Prediksi Manual", "Prediksi Batch CSV"],
)

if not os.path.exists(ARTIFACT_PATH):
    st.markdown('<p class="main-title">Model belum tersedia</p>', unsafe_allow_html=True)
    st.error("File model_artifacts/churn_catboost_artifacts.pkl belum ditemukan.")
    st.markdown(
        """
        Aplikasi ini sudah dibuat agar **tidak training ulang saat web dibuka**.  
        Jadi, kamu perlu melatih dan menyimpan model **sekali saja** lewat terminal:

        ```bash
        python train_model.py
        ```

        Setelah proses selesai, file model akan tersimpan di folder `model_artifacts/`.  
        Setelah itu jalankan ulang aplikasi:

        ```bash
        streamlit run app.py
        ```
        """
    )
    st.stop()

artifacts = load_artifacts(ARTIFACT_PATH)
model = artifacts["model"]
best_threshold = artifacts["best_threshold"]
feature_columns = artifacts["feature_columns"]
cat_features = artifacts["cat_features"]
clean_df = artifacts["clean_df"]
raw_df = artifacts["raw_df"]
X = artifacts["X"]

if menu == "Beranda":
    st.markdown('<p class="main-title">Prediksi Churn Nasabah Kartu Kredit</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">Sistem prediksi churn menggunakan CatBoost yang dioptimasi dengan Bayesian Optimization dan dilengkapi interpretasi SHAP.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-box">
        Versi aplikasi ini tidak melatih ulang model setiap kali website dibuka. Model terbaik sudah dimuat dari file hasil training,
        sehingga proses prediksi manual maupun batch menjadi jauh lebih cepat.
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = artifacts["metrics"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['Accuracy']:.3f}")
    col2.metric("Recall", f"{metrics['Recall']:.3f}")
    col3.metric("F1-Score", f"{metrics['F1-Score']:.3f}")
    col4.metric("ROC-AUC", f"{metrics['ROC-AUC']:.3f}")

    st.subheader("Alur Sistem")
    st.write(
        "Model dilatih sekali menggunakan CatBoost dan Bayesian Optimization, kemudian disimpan sebagai file model. "
        "Saat website dijalankan, aplikasi hanya membaca model tersebut untuk melakukan prediksi dan interpretasi SHAP. "
        "Dengan alur ini, website tidak lambat karena tidak menjalankan training ulang."
    )

    st.subheader("Parameter Terbaik Model")
    params_df = pd.DataFrame([artifacts["best_params"]]).T.reset_index()
    params_df.columns = ["Parameter", "Nilai"]
    st.dataframe(params_df, use_container_width=True, hide_index=True)
    st.info(f"Threshold optimal yang digunakan untuk klasifikasi churn: {best_threshold:.2f}")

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
    if st.button("Tampilkan SHAP Global"):
        shap_sample = artifacts["X_test"].sample(n=min(300, len(artifacts["X_test"])), random_state=RANDOM_STATE)
        shap_fig, shap_importance = make_shap_bar(model, shap_sample)
        st.plotly_chart(shap_fig, use_container_width=True)
        with st.expander("Lihat tabel nilai SHAP"):
            st.dataframe(shap_importance, use_container_width=True, hide_index=True)
    else:
        st.info("Klik tombol di atas jika ingin menampilkan SHAP Global. SHAP dibuat manual agar halaman tidak lambat saat pertama dibuka.")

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
                    if col in raw_df.columns:
                        options = sorted(raw_df[col].dropna().astype(str).unique().tolist())
                    else:
                        options = sorted(X[col].dropna().astype(str).unique().tolist())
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
        input_df_clean = clean_dataset_for_prediction(input_df, artifacts, has_target=False)

        pred, proba = predict_data(model, input_df_clean, best_threshold)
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
            gauge={
                "axis": {"range": [0, 100]},
                "threshold": {"line": {"width": 4}, "thickness": 0.75, "value": best_threshold * 100},
            },
        ))
        st.plotly_chart(gauge, use_container_width=True)

        st.subheader("Interpretasi Lokal SHAP")
        if st.button("Tampilkan SHAP untuk Nasabah Ini"):
            local_shap = make_local_shap_plot(model, input_df_clean)
            st.write("Tabel berikut menunjukkan fitur yang paling memengaruhi hasil prediksi untuk nasabah ini.")
            st.dataframe(local_shap, use_container_width=True, hide_index=True)
        else:
            st.info("Klik tombol SHAP jika ingin melihat interpretasi lokal. Prediksi tetap cepat karena SHAP tidak dihitung sebelum diminta.")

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

        try:
            has_target = TARGET_COL in batch_raw.columns
            batch_features = clean_dataset_for_prediction(batch_raw, artifacts, has_target=has_target)
            pred, proba = predict_data(model, batch_features, best_threshold)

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
        except Exception as error:
            st.error("Data upload belum sesuai dengan format fitur model.")
            st.exception(error)
