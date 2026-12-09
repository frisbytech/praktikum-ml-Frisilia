
import streamlit as st
import pandas as pd
from pathlib import Path
import joblib

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Prediksi Gagal Bayar Pinjaman",
    layout="centered"
)


# ==========================================
# 2. LOAD MODEL DAN PREPROCESSOR
# ==========================================
@st.cache_resource
def load_artifacts():
    BASE_DIR = Path(__file__).resolve().parent

    model_path = BASE_DIR / "model_terbaik.pkl"
    preprocessor_path = BASE_DIR / "preprocessor.pkl"

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    return model, preprocessor


try:
    model, preprocessor = load_artifacts()

except Exception as e:
    st.error("Gagal memuat model atau preprocessor.")
    st.exception(e)
    st.stop()


# ==========================================
# 3. CUSTOM CSS
# ==========================================
st.markdown("""
<style>

/* Background */
.stApp {
    background-color: #151D42;
    color: #FFFFFF;
}

.block-container {
    max-width: 950px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Header */
.header {
    text-align: center;
    margin-bottom: 35px;
}

.header-icon {
    background-color: #BD2927;
    color: #FFFFFF;
    width: 55px;
    height: 55px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 21px;
    font-weight: bold;
    margin: 0 auto 15px auto;
}

.header h1 {
    color: #E58A82 !important;
    font-size: 34px;
    font-weight: 700;
    margin-bottom: 10px;
}

.header p {
    color: #FFFFFF !important;
    font-size: 14px;
    line-height: 1.7;
}

/* Form Card */
div[data-testid="stForm"] {
    background-color: #202F68;
    padding: 30px;
    border-radius: 15px;
    border: 1px solid #34477E;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
}

/* Form Text */
div[data-testid="stForm"] h3,
div[data-testid="stForm"] h4,
div[data-testid="stForm"] p,
div[data-testid="stForm"] label,
div[data-testid="stForm"] strong {
    color: #FFFFFF !important;
}

/* Input */
div[data-testid="stForm"] input {
    background-color: #151D42 !important;
    color: #FFFFFF !important;
    border: 1px solid #52669A !important;
    border-radius: 7px !important;
}

/* Dropdown */
div[data-testid="stForm"] div[data-baseweb="select"] > div {
    background-color: #151D42 !important;
    border-color: #52669A !important;
}

div[data-testid="stForm"] div[data-baseweb="select"] span {
    color: #FFFFFF !important;
}

/* Number Input Buttons */
div[data-testid="stForm"] div[data-testid="stNumberInput"] button {
    background-color: #151D42 !important;
    color: #E58A82 !important;
}

/* Divider */
div[data-testid="stForm"] hr {
    border-color: #52669A;
}

/* Prediction Button */
div[data-testid="stFormSubmitButton"] button {
    background-color: #BD2927 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    height: 48px;
    font-weight: 600;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background-color: #D83B37 !important;
    color: #FFFFFF !important;
}

/* Result Heading */
.result-heading {
    color: #E58A82;
    font-size: 23px;
    font-weight: 700;
    margin: 30px 0 15px 0;
}

/* Result Card */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #202F68;
    border-color: #34477E;
    border-radius: 14px;
}

/* Result Text */
div[data-testid="stMetricLabel"] {
    color: #E58A82 !important;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #AAB7D4;
    font-size: 12px;
    margin-top: 35px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. HEADER APLIKASI
# ==========================================
st.markdown("""
<div class="header">
    <div class="header-icon">LP</div>
    <h1>Prediksi Gagal Bayar Pinjaman</h1>
    <p>
        Sistem Prediksi Berbasis Machine Learning
        <br>
        Memprediksi risiko gagal bayar berdasarkan informasi calon peminjam.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. FORM INPUT DATA
# ==========================================
with st.form("prediction_form"):

    st.markdown("### Informasi Calon Peminjam")

    st.write(
        "Masukkan data calon peminjam untuk memprediksi risiko gagal bayar."
    )

    col1, col2 = st.columns(2)

    # Informasi Pinjaman
    with col1:

        st.markdown("**Informasi Pinjaman**")

        LOAN = st.number_input(
            "Jumlah Pinjaman (LOAN)",
            min_value=0.0,
            value=10000.0
        )

        MORTDUE = st.number_input(
            "Sisa Utang KPR (MORTDUE)",
            min_value=0.0,
            value=50000.0
        )

        VALUE = st.number_input(
            "Nilai Properti (VALUE)",
            min_value=0.0,
            value=80000.0
        )

        REASON = st.selectbox(
            "Tujuan Pinjaman (REASON)",
            ["DebtCon", "HomeImp"]
        )

        JOB = st.selectbox(
            "Pekerjaan (JOB)",
            ["Mgr", "Office", "Other", "ProfExe", "Sales", "Self"]
        )

        YOJ = st.number_input(
            "Lama Bekerja (YOJ)",
            min_value=0.0,
            value=5.0
        )

    # Informasi Kredit
    with col2:

        st.markdown("**Informasi Kredit**")

        DEROG = st.number_input(
            "Catatan Kredit Buruk (DEROG)",
            min_value=0.0,
            value=0.0
        )

        DELINQ = st.number_input(
            "Keterlambatan Pembayaran (DELINQ)",
            min_value=0.0,
            value=0.0
        )

        CLAGE = st.number_input(
            "Usia Riwayat Kredit (CLAGE)",
            min_value=0.0,
            value=100.0
        )

        NINQ = st.number_input(
            "Jumlah Pertanyaan Kredit (NINQ)",
            min_value=0.0,
            value=1.0
        )

        CLNO = st.number_input(
            "Jumlah Akun Kredit (CLNO)",
            min_value=0.0,
            value=10.0
        )

        DEBTINC = st.number_input(
            "Rasio Utang terhadap Pendapatan (DEBTINC)",
            min_value=0.0,
            value=30.0
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "Prediksi Risiko Gagal Bayar",
        use_container_width=True
    )


# ==========================================
# 6. PROSES PREDIKSI
# ==========================================
if submitted:

    input_data = pd.DataFrame([{
        "LOAN": LOAN,
        "MORTDUE": MORTDUE,
        "VALUE": VALUE,
        "REASON": REASON,
        "JOB": JOB,
        "YOJ": YOJ,
        "DEROG": DEROG,
        "DELINQ": DELINQ,
        "CLAGE": CLAGE,
        "NINQ": NINQ,
        "CLNO": CLNO,
        "DEBTINC": DEBTINC
    }])

    try:

        # Melakukan preprocessing
        input_processed = preprocessor.transform(input_data)

        # Melakukan prediksi
        prediction = model.predict(input_processed)[0]

        # Menghitung probabilitas gagal bayar
        probability = None

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_processed)[0]
            classes = list(model.classes_)

            if 1 in classes:
                default_index = classes.index(1)
                probability = probabilities[default_index]

        # ==================================
        # 7. MENAMPILKAN HASIL PREDIKSI
        # ==================================
        st.markdown(
            '<div class="result-heading">Hasil Prediksi</div>',
            unsafe_allow_html=True
        )

        with st.container(border=True):

            if prediction == 1:

                st.error(
                    "**Gagal Bayar**\n\n"
                    "Calon peminjam diprediksi berpotensi "
                    "mengalami gagal bayar."
                )

            else:

                st.success(
                    "**Tidak Gagal Bayar**\n\n"
                    "Calon peminjam diprediksi tidak berpotensi "
                    "mengalami gagal bayar."
                )

            if probability is not None:

                st.metric(
                    label="Probabilitas Gagal Bayar",
                    value=f"{probability * 100:.2f}%"
                )

            else:

                st.info(
                    "Probabilitas gagal bayar tidak tersedia "
                    "untuk model ini."
                )

            st.caption(
                "Prediksi dihasilkan menggunakan model "
                "Machine Learning yang telah dilatih."
            )

        # Menampilkan data input
        with st.expander("Lihat Informasi Calon Peminjam"):

            st.dataframe(
                input_data,
                use_container_width=True
            )

    except Exception as e:

        st.error("Terjadi kesalahan saat melakukan prediksi.")
        st.exception(e)


# ==========================================
# 8. FOOTER
# ==========================================
st.markdown("""
<div class="footer">
    Prediksi Gagal Bayar Pinjaman | Proyek Mini Machine Learning
</div>
""", unsafe_allow_html=True)
