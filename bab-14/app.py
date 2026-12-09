import streamlit as st
import pandas as pd
from pathlib import Path
import joblib

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="centered"
)

# ==========================================
# 2. LOAD MODEL DAN PREPROCESSOR
# ==========================================
@st.cache_resource
def load_artifacts():
    base_dir = Path(__file__).resolve().parent
    model = joblib.load(base_dir / "model_terbaik.pkl")
    preprocessor = joblib.load(base_dir / "preprocessor.pkl")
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
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background: #F5F8FC;
    color: #142B4A;
}

.block-container {
    max-width: 900px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    padding: 1.4rem 0 1.2rem 0;
    margin-bottom: 1.2rem;
}

.brand {
    color: #315B86;
    font-size: 0.88rem;
    font-weight: 700;
    letter-spacing: .02em;
    margin-bottom: .7rem;
}

.hero h1 {
    color: #102A4C;
    font-size: 2.15rem;
    line-height: 1.25;
    font-weight: 800;
    margin: 0 0 .65rem 0;
}

.hero p {
    color: #52657D;
    font-size: 1rem;
    line-height: 1.7;
    margin: 0;
}

.section-card {
    background: #FFFFFF;
    border: 1px solid #DCE6F1;
    border-radius: 16px;
    padding: 1.35rem 1.45rem .75rem 1.45rem;
    margin: 1rem 0;
    box-shadow: 0 5px 18px rgba(27, 58, 92, .045);
}

.section-title {
    color: #142F52;
    font-size: 1.28rem;
    font-weight: 800;
    margin: 0 0 .2rem 0;
}

.section-desc {
    color: #657991;
    font-size: .88rem;
    margin-bottom: 1.15rem;
}

div[data-testid="stTextInput"] label,
div[data-testid="stSelectbox"] label {
    color: #203B5D !important;
    font-weight: 650 !important;
    font-size: .9rem !important;
}

div[data-testid="stTextInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #FBFDFF !important;
    color: #183653 !important;
    border: 1px solid #C9D7E7 !important;
    border-radius: 9px !important;
    min-height: 2.75rem;
}

div[data-testid="stTextInput"] input:focus,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
    border-color: #3978B9 !important;
    box-shadow: 0 0 0 1px #3978B9 !important;
}

div[data-testid="stSelectbox"] span {
    color: #183653 !important;
}

div[data-testid="stForm"] {
    background: transparent;
    border: none;
    padding: 0;
}

div[data-testid="stFormSubmitButton"] button {
    background: #173F68 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 3.15rem;
    font-size: 1rem;
    font-weight: 750;
    margin-top: .5rem;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: #245783 !important;
    border: none !important;
}

.result-title {
    color: #173653;
    font-size: 1.35rem;
    font-weight: 800;
    margin: 1.8rem 0 .8rem 0;
}

.result-card {
    background: #FFFFFF;
    border: 1px solid #DCE6F1;
    border-radius: 15px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 5px 18px rgba(27, 58, 92, .045);
}

.result-success {
    background: #EAF6F0;
    border-left: 5px solid #26966B;
    border-radius: 9px;
    padding: 1rem;
    color: #176344;
}

.result-danger {
    background: #FFF0EF;
    border-left: 5px solid #D65B55;
    border-radius: 9px;
    padding: 1rem;
    color: #9F302D;
}

.empty-result {
    background: #EDF4FB;
    border: 1px dashed #C7D9EC;
    border-radius: 13px;
    padding: 1.5rem 1rem;
    text-align: center;
    color: #617892;
    margin-top: 1rem;
}

div[data-testid="stMetricLabel"] {
    color: #536B85 !important;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #173F68 !important;
    font-weight: 800;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

.footer {
    text-align: center;
    color: #71849A;
    font-size: .78rem;
    margin-top: 2rem;
    padding-top: 1rem;
}

hr {
    border-color: #E2EAF3 !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. FUNGSI FORMAT ANGKA
# ==========================================
def parse_indonesian_number(value, field_name):
    """
    Format yang diterima:
    1.500.000  -> 1500000
    30         -> 30
    6,5        -> 6.5
    """
    cleaned = value.strip().replace(" ", "")

    if not cleaned:
        raise ValueError(f"Kolom {field_name} wajib diisi.")

    if "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")

    else:
        cleaned = cleaned.replace(".", "")

    try:
        number = float(cleaned)
    except ValueError:
        raise ValueError(
            f"Format angka pada {field_name} tidak valid. "
            "Gunakan titik untuk ribuan dan koma untuk desimal."
        )

    if number < 0:
        raise ValueError(f"{field_name} tidak boleh bernilai negatif.")

    return number


# ==========================================
# 5. HEADER APLIKASI
# ==========================================
st.markdown("""
<div class="hero">
    <div class="brand">🏦 &nbsp; LOAN DEFAULT PREDICTION</div>
    <h1>Prediksi Risiko Gagal Bayar Pinjaman</h1>
    <p>
        Estimasi risiko gagal bayar berdasarkan informasi calon peminjam
        menggunakan model Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. FORM INPUT DATA
# ==========================================
with st.form("prediction_form"):

    # --------------------------------------
    # INFORMASI PINJAMAN
    # --------------------------------------
    st.markdown("""
    <div class="section-card">
        <div class="section-title">Informasi Pinjaman</div>
        <div class="section-desc">
            Data dasar mengenai pinjaman dan aset calon peminjam.
        </div>
    </div>
    """, unsafe_allow_html=True)

    loan_text = st.text_input(
        "Jumlah pinjaman (LOAN)",
        value="10.000",
        help="Masukkan jumlah pinjaman. Contoh: 1.500.000"
    )

    mortdue_text = st.text_input(
        "Sisa utang KPR (MORTDUE)",
        value="50.000",
        help="Masukkan sisa utang KPR. Contoh: 500.000"
    )

    value_text = st.text_input(
        "Nilai properti (VALUE)",
        value="80.000",
        help="Masukkan nilai properti. Contoh: 800.000"
    )

    reason = st.selectbox(
        "Tujuan pinjaman (REASON)",
        ["DebtCon", "HomeImp"],
        format_func=lambda x: {
            "DebtCon": "Debt Consolidation",
            "HomeImp": "Home Improvement"
        }[x]
    )

    # --------------------------------------
    # RIWAYAT KREDIT
    # --------------------------------------
    st.markdown("---")
    st.markdown("""
    <div class="section-card">
        <div class="section-title">Riwayat Kredit</div>
        <div class="section-desc">
            Informasi pekerjaan, riwayat pembayaran, dan kondisi kredit.
        </div>
    </div>
    """, unsafe_allow_html=True)

    job = st.selectbox(
        "Pekerjaan (JOB)",
        ["Mgr", "Office", "Other", "ProfExe", "Sales", "Self"],
        format_func=lambda x: {
            "Mgr": "Manager",
            "Office": "Office",
            "Other": "Other",
            "ProfExe": "Professional / Executive",
            "Sales": "Sales",
            "Self": "Self-employed"
        }[x]
    )

    yoj_text = st.text_input(
        "Lama bekerja (YOJ)",
        value="5",
        help="Masukkan lama bekerja dalam tahun. Desimal dapat memakai koma, misalnya 5,5."
    )

    derog_text = st.text_input(
        "Catatan kredit buruk (DEROG)",
        value="0",
        help="Jumlah catatan kredit buruk."
    )

    delinq_text = st.text_input(
        "Keterlambatan pembayaran (DELINQ)",
        value="0",
        help="Jumlah keterlambatan pembayaran."
    )

    clage_text = st.text_input(
        "Usia riwayat kredit (CLAGE)",
        value="100",
        help="Usia riwayat kredit dalam bulan."
    )

    ninq_text = st.text_input(
        "Jumlah pertanyaan kredit (NINQ)",
        value="1",
        help="Jumlah pertanyaan kredit."
    )

    clno_text = st.text_input(
        "Jumlah akun kredit (CLNO)",
        value="10",
        help="Jumlah akun kredit."
    )

    debtinc_text = st.text_input(
        "Rasio utang terhadap pendapatan (DEBTINC)",
        value="30",
        help="Masukkan rasio utang terhadap pendapatan. Contoh: 30 atau 30,5."
    )

    st.markdown("---")
    submitted = st.form_submit_button(
        "Prediksi Risiko Gagal Bayar",
        use_container_width=True
    )


# ==========================================
# 7. PROSES PREDIKSI
# ==========================================
if submitted:
    try:
        # Konversi input teks menjadi angka.
        # Titik digunakan sebagai pemisah ribuan,
        # sedangkan koma digunakan sebagai pemisah desimal.
        input_data = pd.DataFrame([{
            "LOAN": parse_indonesian_number(loan_text, "LOAN"),
            "MORTDUE": parse_indonesian_number(mortdue_text, "MORTDUE"),
            "VALUE": parse_indonesian_number(value_text, "VALUE"),
            "REASON": reason,
            "JOB": job,
            "YOJ": parse_indonesian_number(yoj_text, "YOJ"),
            "DEROG": parse_indonesian_number(derog_text, "DEROG"),
            "DELINQ": parse_indonesian_number(delinq_text, "DELINQ"),
            "CLAGE": parse_indonesian_number(clage_text, "CLAGE"),
            "NINQ": parse_indonesian_number(ninq_text, "NINQ"),
            "CLNO": parse_indonesian_number(clno_text, "CLNO"),
            "DEBTINC": parse_indonesian_number(debtinc_text, "DEBTINC")
        }])

        # Transformasi menggunakan preprocessor hasil training.
        input_processed = preprocessor.transform(input_data)

        # Prediksi kelas.
        prediction = model.predict(input_processed)[0]

        # Mengambil probabilitas kelas gagal bayar (BAD = 1).
        probability = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_processed)[0]
            classes = list(model.classes_)

            if 1 in classes:
                default_index = classes.index(1)
                probability = float(probabilities[default_index])

        st.markdown(
            '<div class="result-title">Hasil Prediksi</div>',
            unsafe_allow_html=True
        )

        with st.container(border=True):
            if prediction == 1:
                st.markdown("""
                <div class="result-danger">
                    <strong>Gagal Bayar</strong><br><br>
                    Calon peminjam diprediksi berpotensi mengalami gagal bayar.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-success">
                    <strong>Tidak Gagal Bayar</strong><br><br>
                    Calon peminjam diprediksi tidak berpotensi mengalami gagal bayar.
                </div>
                """, unsafe_allow_html=True)

            if probability is not None:
                st.metric(
                    label="Probabilitas Gagal Bayar",
                    value=f"{probability * 100:.2f}%"
                )
            else:
                st.info("Probabilitas gagal bayar tidak tersedia untuk model ini.")

            st.caption(
                "Prediksi dihasilkan menggunakan model Machine Learning yang telah dilatih."
            )

        with st.expander("Lihat Informasi Calon Peminjam"):
            st.dataframe(input_data, use_container_width=True)

    except ValueError as e:
        st.error(str(e))

    except Exception as e:
        st.error("Terjadi kesalahan saat melakukan prediksi.")
        st.exception(e)

else:
    st.markdown("""
    <div class="result-title">Hasil Prediksi</div>
    <div class="empty-result">
        <div style="font-size: 2rem; margin-bottom: .5rem;">▥</div>
        <strong>Hasil prediksi akan ditampilkan di sini</strong><br>
        Setelah Anda mengisi informasi dan menekan tombol prediksi.
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 8. FOOTER
# ==========================================
st.markdown("""
<div class="footer">
    Hasil prediksi merupakan estimasi model, bukan keputusan kredit.<br>
    Loan Default Prediction | Proyek Mini Machine Learning
</div>
""", unsafe_allow_html=True)
