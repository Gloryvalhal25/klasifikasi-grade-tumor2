import io
import math
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# KONFIGURASI HALAMAN & GAYA UI MODERN
# =============================================================================
st.set_page_config(
    page_title="NeuroGrade XAI — Klasifikasi Grade Tumor Otak",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', system-ui, sans-serif;
    }
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #0c4a6e 55%, #0f766e 100%);
        border-radius: 18px;
        padding: 1.4rem 1.75rem;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin: 0.25rem 0 0 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.9rem;
    }
    .pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.76rem;
        color: #f8fafc;
        font-weight: 500;
    }
    .pill strong {
        font-family: 'JetBrains Mono', monospace;
        color: #7dd3fc;
    }
    .disclaimer-box {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        font-size: 0.82rem;
        color: #78350f;
        margin-bottom: 1.1rem;
    }
    .card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.9rem;
    }
    .pred-card-hgg {
        background: #ffffff;
        border: 1px solid #fecdd3;
        border-top: 5px solid #e11d48;
        border-radius: 16px;
        padding: 1.25rem;
        box-shadow: 0 4px 14px rgba(225, 29, 72, 0.08);
    }
    .pred-card-lgg {
        background: #ffffff;
        border: 1px solid #a7f3d0;
        border-top: 5px solid #059669;
        border-radius: 16px;
        padding: 1.25rem;
        box-shadow: 0 4px 14px rgba(5, 150, 105, 0.08);
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.74rem;
        color: #64748b;
        font-weight: 600;
        margin: 0;
    }
    .kpi-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.35rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0.2rem 0;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #475569;
        margin: 0;
    }
    .attr-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.85rem;
        height: 100%;
    }
    .mono-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #0369a1;
        background: #f0f9ff;
        border: 1px solid #bae6fd;
        padding: 0.1rem 0.45rem;
        border-radius: 6px;
    }
    .badge-tumor { background: #fff1f2; color: #be123c; border: 1px solid #fecdd3; border-radius: 999px; padding: 2px 9px; font-size: 0.7rem; font-weight: 600; }
    .badge-brain { background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; border-radius: 999px; padding: 2px 9px; font-size: 0.7rem; font-weight: 600; }
    .badge-geo   { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; border-radius: 999px; padding: 2px 9px; font-size: 0.7rem; font-weight: 600; }
    .stat-mini-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        margin-top: 0.65rem;
        text-align: center;
    }
    .stat-mini {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 4px 6px;
        font-size: 0.72rem;
    }
    .stat-mini b {
        font-family: 'JetBrains Mono', monospace;
        display: block;
        color: #0f172a;
        font-size: 0.78rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #ffffff;
        padding: 6px;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# MUAT MODEL BUNDLE ASLI (.joblib)
# =============================================================================
@st.cache_resource
def load_bundle():
    return joblib.load("model_grade_tumor.joblib")


try:
    bundle = load_bundle()
    model = bundle["model"]
    features = bundle["features"]
    defaults = bundle["defaults"]
    model_name = bundle.get("model_name", "RandomForestClassifier")
    test_auc = float(bundle.get("test_auc", 0.8977))
except Exception as exc:
    st.error(
        f"Gagal memuat `model_grade_tumor.joblib`: {exc}. "
        "Pastikan file `model_grade_tumor.joblib` berada di folder yang sama dengan `app.py`."
    )
    st.stop()


# =============================================================================
# METADATA ATRIBUT & DATA TERVERIFIKASI DARI NOTEBOOK BRATS 2020
# =============================================================================
FEATURE_META = [
    {
        "key": "vol_ET_ml",
        "name": "Volume Enhancing Tumor",
        "unit": "ml",
        "group": "tumor",
        "group_label": "Volumetrik Tumor",
        "min": 0.0,
        "max": 115.0,
        "step": 0.1,
        "median": 15.090,
        "mean": 19.698,
        "outliers": 10,
        "perm_imp": 0.3525,
        "perm_std": 0.1000,
        "hgg_med": 19.46,
        "lgg_med": 0.82,
        "short": "Volume area tumor aktif yang menyerap zat kontras MRI (label 4).",
        "desc": (
            "Menunjukkan volume jaringan tumor yang mengalami peningkatan kontras "
            "(enhancing tumor) akibat kerusakan sawar darah-otak. Penanda paling dominan "
            "membedakan HGG dan LGG: 35,5% pasien LGG bernilai 0 ml, sedangkan 0% HGG bernilai 0 ml."
        ),
    },
    {
        "key": "vol_TC_ml",
        "name": "Volume Tumor Core",
        "unit": "ml",
        "group": "tumor",
        "group_label": "Volumetrik Tumor",
        "min": 0.0,
        "max": 195.0,
        "step": 0.5,
        "median": 33.808,
        "mean": 41.817,
        "outliers": 8,
        "perm_imp": -0.0402,
        "perm_std": 0.0156,
        "hgg_med": 32.54,
        "lgg_med": 44.59,
        "short": "Volume inti tumor (gabungan area nekrotik/non-enhancing + enhancing).",
        "desc": (
            "Menunjukkan volume inti tumor (Tumor Core) yang mencakup jaringan nekrosis, "
            "tumor non-enhancing, dan enhancing tumor (ET ⊂ TC). Median LGG (44,59 ml) sedikit "
            "lebih besar daripada HGG (32,54 ml), berkorelasi r = −0,23 terhadap HGG."
        ),
    },
    {
        "key": "vol_WT_ml",
        "name": "Volume Whole Tumor",
        "unit": "ml",
        "group": "tumor",
        "group_label": "Volumetrik Tumor",
        "min": 0.0,
        "max": 365.0,
        "step": 1.0,
        "median": 90.740,
        "mean": 99.547,
        "outliers": 2,
        "perm_imp": -0.0170,
        "perm_std": 0.0141,
        "hgg_med": 91.13,
        "lgg_med": 86.32,
        "short": "Volume keseluruhan tumor termasuk edema peritumoral (ET ⊂ TC ⊂ WT).",
        "desc": (
            "Total seluruh area abnormal pada MRI, yaitu gabungan Tumor Core ditambah edema "
            "di sekitarnya. Median HGG (91,13 ml) dan LGG (86,32 ml) relatif mirip sehingga "
            "ukuran total saja tidak cukup untuk menentukan grade."
        ),
    },
    {
        "key": "n_tumor_slices",
        "name": "Jumlah Slice Bertumor",
        "unit": "slice",
        "group": "tumor",
        "group_label": "Volumetrik Tumor",
        "min": 0.0,
        "max": 110.0,
        "step": 1.0,
        "median": 68.0,
        "mean": 66.18,
        "outliers": 0,
        "perm_imp": -0.0263,
        "perm_std": 0.0123,
        "hgg_med": 68.0,
        "lgg_med": 65.5,
        "short": "Banyaknya irisan aksial MRI yang mengandung jaringan tumor.",
        "desc": (
            "Mengukur sebaran vertikal (sumbu Z) tumor di sepanjang irisan citra MRI. "
            "Berkorelasi kuat dengan volume keseluruhan tumor (vol_WT_ml, r = +0,75)."
        ),
    },
    {
        "key": "brain_ml",
        "name": "Volume Total Otak",
        "unit": "ml",
        "group": "brain",
        "group_label": "Anatomi Otak",
        "min": 900.0,
        "max": 2000.0,
        "step": 5.0,
        "median": 1451.83,
        "mean": 1449.48,
        "outliers": 7,
        "perm_imp": -0.0120,
        "perm_std": 0.0120,
        "hgg_med": 1458.45,
        "lgg_med": 1434.00,
        "short": "Volume keseluruhan jaringan otak pasien dalam mililiter.",
        "desc": (
            "Kapasitas total volume otak pasien pada citra MRI. Menjadi referensi beban "
            "tumor relatif terhadap ukuran kepala dan berkorelasi kuat dengan brain_dy (r = +0,67)."
        ),
    },
    {
        "key": "brain_dy",
        "name": "Panjang Bounding Box Otak (Y)",
        "unit": "voxel",
        "group": "brain",
        "group_label": "Anatomi Otak",
        "min": 140.0,
        "max": 200.0,
        "step": 1.0,
        "median": 170.0,
        "mean": 169.62,
        "outliers": 3,
        "perm_imp": 0.0128,
        "perm_std": 0.0062,
        "hgg_med": None,
        "lgg_med": None,
        "short": "Dimensi anterior–posterior (depan–belakang) otak pada citra MRI.",
        "desc": (
            "Rentang panjang otak pada sumbu Y (1 voxel = 1 mm pada resolusi 1×1×1). "
            "Memiliki permutation importance positif peringkat kedua (+0,0128), jauh di bawah vol_ET_ml."
        ),
    },
    {
        "key": "brain_dx",
        "name": "Lebar Bounding Box Otak (X)",
        "unit": "voxel",
        "group": "brain",
        "group_label": "Anatomi Otak",
        "min": 115.0,
        "max": 165.0,
        "step": 1.0,
        "median": 138.0,
        "mean": 137.55,
        "outliers": 2,
        "perm_imp": 0.0032,
        "perm_std": 0.0151,
        "hgg_med": None,
        "lgg_med": None,
        "short": "Dimensi lateral (kiri–kanan) otak pada citra MRI.",
        "desc": (
            "Lebar maksimum otak pasien pada sumbu X dalam satuan voxel/mm. "
            "Memberikan konteks dimensi anatomis dengan pengaruh prediktif sangat kecil (+0,0032)."
        ),
    },
    {
        "key": "n_slices",
        "name": "Jumlah Total Slice Otak",
        "unit": "slice",
        "group": "brain",
        "group_label": "Anatomi Otak",
        "min": 80.0,
        "max": 155.0,
        "step": 1.0,
        "median": 135.0,
        "mean": 134.09,
        "outliers": 7,
        "perm_imp": -0.0017,
        "perm_std": 0.0073,
        "hgg_med": None,
        "lgg_med": None,
        "short": "Total irisan aksial MRI yang memuat jaringan otak.",
        "desc": (
            "Tinggi vertikal jaringan otak dalam jumlah irisan (dari total 155 slice volume MRI BraTS). "
            "Menjadi penyebut alami bagi proporsi n_tumor_slices."
        ),
    },
    {
        "key": "x0",
        "name": "Koordinat Awal Crop (X0)",
        "unit": "voxel",
        "group": "geo",
        "group_label": "Geometri MRI",
        "min": 15.0,
        "max": 30.0,
        "step": 1.0,
        "median": 22.0,
        "mean": 22.12,
        "outliers": 18,
        "perm_imp": 0.0006,
        "perm_std": 0.0042,
        "hgg_med": None,
        "lgg_med": None,
        "short": "Titik awal pemotongan (crop) bounding box otak pada sumbu X.",
        "desc": (
            "Indeks piksel awal sisi kiri bounding box otak pada citra 240×240. "
            "Mencerminkan posisi kepala saat registrasi citra; kontribusinya mendekati nol (+0,0006)."
        ),
    },
    {
        "key": "y0",
        "name": "Koordinat Awal Crop (Y0)",
        "unit": "voxel",
        "group": "geo",
        "group_label": "Geometri MRI",
        "min": 10.0,
        "max": 45.0,
        "step": 1.0,
        "median": 33.0,
        "mean": 32.87,
        "outliers": 19,
        "perm_imp": -0.0142,
        "perm_std": 0.0140,
        "hgg_med": None,
        "lgg_med": None,
        "short": "Titik awal pemotongan (crop) bounding box otak pada sumbu Y.",
        "desc": (
            "Indeks piksel awal sisi atas bounding box otak pada citra 240×240. "
            "Berkaitan dengan posisi anatomis kepala saat registrasi standar, bukan ciri biologis tumor."
        ),
    },
    {
        "key": "side",
        "name": "Ukuran Sisi Crop Persegi",
        "unit": "voxel",
        "group": "geo",
        "group_label": "Geometri MRI",
        "min": 190.0,
        "max": 210.0,
        "step": 1.0,
        "median": 192.0,
        "mean": 192.09,
        "outliers": 11,
        "perm_imp": 0.0000,
        "perm_std": 0.0000,
        "hgg_med": None,
        "lgg_med": None,
        "short": "Panjang sisi kotak persegi hasil cropping citra MRI (umumnya 192).",
        "desc": (
            "Mayoritas pasien bernilai tepat 192 voxel (kuartil 25%–75% = 192); hanya 11 pasien "
            "lebih besar hingga 201. Permutation importance-nya tepat 0,0000."
        ),
    },
    {
        "key": "tumor_outside_brain_vox",
        "name": "Voxel Tumor di Luar Masker Otak",
        "unit": "voxel",
        "group": "geo",
        "group_label": "Geometri MRI",
        "min": 0.0,
        "max": 600.0,
        "step": 1.0,
        "median": 0.0,
        "mean": 3.38,
        "outliers": 36,
        "perm_imp": -0.0014,
        "perm_std": 0.0034,
        "hgg_med": None,
        "lgg_med": None,
        "short": "Jumlah voxel label tumor yang berada di luar batas masker otak.",
        "desc": (
            "Indikator artefak tepi segmentasi (skull-stripping). Mayoritas pasien bernilai 0 "
            "sehingga 36 pasien dengan nilai > 0 tercatat sebagai outlier IQR, namun dipertahankan sebagai variasi nyata."
        ),
    },
]
META_BY_KEY = {m["key"]: m for m in FEATURE_META}

PRESETS = {
    "Median Dataset": {k: float(defaults[k]) for k in features},
    "Profil Tipikal HGG": {
        "x0": 21.0, "y0": 32.0, "side": 192.0, "n_slices": 128.0, "n_tumor_slices": 83.0,
        "brain_dx": 139.0, "brain_dy": 172.0, "brain_ml": 1458.45, "tumor_outside_brain_vox": 0.0,
        "vol_WT_ml": 211.979, "vol_TC_ml": 43.185, "vol_ET_ml": 27.742,
    },
    "LGG (ET = 0 ml)": {
        "x0": 22.0, "y0": 33.0, "side": 192.0, "n_slices": 134.0, "n_tumor_slices": 65.0,
        "brain_dx": 137.0, "brain_dy": 168.0, "brain_ml": 1434.00, "tumor_outside_brain_vox": 0.0,
        "vol_WT_ml": 86.32, "vol_TC_ml": 44.59, "vol_ET_ml": 0.0,
    },
    "Kasus Ambigu (ET Kecil)": {
        "x0": 22.0, "y0": 33.0, "side": 192.0, "n_slices": 135.0, "n_tumor_slices": 66.0,
        "brain_dx": 138.0, "brain_dy": 169.0, "brain_ml": 1440.00, "tumor_outside_brain_vox": 0.0,
        "vol_WT_ml": 95.0, "vol_TC_ml": 52.0, "vol_ET_ml": 2.1,
    },
}

VERIFIED_RELATIONS = [
    {
        "pair": "vol_WT_ml ↔ vol_TC_ml",
        "from": "vol_WT_ml",
        "to": "vol_TC_ml",
        "r": 0.76,
        "type": "Antar Fitur",
        "strength": "Korelasi Positif Kuat",
        "desc": (
            "Korelasi tertinggi di seluruh dataset (r = +0,76). Karena Tumor Core (TC) merupakan bagian "
            "di dalam Whole Tumor (WT), pertumbuhan inti tumor hampir selalu diikuti pembesaran volume keseluruhan."
        ),
    },
    {
        "pair": "n_tumor_slices ↔ vol_WT_ml",
        "from": "n_tumor_slices",
        "to": "vol_WT_ml",
        "r": 0.75,
        "type": "Antar Fitur",
        "strength": "Korelasi Positif Kuat",
        "desc": (
            "Semakin banyak irisan aksial MRI yang memuat jaringan tumor (n_tumor_slices), "
            "semakin besar pula total volume Whole Tumor (vol_WT_ml, r = +0,75)."
        ),
    },
    {
        "pair": "brain_dy ↔ brain_ml",
        "from": "brain_dy",
        "to": "brain_ml",
        "r": 0.67,
        "type": "Antar Fitur",
        "strength": "Korelasi Positif Kuat",
        "desc": (
            "Panjang bounding box otak sumbu anterior–posterior (brain_dy) berkorelasi erat "
            "dengan volume total otak (brain_ml, r = +0,67) karena geometri 3D tengkorak."
        ),
    },
    {
        "pair": "vol_ET_ml ↔ Grade (HGG = 1)",
        "from": "vol_ET_ml",
        "to": "Grade (HGG)",
        "r": 0.38,
        "type": "Ke Target Grade",
        "strength": "Prediktor Positif Utama",
        "desc": (
            "Fitur dengan korelasi linier terbesar terhadap kelas HGG (r = +0,38). Secara non-linier "
            "pengaruhnya jauh lebih besar lagi (Permutation Importance +0,3525) karena nilai 0 ml hanya ada pada LGG."
        ),
    },
    {
        "pair": "vol_TC_ml ↔ Grade (HGG = 1)",
        "from": "vol_TC_ml",
        "to": "Grade (HGG)",
        "r": -0.23,
        "type": "Ke Target Grade",
        "strength": "Korelasi Negatif Sedang",
        "desc": (
            "Berkorelasi negatif terhadap HGG (r = −0,23): pada BraTS 2020, median vol_TC_ml LGG (44,59 ml) "
            "lebih besar dari HGG (32,54 ml). Tumor Core besar dengan Enhancing Tumor kecil/nol mengarah ke LGG."
        ),
    },
]

SAMPLE_CSV = """pid,x0,y0,side,n_slices,n_tumor_slices,brain_dx,brain_dy,brain_ml,tumor_outside_brain_vox,vol_WT_ml,vol_TC_ml,vol_ET_ml
BraTS20_Training_001,21,32,192,128,83,139,172,1458.45,0,211.979,43.185,27.742
BraTS20_Training_002,22,27,195,135,55,137,169,1445.10,0,67.008,15.709,6.549
BraTS20_Training_003,23,32,192,130,52,136,168,1420.50,0,29.807,3.731,2.998
BraTS20_Training_004,23,30,192,136,68,138,170,1451.83,0,103.496,26.400,15.498
BraTS20_Training_005,21,33,192,135,51,138,171,1460.20,0,21.963,14.410,10.786
Contoh_LGG_Tanpa_ET,22,33,192,134,65,137,168,1434.00,0,86.320,44.590,0.000
"""


# =============================================================================
# FUNGSI HELPER MODEL & XAI LOKAL ASLI
# =============================================================================
def get_class_indices():
    classes = list(model.classes_)
    hgg_idx = classes.index("HGG") if "HGG" in classes else 0
    lgg_idx = classes.index("LGG") if "LGG" in classes else (1 - hgg_idx)
    return hgg_idx, lgg_idx


def predict_single(row_dict):
    x_df = pd.DataFrame([row_dict], columns=features)
    pred = str(model.predict(x_df)[0])
    proba = model.predict_proba(x_df)[0]
    hgg_idx, lgg_idx = get_class_indices()
    return pred, float(proba[hgg_idx]), float(proba[lgg_idx])


def compute_local_xai(row_dict, base_prob_hgg):
    """
    Menghitung kontribusi XAI lokal langsung dari model_grade_tumor.joblib
    dengan metode Leave-One-Feature-To-Median (Occlusion):
    Delta P(HGG) = P(HGG | input asli) - P(HGG | fitur_i diganti median dataset).
    Positif (+) berarti nilai fitur pasien mendorong ke HGG; negatif (-) mendorong ke LGG.
    """
    hgg_idx, _ = get_class_indices()
    perturbed_rows = []
    for col in features:
        r = dict(row_dict)
        r[col] = float(defaults[col])
        perturbed_rows.append(r)
    batch_df = pd.DataFrame(perturbed_rows, columns=features)
    probs = model.predict_proba(batch_df)[:, hgg_idx]
    contribs = {col: float(base_prob_hgg - probs[i]) for i, col in enumerate(features)}
    return contribs


def get_model_gini_importances():
    """Mengambil Gini feature_importances_ langsung dari RandomForest di dalam pipeline."""
    est = model
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        est = model.named_steps["model"]
    if hasattr(est, "feature_importances_") and len(est.feature_importances_) == len(features):
        return {col: float(val) for col, val in zip(features, est.feature_importances_)}
    return None


def render_subregion_svg(wt, tc, et):
    wt_v = max(5.0, float(wt))
    tc_v = max(0.5, min(wt_v, float(tc)))
    et_v = max(0.0, min(tc_v, float(et)))

    r_wt = max(34.0, min(78.0, 22.0 + (wt_v ** (1 / 3)) * 8.2))
    r_tc = max(18.0, min(r_wt - 8.0, ((tc_v ** (1 / 3)) / (wt_v ** (1 / 3))) * r_wt))
    r_et = 0.0 if et_v <= 0.05 else max(8.0, min(r_tc - 4.0, ((et_v ** (1 / 3)) / (wt_v ** (1 / 3))) * r_wt))
    et_text = "ET=0" if et_v <= 0.05 else "ET"

    return f"""
    <div style="display:flex;justify-content:center;padding:8px 0;">
      <svg viewBox="0 0 320 225" style="width:100%;max-width:320px;height:auto;">
        <ellipse cx="160" cy="112" rx="142" ry="98" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="5 4" />
        <text x="160" y="28" text-anchor="middle" font-size="10" fill="#64748b" font-family="Inter, sans-serif" font-weight="600">Otak Total (brain_ml)</text>
        <circle cx="160" cy="120" r="{r_wt:.1f}" fill="#bae6fd" fill-opacity="0.72" stroke="#0284c7" stroke-width="2.5" />
        <circle cx="160" cy="124" r="{r_tc:.1f}" fill="#fde68a" fill-opacity="0.85" stroke="#d97706" stroke-width="2.5" />
        <circle cx="160" cy="128" r="{r_et:.1f}" fill="#fecdd3" fill-opacity="0.95" stroke="#e11d48" stroke-width="2.5" />
        <text x="160" y="62" text-anchor="middle" font-size="10" fill="#0369a1" font-weight="700" font-family="JetBrains Mono, monospace">WT ({wt:.1f} ml)</text>
        <text x="160" y="92" text-anchor="middle" font-size="10" fill="#b45309" font-weight="700" font-family="JetBrains Mono, monospace">TC ({tc:.1f} ml)</text>
        <text x="160" y="132" text-anchor="middle" font-size="11" fill="#be123c" font-weight="800" font-family="JetBrains Mono, monospace">{et_text}</text>
      </svg>
    </div>
    """


# =============================================================================
# INISIALISASI SESSION STATE UNTUK INPUT PASIEN
# =============================================================================
for col in features:
    if f"inp_{col}" not in st.session_state:
        st.session_state[f"inp_{col}"] = float(defaults[col])


def apply_preset(preset_name):
    vals = PRESETS[preset_name]
    for col in features:
        st.session_state[f"inp_{col}"] = float(vals.get(col, defaults[col]))


# =============================================================================
# HEADER & BANNER DISCLAIMER
# =============================================================================
st.markdown(
    f"""
    <div class="hero-header">
      <h1 class="hero-title">🧠 NeuroGrade XAI — Klasifikasi Grade Tumor Otak (HGG vs LGG)</h1>
      <p class="hero-sub">Dashboard prediksi berbasis fitur volumetrik segmentasi MRI BraTS 2020 dengan Explainable AI (XAI) &amp; eksplorasi hubungan antar atribut.</p>
      <div class="pill-row">
        <span class="pill">Model: <strong>{model_name}</strong></span>
        <span class="pill">ROC-AUC Uji: <strong>{test_auc:.3f}</strong></span>
        <span class="pill">Akurasi Uji: <strong>89.3%</strong></span>
        <span class="pill">Dataset: <strong>369 Pasien (BraTS 2020)</strong></span>
        <span class="pill">Fitur Aktif: <strong>{len(features)} Atribut</strong></span>
      </div>
    </div>
    <div class="disclaimer-box">
      <strong>Catatan Penelitian:</strong> Aplikasi ini menggunakan model asli <code>model_grade_tumor.joblib</code> sebagai alat bantu penelitian dan edukasi berbasis dataset BraTS 2020, <strong>bukan alat diagnosis medis</strong>.
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 5 TAB UTAMA
# =============================================================================
tab_pred, tab_attr, tab_xai, tab_rel, tab_csv = st.tabs(
    [
        "📊 Prediksi & XAI Lokal",
        "📖 Penjelasan Atribut",
        "🔍 Diagram XAI Global",
        "🔗 Hubungan Antar Atribut",
        "📁 Prediksi Massal (CSV)",
    ]
)


# -----------------------------------------------------------------------------
# TAB 1: PREDIKSI & XAI LOKAL
# -----------------------------------------------------------------------------
with tab_pred:
    st.markdown("#### Simulasi & Prediksi Pasien")
    p_cols = st.columns(4)
    for idx, pname in enumerate(PRESETS.keys()):
        if p_cols[idx].button(pname, use_container_width=True, key=f"preset_btn_{idx}"):
            apply_preset(pname)
            st.rerun()

    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        # Kelompok 1: Volumetrik Tumor
        st.markdown("##### 1. Fitur Volumetrik Tumor (Pengaruh Tertinggi)")
        t_cols = st.columns(2)
        for i, m in enumerate([x for x in FEATURE_META if x["group"] == "tumor"]):
            if m["key"] in features:
                with t_cols[i % 2]:
                    st.number_input(
                        f"{m['name']} (`{m['key']}`, {m['unit']})",
                        min_value=float(m["min"]),
                        max_value=float(m["max"]),
                        step=float(m["step"]),
                        format="%.3f" if m["unit"] == "ml" else "%.0f",
                        help=m["desc"],
                        key=f"inp_{m['key']}",
                    )

        # Kelompok 2: Anatomi Otak
        st.markdown("##### 2. Anatomi & Dimensi Otak")
        b_cols = st.columns(2)
        for i, m in enumerate([x for x in FEATURE_META if x["group"] == "brain"]):
            if m["key"] in features:
                with b_cols[i % 2]:
                    st.number_input(
                        f"{m['name']} (`{m['key']}`, {m['unit']})",
                        min_value=float(m["min"]),
                        max_value=float(m["max"]),
                        step=float(m["step"]),
                        format="%.2f" if m["unit"] == "ml" else "%.0f",
                        help=m["desc"],
                        key=f"inp_{m['key']}",
                    )

        # Kelompok 3: Geometri MRI
        with st.expander("3. Koordinat Crop & Kualitas Masker MRI (Opsional / Pengaruh Minor)", expanded=False):
            g_cols = st.columns(2)
            for i, m in enumerate([x for x in FEATURE_META if x["group"] == "geo"]):
                if m["key"] in features:
                    with g_cols[i % 2]:
                        st.number_input(
                            f"{m['name']} (`{m['key']}`, {m['unit']})",
                            min_value=float(m["min"]),
                            max_value=float(m["max"]),
                            step=float(m["step"]),
                            format="%.0f",
                            help=m["desc"],
                            key=f"inp_{m['key']}",
                        )

    current_row = {col: float(st.session_state[f"inp_{col}"]) for col in features}
    pred_label, prob_hgg, prob_lgg = predict_single(current_row)
    local_contribs = compute_local_xai(current_row, prob_hgg)

    with col_right:
        is_hgg = pred_label == "HGG"
        card_cls = "pred-card-hgg" if is_hgg else "pred-card-lgg"
        accent = "#e11d48" if is_hgg else "#059669"
        full_grade = "High-Grade Glioma" if is_hgg else "Low-Grade Glioma"
        conf = max(prob_hgg, prob_lgg) * 100

        et_v = current_row.get("vol_ET_ml", 0.0)
        tc_v = max(0.001, current_row.get("vol_TC_ml", 1.0))
        wt_v = max(0.001, current_row.get("vol_WT_ml", 1.0))
        br_v = max(1.0, current_row.get("brain_ml", 1451.83))

        ratio_et_tc = min(100.0, (et_v / tc_v) * 100.0)
        ratio_et_wt = min(100.0, (et_v / wt_v) * 100.0)
        ratio_wt_br = min(100.0, (wt_v / br_v) * 100.0)

        if et_v <= 0.05:
            narasi = (
                f"Nilai <b>vol_ET_ml = {et_v:.2f} ml</b> (tanpa <i>enhancing tumor</i>). "
                "Pada BraTS 2020, 35,5% pasien LGG bernilai 0 ml sedangkan 0% HGG bernilai 0 ml."
            )
        elif is_hgg:
            narasi = (
                f"Volume <b>Enhancing Tumor ({et_v:.2f} ml)</b> melampaui median LGG (0,82 ml) "
                f"dengan rasio ET/TC <b>{ratio_et_tc:.1f}%</b>, mendorong kuat ke kelas <b>HGG</b>."
            )
        else:
            narasi = (
                f"Volume <b>Enhancing Tumor ({et_v:.2f} ml)</b> relatif kecil dibanding <b>Tumor Core ({tc_v:.2f} ml)</b> "
                f"(rasio ET/TC {ratio_et_tc:.1f}%), sehingga profil lebih mendekati <b>LGG</b>."
            )

        st.markdown(
            f"""
            <div class="{card_cls}">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                <div>
                  <div style="font-size:0.72rem;font-weight:700;color:#64748b;text-transform:uppercase;">Hasil Klasifikasi Model</div>
                  <div style="font-size:2rem;font-weight:800;color:{accent};line-height:1.15;margin-top:2px;">{pred_label}</div>
                  <div style="font-size:0.8rem;font-weight:600;color:#475569;">{full_grade}</div>
                </div>
                <div style="text-align:right;">
                  <div style="font-size:0.74rem;color:#64748b;">Keyakinan</div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:1.6rem;font-weight:800;color:#0f172a;">{conf:.1f}%</div>
                </div>
              </div>
              <div style="margin-top:0.9rem;">
                <div style="display:flex;justify-content:space-between;font-size:0.78rem;font-weight:600;color:#be123c;">
                  <span>HGG</span><span style="font-family:'JetBrains Mono',monospace;">{prob_hgg*100:.1f}%</span>
                </div>
                <div style="background:#f1f5f9;border-radius:999px;height:9px;overflow:hidden;margin:3px 0 8px 0;">
                  <div style="background:#e11d48;width:{prob_hgg*100:.1f}%;height:100%;"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.78rem;font-weight:600;color:#047857;">
                  <span>LGG</span><span style="font-family:'JetBrains Mono',monospace;">{prob_lgg*100:.1f}%</span>
                </div>
                <div style="background:#f1f5f9;border-radius:999px;height:9px;overflow:hidden;margin-top:3px;">
                  <div style="background:#059669;width:{prob_lgg*100:.1f}%;height:100%;"></div>
                </div>
              </div>
              <div class="stat-mini-grid" style="margin-top:0.95rem;">
                <div class="stat-mini">Rasio ET / TC<b>{ratio_et_tc:.1f}%</b></div>
                <div class="stat-mini">Rasio ET / WT<b>{ratio_et_wt:.1f}%</b></div>
                <div class="stat-mini">Beban Tumor<b>{ratio_wt_br:.1f}%</b></div>
              </div>
              <div style="margin-top:0.85rem;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:0.65rem 0.8rem;font-size:0.78rem;color:#334155;line-height:1.45;">
                {narasi}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Grafik XAI Lokal (Live dari model_grade_tumor.joblib)
        st.markdown("##### Penjelasan XAI Lokal (Pasien Ini)")
        st.caption(
            "Perubahan probabilitas HGG (ΔP) ketika tiap fitur dibandingkan terhadap median dataset. "
            "Merah (+) mendorong ke **HGG**, hijau (−) mendorong ke **LGG**."
        )
        top_local = sorted(local_contribs.items(), key=lambda x: abs(x[1]), reverse=True)[:7]
        top_local.reverse()
        fig_local = go.Figure(
            go.Bar(
                x=[v * 100 for _, v in top_local],
                y=[k for k, _ in top_local],
                orientation="h",
                marker_color=["#e11d48" if v >= 0 else "#059669" for _, v in top_local],
                text=[f"{v*100:+.1f}%" for _, v in top_local],
                textposition="outside",
            )
        )
        fig_local.update_layout(
            height=290,
            margin=dict(l=10, r=40, t=10, b=30),
            xaxis_title="Kontribusi terhadap Probabilitas HGG (%)",
            yaxis=dict(tickfont=dict(family="JetBrains Mono", size=11)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="#e2e8f0", zeroline=True, zerolinecolor="#94a3b8"),
        )
        st.plotly_chart(fig_local, use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 2: PENJELASAN ATRIBUT
# -----------------------------------------------------------------------------
with tab_attr:
    st.markdown("#### Kamus & Penjelasan 12 Atribut Aktif")
    f_col1, f_col2 = st.columns([2, 1.3])
    with f_col1:
        q_attr = st.text_input("Cari nama atribut atau kata kunci", placeholder="Contoh: vol_ET_ml, edema, slice, otak...")
    with f_col2:
        cat_attr = st.selectbox("Filter Kategori", ["Semua (12)", "Volumetrik Tumor", "Anatomi Otak", "Geometri MRI"])

    filtered_meta = []
    for m in FEATURE_META:
        if cat_attr != "Semua (12)" and m["group_label"] != cat_attr:
            continue
        if q_attr.strip():
            ql = q_attr.strip().lower()
            if ql not in m["key"].lower() and ql not in m["name"].lower() and ql not in m["desc"].lower():
                continue
        filtered_meta.append(m)

    if not filtered_meta:
        st.info("Tidak ada atribut yang cocok dengan pencarian Anda.")
    else:
        for i in range(0, len(filtered_meta), 3):
            row_items = filtered_meta[i : i + 3]
            cols = st.columns(3)
            for j, m in enumerate(row_items):
                badge_cls = f"badge-{m['group']}"
                hgg_lgg_html = ""
                if m["hgg_med"] is not None:
                    hgg_lgg_html = (
                        f"<div style='display:flex;justify-content:space-between;background:#f0f9ff;"
                        f"border-radius:8px;padding:5px 8px;margin-top:6px;font-size:0.74rem;'>"
                        f"<span style='color:#be123c;font-weight:600;'>Med HGG: <code>{m['hgg_med']}</code></span>"
                        f"<span style='color:#047857;font-weight:600;'>Med LGG: <code>{m['lgg_med']}</code></span>"
                        f"</div>"
                    )
                with cols[j]:
                    st.markdown(
                        f"""
                        <div class="attr-card">
                          <span class="{badge_cls}">{m['group_label']}</span>
                          <div style="font-weight:700;font-size:0.95rem;margin-top:6px;color:#0f172a;">{m['name']}</div>
                          <div style="margin:3px 0 8px 0;"><span class="mono-tag">{m['key']}</span> <span style="font-size:0.74rem;color:#64748b;">({m['unit']})</span></div>
                          <p style="font-size:0.79rem;color:#475569;line-height:1.45;margin-bottom:8px;">{m['desc']}</p>
                          <div class="stat-mini-grid">
                            <div class="stat-mini">Min<b>{m['min']}</b></div>
                            <div class="stat-mini">Median<b>{m['median']}</b></div>
                            <div class="stat-mini">Max<b>{m['max']}</b></div>
                          </div>
                          <div style="display:flex;justify-content:space-between;font-size:0.73rem;color:#64748b;margin-top:8px;">
                            <span>Perm. Imp: <b style="color:#0f172a;">{m['perm_imp']:+.4f}</b></span>
                            <span>Outlier IQR: <b style="color:#0f172a;">{m['outliers']}</b></span>
                          </div>
                          {hgg_lgg_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.markdown("##### Mengapa 12 Kolom Lainnya Dibuang saat Preprocessing?")
    d_cols = st.columns(4)
    dropped_info = [
        ("Cegah Shortcut Learning", "img_dtypes, seg_dtype", "Tipe data file NIfTI mencerminkan asal institusi, bukan sifat tumor (float32 hanya muncul di 34 HGG dan 0 LGG)."),
        ("Cegah Data Leakage", "ceiling_dice_WT/TC/ET", "Metrik kualitas evaluasi segmentasi, bukan fitur anatomis yang tersedia saat prediksi klinis."),
        ("Redundan dgn vol_ET_ml", "labels", "Daftar kode label segmentasi (label 4 absen pada 27 LGG) informasinya sudah diwakili penuh oleh vol_ET_ml = 0."),
        ("Identitas & Konstan", "pid, split, status, issues, zooms, shape", "ID pasien, pembagian data, catatan kosong (368/369 NaN), atau nilai seragam di semua pasien (240×240×155)."),
    ]
    for idx, (title, cols_txt, reason) in enumerate(dropped_info):
        with d_cols[idx]:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <p style="font-weight:700;font-size:0.82rem;color:#0f172a;margin:0 0 4px 0;">{title}</p>
                  <p style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#0369a1;margin:0 0 6px 0;">{cols_txt}</p>
                  <p style="font-size:0.76rem;color:#475569;margin:0;line-height:1.4;">{reason}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# -----------------------------------------------------------------------------
# TAB 3: DIAGRAM XAI GLOBAL
# -----------------------------------------------------------------------------
with tab_xai:
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown('<div class="kpi-card"><p class="kpi-label">Atribut Paling Berpengaruh</p><p class="kpi-val">vol_ET_ml</p><p class="kpi-sub" style="color:#e11d48;font-weight:600;">+0.3525 (±0.1000) drop AUC</p></div>', unsafe_allow_html=True)
    k2.markdown('<div class="kpi-card"><p class="kpi-label">Rasio Median ET (HGG vs LGG)</p><p class="kpi-val">23.7× Lipat</p><p class="kpi-sub">HGG <b>19.46 ml</b> vs LGG <b>0.82 ml</b></p></div>', unsafe_allow_html=True)
    k3.markdown('<div class="kpi-card"><p class="kpi-label">Pasien Tanpa Enhancing Tumor</p><p class="kpi-val">35.5% LGG</p><p class="kpi-sub" style="color:#059669;font-weight:600;">vs 0.0% pada HGG</p></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card"><p class="kpi-label">Performa Terbaik (RF Uji)</p><p class="kpi-val">{test_auc:.4f} AUC</p><p class="kpi-sub">Akurasi 89.3% • Bal. Acc 78.0%</p></div>', unsafe_allow_html=True)

    st.markdown("")
    x_left, x_right = st.columns([1.6, 1.0], gap="large")

    with x_left:
        st.markdown("##### Diagram XAI Global: Atribut Paling Berpengaruh")
        gini_map = get_model_gini_importances()
        mode_opts = ["Permutation Importance (Data Uji, n=56)"]
        if gini_map:
            mode_opts.append("Gini Feature Importance (Langsung dari Model .joblib)")
        xai_mode = st.radio("Metode XAI Global", mode_opts, horizontal=True)

        if "Permutation" in xai_mode:
            df_imp = pd.DataFrame(
                [{"Fitur": m["key"], "Importance": m["perm_imp"], "Std": m["perm_std"]} for m in FEATURE_META]
            ).sort_values("Importance", ascending=True)
            colors = [
                "#e11d48" if f == "vol_ET_ml" else ("#0284c7" if v > 0 else "#cbd5e1")
                for f, v in zip(df_imp["Fitur"], df_imp["Importance"])
            ]
            fig_xai = go.Figure(
                go.Bar(
                    x=df_imp["Importance"],
                    y=df_imp["Fitur"],
                    orientation="h",
                    marker_color=colors,
                    error_x=dict(type="data", array=df_imp["Std"], visible=True, color="#64748b", thickness=1.2),
                    text=[f"{v:+.4f}" for v in df_imp["Importance"]],
                    textposition="outside",
                )
            )
            fig_xai.update_layout(
                height=420,
                margin=dict(l=10, r=50, t=10, b=35),
                xaxis_title="Penurunan ROC-AUC saat Fitur Diacak (Mean ± Std)",
                yaxis=dict(tickfont=dict(family="JetBrains Mono", size=11)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#e2e8f0", zeroline=True, zerolinecolor="#94a3b8"),
            )
            st.plotly_chart(fig_xai, use_container_width=True)
            st.info(
                "**Interpretasi XAI:** `vol_ET_ml` mendominasi keputusan model — mengacak fitur ini menjatuhkan "
                "ROC-AUC sebesar **0,3525**, jauh di atas peringkat kedua (`brain_dy` = 0,0128). "
                "Ini konsisten secara klinis karena HGG merusak sawar darah-otak sehingga menyerap kontras (*enhancing*)."
            )
        else:
            df_gini = pd.DataFrame(
                [{"Fitur": k, "Importance": v} for k, v in gini_map.items()]
            ).sort_values("Importance", ascending=True)
            colors = ["#e11d48" if f == "vol_ET_ml" else "#0284c7" for f in df_gini["Fitur"]]
            fig_gini = go.Figure(
                go.Bar(
                    x=df_gini["Importance"],
                    y=df_gini["Fitur"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:.3f}" for v in df_gini["Importance"]],
                    textposition="outside",
                )
            )
            fig_gini.update_layout(
                height=420,
                margin=dict(l=10, r=45, t=10, b=35),
                xaxis_title="Mean Decrease in Impurity (Gini Importance)",
                yaxis=dict(tickfont=dict(family="JetBrains Mono", size=11)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#e2e8f0"),
            )
            st.plotly_chart(fig_gini, use_container_width=True)

    with x_right:
        st.markdown("##### Perbandingan Median HGG vs LGG")
        fig_med = go.Figure(
            data=[
                go.Bar(name="HGG (n=293)", x=["vol_WT_ml", "vol_TC_ml", "vol_ET_ml"], y=[91.13, 32.54, 19.46], marker_color="#e11d48"),
                go.Bar(name="LGG (n=76)", x=["vol_WT_ml", "vol_TC_ml", "vol_ET_ml"], y=[86.32, 44.59, 0.82], marker_color="#059669"),
            ]
        )
        fig_med.update_layout(
            barmode="group",
            height=250,
            margin=dict(l=10, r=10, t=25, b=25),
            yaxis_title="Median Volume (ml)",
            legend=dict(orientation="h", y=1.15),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor="#e2e8f0"),
        )
        st.plotly_chart(fig_med, use_container_width=True)

        st.markdown("##### Perbandingan 3 Algoritma (5-Fold CV)")
        df_algo = pd.DataFrame(
            [
                {"Algoritma": "Random Forest", "ROC-AUC CV": 0.9074, "F1-Macro": 0.8745, "Balanced Acc": 0.8539},
                {"Algoritma": "SVM (RBF)", "ROC-AUC CV": 0.8825, "F1-Macro": 0.7745, "Balanced Acc": 0.8146},
                {"Algoritma": "Logistic Regression", "ROC-AUC CV": 0.8642, "F1-Macro": 0.7846, "Balanced Acc": 0.7976},
            ]
        )
        st.dataframe(df_algo, use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# TAB 4: HUBUNGAN ANTAR ATRIBUT
# -----------------------------------------------------------------------------
with tab_rel:
    r_left, r_right = st.columns([1.0, 1.4], gap="large")

    with r_left:
        st.markdown("##### Hierarki Subregion Tumor (`ET ⊂ TC ⊂ WT`)")
        st.caption("Proporsi lingkaran di bawah otomatis mengikuti input pasien pada Tab Prediksi.")
        st.markdown(
            render_subregion_svg(
                current_row.get("vol_WT_ml", 90.74),
                current_row.get("vol_TC_ml", 33.81),
                current_row.get("vol_ET_ml", 15.09),
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style="font-size:0.8rem;color:#475569;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:0.8rem;">
              <b>Mengapa saling berkorelasi?</b><br/>
              • <b>ET</b> (Enhancing Tumor) berada di dalam <b>TC</b> (Tumor Core).<br/>
              • <b>TC</b> berada di dalam <b>WT</b> (Whole Tumor + edema).<br/>
              • Tidak ada pasangan fitur dengan <code>|r| &gt; 0.90</code> sehingga seluruh 12 fitur aman dipertahankan pada Random Forest.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r_right:
        st.markdown("##### Korelasi Utama Antar Atribut (Hasil EDA BraTS 2020)")
        rel_filter = st.radio("Filter Hubungan", ["Semua", "Antar Fitur", "Ke Target Grade"], horizontal=True)
        vis_rels = [r for r in VERIFIED_RELATIONS if rel_filter == "Semua" or r["type"] == rel_filter]

        fig_corr = go.Figure(
            go.Bar(
                x=[r["r"] for r in vis_rels],
                y=[r["pair"] for r in vis_rels],
                orientation="h",
                marker_color=["#0284c7" if r["r"] >= 0 else "#e11d48" for r in vis_rels],
                text=[f"r = {r['r']:+.2f}" for r in vis_rels],
                textposition="outside",
            )
        )
        fig_corr.update_layout(
            height=245,
            margin=dict(l=10, r=55, t=10, b=30),
            xaxis=dict(range=[-0.5, 1.0], title="Koefisien Korelasi Pearson (r)", gridcolor="#e2e8f0", zeroline=True, zerolinecolor="#94a3b8"),
            yaxis=dict(autorange="reversed", tickfont=dict(family="JetBrains Mono", size=11)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        selected_pair = st.selectbox("Pilih pasangan untuk membaca penjelasan klinis/teknis:", [r["pair"] for r in vis_rels])
        sel_obj = next(r for r in vis_rels if r["pair"] == selected_pair)
        st.info(f"**{sel_obj['pair']} (r = {sel_obj['r']:+.2f} — {sel_obj['strength']}):** {sel_obj['desc']}")

    # Kurva Sensitivitas Interaktif (Langsung menggunakan model_grade_tumor.joblib!)
    st.markdown("---")
    st.markdown("##### Kurva Respons Model Asli: Interaksi `vol_ET_ml` & `vol_TC_ml` terhadap Probabilitas HGG")
    tc_sim = st.slider("Geser Volume Tumor Core (`vol_TC_ml`, ml) untuk melihat pergeseran kurva:", 1.0, 150.0, 34.0, 1.0)
    et_grid = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0]
    hgg_idx, _ = get_class_indices()
    sim_rows = []
    for et_val in et_grid:
        r = {k: float(defaults[k]) for k in features}
        if "vol_TC_ml" in r:
            r["vol_TC_ml"] = tc_sim
        if "vol_WT_ml" in r:
            r["vol_WT_ml"] = max(tc_sim + 20.0, float(defaults.get("vol_WT_ml", 90.74)))
        if "vol_ET_ml" in r:
            r["vol_ET_ml"] = et_val
        sim_rows.append(r)
    sim_probs = model.predict_proba(pd.DataFrame(sim_rows, columns=features))[:, hgg_idx] * 100.0

    fig_sens = go.Figure()
    fig_sens.add_trace(
        go.Scatter(
            x=et_grid,
            y=sim_probs,
            mode="lines+markers",
            name="Probabilitas HGG (%)",
            line=dict(color="#e11d48", width=3),
            fill="tozeroy",
            fillcolor="rgba(225, 29, 72, 0.10)",
        )
    )
    fig_sens.add_hline(y=50, line_dash="dash", line_color="#64748b", annotation_text="Ambang Keputusan 50%")
    fig_sens.update_layout(
        height=300,
        margin=dict(l=10, r=20, t=20, b=35),
        xaxis_title="Volume Enhancing Tumor (vol_ET_ml, ml)",
        yaxis_title="Probabilitas HGG (%)",
        yaxis=dict(range=[0, 105], gridcolor="#e2e8f0"),
        xaxis=dict(gridcolor="#f1f5f9"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_sens, use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 5: PREDIKSI MASSAL (CSV)
# -----------------------------------------------------------------------------
with tab_csv:
    st.markdown("#### Prediksi Massal dari File CSV")
    c_up, c_sample = st.columns([2.2, 1.0])
    with c_up:
        uploaded = st.file_uploader("Unggah CSV dengan 12 kolom fitur yang sama seperti data latih", type="csv")
    with c_sample:
        st.write("")
        st.write("")
        use_sample = st.button("Gunakan Contoh 6 Pasien BraTS", use_container_width=True)

    df_in = None
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
    elif use_sample:
        df_in = pd.read_csv(io.StringIO(SAMPLE_CSV))

    if df_in is not None:
        missing = [c for c in features if c not in df_in.columns]
        if missing:
            st.error(f"Kolom fitur berikut tidak ditemukan di CSV: {missing}")
        else:
            out = df_in.copy()
            out["prediksi_grade"] = model.predict(df_in[features])
            proba = model.predict_proba(df_in[features])
            for i, cls in enumerate(model.classes_):
                out[f"prob_{cls}"] = np.round(proba[:, i], 4)

            total_n = len(out)
            hgg_n = int((out["prediksi_grade"] == "HGG").sum())
            lgg_n = total_n - hgg_n

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Pasien", total_n)
            m2.metric("Terprediksi HGG", f"{hgg_n} ({hgg_n/total_n*100:.1f}%)")
            m3.metric("Terprediksi LGG", f"{lgg_n} ({lgg_n/total_n*100:.1f}%)")

            st.dataframe(out, use_container_width=True)
            st.download_button(
                "Unduh hasil_prediksi.csv",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi.csv",
                mime="text/csv",
                type="primary",
            )
