import json

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

st.set_page_config(page_title="Prediksi Inhibitor InhA", page_icon="🧪")


@st.cache_resource
def load_models():
    clf = xgb.XGBClassifier()
    clf.load_model("xgb_clf.json")
    reg = xgb.XGBRegressor()
    reg.load_model("xgb_reg.json")
    with open("features.json") as f:
        feats = json.load(f)
    return clf, reg, feats


def calc_features(mol, feats):
    desc = {}
    for name, fn in Descriptors.descList:
        try:
            desc[name] = fn(mol)
        except Exception:
            desc[name] = np.nan
    X = pd.DataFrame([desc])[feats]
    return X.replace([np.inf, -np.inf], np.nan)


clf, reg, feats = load_models()

st.title("Prediksi Inhibitor InhA")
st.caption(
    "Prototype skrining kandidat obat tuberkulosis (Mycobacterium tuberculosis, enzim InhA). "
    "Model: XGBoost dengan seleksi fitur RF Importance (30 fitur). "
    "Klasifikasi: aktif jika pIC50 > 6. Regresi: prediksi nilai pIC50."
)

smiles = st.text_input("Masukkan SMILES", placeholder="contoh: CC(=O)Nc1ccc(O)cc1")

if st.button("Prediksi", type="primary"):
    smiles = smiles.strip()
    if not smiles:
        st.warning("Masukkan SMILES dulu.")
    else:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            st.error("SMILES tidak valid. Cek lagi penulisannya.")
        else:
            X = calc_features(mol, feats)
            pred = int(clf.predict(X)[0])
            proba = float(clf.predict_proba(X)[0, 1])
            pic50 = float(reg.predict(X)[0])

            col1, col2 = st.columns([1, 1])
            with col1:
                st.image(Draw.MolToImage(mol, size=(300, 300)))
            with col2:
                st.metric("Klasifikasi", "Aktif" if pred == 1 else "Tidak aktif")
                st.metric("Probabilitas aktif", f"{proba:.2f}")
                st.metric("Prediksi pIC50", f"{pic50:.2f}")

            if (pred == 1) != (pic50 > 6):
                st.info(
                    "Hasil klasifikasi dan regresi tidak searah (kelas vs. ambang pIC50 = 6). "
                    "Dua model dilatih terpisah, jadi molekul dekat ambang bisa begini."
                )

            if X.isna().any().any():
                st.warning("Ada deskriptor yang tidak bisa dihitung untuk molekul ini. Hasil kurang bisa dipercaya.")

st.divider()
st.caption(
    "Prototype untuk keperluan penelitian. Belum dilengkapi applicability domain, "
    "jadi prediksi untuk molekul yang jauh dari data training kurang reliabel."
)
