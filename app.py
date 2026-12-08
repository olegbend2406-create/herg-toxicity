import streamlit as st
import joblib
import pandas as pd
from chem import prepare_smiles, lipinski_validation
from rdkit.Chem import Draw
from streamlit_ketcher import st_ketcher
import matplotlib.pyplot as plt
from features import DESCRIPTORS, build_features
from config import THRESHOLD

@st.cache_resource
def load_model():
    return joblib.load('models/herg_rf.joblib')
@st.cache_resource
def load_pca():
    return joblib.load('models/pca.joblib')
@st.cache_data
def load_table():
    return pd.read_csv('models/table_pca.csv')

model = load_model()
pca = load_pca()
table = load_table()

st.title("hERG toxicity app")
smiles_input = st.text_input("Enter SMILES (optional)")
smiles = st_ketcher(smiles_input)

if smiles:
    mol, error = prepare_smiles(smiles)
    if error:
        st.error(error)
    else:
        X = build_features(pd.Series([mol]))
        proba = model.predict_proba(X)[0, 1]
        img_u = Draw.MolToImage(mol)
        st.image(img_u, caption="Standardized structure used for prediction", width=350)
        if proba >= THRESHOLD:
            st.error(f"High hERG risk — {proba:.0%}")
        else:
            st.success(f"Low hERG risk — {proba:.0%}")
        st.success("The prediction based on standardized Threshold 0.45")
        props = lipinski_validation(mol)
        cols = st.columns(len(props))
        for col, p in zip(cols, props):
            text = f"{p['name']}: {p['value']} (≤ {p['limit']})"
            if p['ok']:
                col.success(text)
            else:
                col.error(text)

        point = pca.transform(X[DESCRIPTORS])
        fig, ax = plt.subplots(figsize=(6, 5))
        nontox = table[table['ACTIVITY'] == 0]
        tox = table[table['ACTIVITY'] == 1]

        ax.scatter(nontox['X'], nontox['Y'], s=3, alpha=0.15, label='Non-toxic')
        ax.scatter(tox['X'], tox['Y'], s=3, alpha=0.15, label='Toxic')
        ax.scatter(point[0, 0], point[0, 1],
                   s=250, marker='*', color='yellow',
                   edgecolor='black', linewidth=1,
                   label='Your molecule', zorder=5)
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_title('Chemical space (PCA, 72.5% variance explained)')
        ax.legend()

        st.pyplot(fig)