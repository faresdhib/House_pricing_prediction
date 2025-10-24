import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Configuration de la page Streamlit
st.set_page_config(page_title="Machine Learning Trainer", layout="wide")

# Titre de l'application
st.title("📊 Machine Learning Trainer")

# Upload du fichier CSV
uploaded_file = st.file_uploader("📂 Importer un fichier CSV", type=["csv"])

if uploaded_file:
    # Lecture des données
    df = pd.read_csv(uploaded_file)
    st.write("### Aperçu des données :")
    st.dataframe(df.head())

    # Sélection de la colonne cible
    target_col = st.selectbox("🎯 Sélectionne la colonne cible", df.columns)

    if target_col:
        # Séparer les features et la cible
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Encodage des variables catégorielles si nécessaire
        X = pd.get_dummies(X, drop_first=True)

        # Traitement des valeurs manquantes : Imputation par la moyenne
        imputer = SimpleImputer(strategy='mean')
        X = imputer.fit_transform(X)

        # Séparation train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Standardisation des données
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Bouton pour entraîner le modèle
        if st.button("🚀 Entraîner les modèles"):
            # Modèle 1 : Régression Linéaire
            lin_reg = LinearRegression()
            lin_reg.fit(X_train_s, y_train)
            score_lr = lin_reg.score(X_test_s, y_test)

            # Modèle 2 : Random Forest
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_train_s, y_train)
            score_rf = rf.score(X_test_s, y_test)

            # Affichage des performances
            st.write("## 📈 Résultats des modèles")
            col1, col2 = st.columns(2)
            col1.metric("Régression Linéaire (R²)", f"{score_lr:.4f}")
            col2.metric("Random Forest (R²)", f"{score_rf:.4f}")

        # Affichage du heatmap des corrélations
        st.write("### 🔥 Heatmap des Corrélations")

        # Filtrer uniquement les colonnes numériques pour la corrélation
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        # Calculer la matrice de corrélation sur les colonnes numériques uniquement
        corr_matrix = df[numeric_cols].corr()

        # Affichage de la heatmap
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)
