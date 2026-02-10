import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, r2_score

# Configuration de la page
st.set_page_config(page_title="EduPredict Pro", layout="wide")

# Style CSS pour un design professionnel
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    h1 { color: #1E3A8A; font-family: 'Segoe UI', sans-serif; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_data
def load_and_preprocess(file):
    df = pd.read_csv(file)
    
    # 1. Gestion des valeurs manquantes (Mode pour le texte) 
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    
    # 2. Encodage des variables 
    df_encoded = pd.get_dummies(df, drop_first=True)
    return df_encoded

def train_model(model_name, X_train, X_test, y_train, y_test):
    # Standardisation pour SVR 
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if model_name == 'Régression Linéaire':
        model = LinearRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    elif model_name == 'Random Forest':
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    elif model_name == 'Gradient Boosting':
        model = GradientBoostingRegressor(random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    elif model_name == 'SVR':
        model = SVR(kernel='rbf')
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
    
    return r2_score(y_test, preds), mean_absolute_error(y_test, preds)

# --- Interface ---
st.title("📊 EduPredict Pro : Analyse de Performance")
st.subheader("Automatisation du Machine Learning pour le dataset Student Performance")

uploaded_file = st.file_uploader("Chargez votre fichier CSV (StudentPerformance Factors.csv)", type="csv")

if uploaded_file:
    df = load_and_preprocess(uploaded_file)
    
    # Sidebar pour le choix du modèle
    st.sidebar.header("Configuration")
    selected_model = st.sidebar.selectbox(
        "Choisissez un modèle de régression",
        ['Régression Linéaire', 'Random Forest', 'Gradient Boosting', 'SVR']
    )
    
    # Préparation des données [cite: 998, 1000]
    X = df.drop('Exam_Score', axis=1)
    y = df['Exam_Score']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Affichage des KPIs
    r2, mae = train_model(selected_model, X_train, X_test, y_train, y_test)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Modèle Sélectionné", selected_model)
    col2.metric("Précision (R²)", f"{r2:.2f}")
    col3.metric("Erreur Moyenne (MAE)", f"{mae:.2f} pts")

    # Visualisations
    tab1, tab2 = st.tabs(["📈 Analyse de Corrélation", "🔍 Distributions"])
    
    with tab1:
        st.write("### Lien entre les variables et le Score Final")
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df.corr()[['Exam_Score']].sort_values(by='Exam_Score', ascending=False)
        sns.heatmap(corr, annot=True, cmap='RdYlGn', ax=ax)
        st.pyplot(fig)

    with tab2:
        st.write("### Distribution des scores")
        fig2, ax2 = plt.subplots()
        sns.histplot(df['Exam_Score'], kde=True, color='skyblue', ax=ax2)
        st.pyplot(fig2)
        
else:
    st.info("En attente du fichier CSV pour démarrer l'analyse.")