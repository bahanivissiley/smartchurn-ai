import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt

st.set_page_config(page_title="SmartChurn AI", layout="wide", page_icon="🚀")
st.title("🚀 SmartChurn AI")
st.markdown("**Prédiction de churn client + Explicabilité SHAP** — Portfolio Thierry Bahani")

API_URL = "http://127.0.0.1:8000/api"

# ====================== SESSION STATE ======================
if "last_client" not in st.session_state:
    st.session_state.last_client = None
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# ====================== MAPPING FRANÇAIS (noms lisibles) ======================
FEATURE_MAPPING = {
    'Contract': 'Type de contrat',
    'tenure': 'Ancienneté (mois)',
    'MonthlyCharges': 'Facture mensuelle (€)',
    'InternetService': 'Service Internet',
    'OnlineSecurity': 'Sécurité en ligne',
    'TotalCharges': 'Facture totale (€)',
    'TechSupport': 'Support technique',
    'OnlineBackup': 'Sauvegarde en ligne',
    'DeviceProtection': 'Protection des appareils',
    'StreamingTV': 'Streaming TV',
    'StreamingMovies': 'Streaming films',
    'PaperlessBilling': 'Facturation sans papier',
    'PaymentMethod': 'Mode de paiement',
    'MultipleLines': 'Lignes multiples',
    'PhoneService': 'Service téléphone',
    'gender': 'Genre',
    'SeniorCitizen': 'Client senior',
    'Partner': 'A un partenaire',
    'Dependents': 'Personnes à charge',
    'service_bundle': 'Bundle de services',
    'high_value_customer': 'Client haut de gamme',
    'tenure_group': 'Groupe d’ancienneté'
}

# ====================== SIDEBAR ======================
st.sidebar.title("Navigation")
page = st.sidebar.radio("Choisis une fonctionnalité :", 
                        ["🔍 Prédiction Simple", 
                         "📊 Prédiction en Masse", 
                         "📈 Explication SHAP"])

# ====================== PAGE 1 : PRÉDICTION SIMPLE ======================
if page == "🔍 Prédiction Simple":
    st.subheader("Saisie d’un client")

    col1, col2 = st.columns(2)
    with col1:
        genre = st.selectbox("Genre", ["Homme", "Femme"])
        senior = st.selectbox("Client senior ?", ["Oui", "Non"])
        partner = st.selectbox("A un partenaire ?", ["Oui", "Non"])
        dependents = st.selectbox("A des personnes à charge ?", ["Oui", "Non"])
        anciennete = st.number_input("Ancienneté (mois)", min_value=0, value=12)
        contrat = st.selectbox("Type de contrat", ["Mois par mois", "1 an", "2 ans"])

    with col2:
        internet = st.selectbox("Service Internet", ["Fibre optique", "ADSL", "Aucun"])
        tech_support = st.selectbox("Support technique", ["Oui", "Non"])
        online_security = st.selectbox("Sécurité en ligne", ["Oui", "Non"])
        mensualite = st.number_input("Facture mensuelle (€)", min_value=0.0, value=89.95)
        total_facture = st.number_input("Facture totale (€)", min_value=0.0, value=1079.4)
        groupe_anciennete = st.selectbox("Groupe d’ancienneté", 
                                        ["0-6 mois", "6-12 mois", "12-24 mois", "24-48 mois", "48 mois et +"])

    if st.button("🔮 Prédire le risque de churn", type="primary", use_container_width=True):
        payload = {
            "gender": "Male" if genre == "Homme" else "Female",
            "SeniorCitizen": 1 if senior == "Oui" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": anciennete,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic" if internet == "Fibre optique" else "DSL" if internet == "ADSL" else "No",
            "OnlineSecurity": online_security,
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": tech_support,
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month" if contrat == "Mois par mois" else "One year" if contrat == "1 an" else "Two year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": mensualite,
            "TotalCharges": total_facture,
            "service_bundle": 4.5,
            "high_value_customer": 1 if mensualite > 80 else 0,
            "tenure_group": groupe_anciennete
        }

        with st.spinner("Analyse en cours..."):
            resp = requests.post(f"{API_URL}/predict", json=payload)
            if resp.status_code == 200:
                result = resp.json()
                st.session_state.last_client = payload
                st.session_state.last_prediction = result

                prob = result["churn_probability"]
                st.success(f"**Probabilité de churn : {prob:.1%}**")

                col_a, col_b, col_c = st.columns(3)
                with col_a: st.metric("Risque", result["risk_level"])
                with col_b: st.metric("Seuil", f"{result['threshold_used']:.3f}")
                with col_c: st.metric("Prédiction", result["prediction"])

                if st.button("📈 Voir l’explication SHAP détaillée", type="secondary", use_container_width=True):
                    st.switch_page("dashboard/app.py")
            else:
                st.error(f"Erreur API : {resp.text}")

# ====================== PAGE 2 : PRÉDICTION EN MASSE ======================
elif page == "📊 Prédiction en Masse":
    st.subheader("Prédiction sur plusieurs clients")
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("⬇️ Télécharger le template CSV"):
            resp = requests.get(f"{API_URL}/download_template")
            if resp.status_code == 200:
                st.download_button("📥 Télécharger template", resp.content, "template_clients_smartchurn.csv", "text/csv")

    uploaded = st.file_uploader("Uploader votre fichier CSV ou Excel", type=["csv", "xls", "xlsx"])
    if uploaded and st.button("🚀 Lancer l’analyse complète"):
        with st.spinner("Traitement des clients..."):
            resp = requests.post(f"{API_URL}/predict_batch", files={"file": uploaded.getvalue()})
            if resp.status_code == 200:
                data = resp.json()
                df = pd.DataFrame(data["predictions"])
                st.success(f"✅ {data['total_clients']} clients analysés – Taux de churn : **{data['churn_rate']}%**")
                st.dataframe(df, use_container_width=True)
                st.download_button("⬇️ Télécharger les résultats", df.to_csv(index=False), "resultats_churn.csv", "text/csv")
            else:
                st.error(resp.text)

# ====================== PAGE 3 : EXPLICATION SHAP ======================
elif page == "📈 Explication SHAP":
    st.subheader("Explication détaillée SHAP")

    if st.session_state.last_client is None:
        st.warning("⚠️ Aucune prédiction récente. Retourne sur **Prédiction Simple**.")
    else:
        st.success("✅ Dernier client analysé")
        
        if st.button("📡 Obtenir l’explication SHAP", type="primary", use_container_width=True):
            with st.spinner("Calcul des facteurs d’influence..."):
                resp = requests.post(f"{API_URL}/explain", json=st.session_state.last_client)
                
                if resp.status_code == 200:
                    result = resp.json()

                    st.markdown("### 💼 Recommandation business")
                    st.info(result["recommendation"])
                    st.metric("Probabilité de churn", f"{result['churn_probability']:.1%}")

                    # === Graphique SHAP avec noms français ===
                    st.subheader("Top 8 facteurs qui influencent le churn")
                    df_shap = pd.DataFrame(result["top_features"])
                    df_shap["Facteur"] = df_shap["feature"].map(FEATURE_MAPPING).fillna(df_shap["feature"])
                    df_shap = df_shap.rename(columns={"shap_value": "Impact"})

                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = ["#ff4d4d" if x > 0 else "#4dabf7" for x in df_shap["Impact"]]
                    ax.barh(df_shap["Facteur"], df_shap["Impact"], color=colors)
                    ax.set_xlabel("Impact sur la probabilité de churn")
                    ax.invert_yaxis()
                    plt.tight_layout()
                    st.pyplot(fig)

                    st.dataframe(df_shap[["Facteur", "Impact"]].style.format({"Impact": "{:+.4f}"}), use_container_width=True)
                    st.caption("🔴 Positif = augmente le risque | 🔵 Négatif = diminue le risque")

                else:
                    st.error(f"Erreur : {resp.text}")

st.caption("SmartChurn AI - Développé par Thierry Bahani - Mars 2026")