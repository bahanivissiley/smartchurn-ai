import streamlit as st
import pandas as pd
import requests
import os

st.set_page_config(page_title="SmartChurn AI", layout="wide")
st.title("🚀 SmartChurn AI")
st.markdown("**Prédiction de churn client + Explicabilité SHAP** — Portfolio Thierry Bahani")

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/api")

# ====================== SESSION STATE ======================
if "last_client" not in st.session_state:
    st.session_state.last_client = None
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "page" not in st.session_state:
    st.session_state.page = "🔍 Prédiction Simple"

# ====================== SIDEBAR ======================
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Choisis une fonctionnalité :",
    ["🔍 Prédiction Simple", "📊 Prédiction en Masse", "📈 Explication SHAP"],
    key="page"
)

# ====================== MAPPINGS ======================
TENURE_GROUP_MAP = {
    "0-6 mois": "0-6 months",
    "6-12 mois": "6-12 months",
    "12-24 mois": "12-24 months",
    "24-48 mois": "24-48 months",
    "48 mois et +": "48+ months",
}

# ====================== PAGE 1 : PRÉDICTION SIMPLE ======================
if page == "🔍 Prédiction Simple":
    st.subheader("Saisie d'un nouveau client")

    col1, col2 = st.columns(2)
    with col1:
        genre = st.selectbox("Genre", ["Homme", "Femme"])
        senior = st.selectbox("Client senior ?", ["Oui", "Non"])
        partner = st.selectbox("A un partenaire ?", ["Oui", "Non"])
        dependents = st.selectbox("A des personnes à charge ?", ["Oui", "Non"])
        anciennete = st.number_input("Ancienneté (mois)", min_value=0, value=12)
        type_contrat = st.selectbox("Type de contrat", ["Mois par mois", "1 an", "2 ans"])

    with col2:
        internet = st.selectbox("Service Internet", ["Fibre optique", "ADSL", "Aucun"])
        tech_support = st.selectbox("Support technique", ["Oui", "Non"])
        online_security = st.selectbox("Sécurité en ligne", ["Oui", "Non"])
        mensualite = st.number_input("Facture mensuelle (€)", min_value=0.0, value=89.95)
        total_facture = st.number_input("Facture totale (€)", min_value=0.0, value=1079.4)
        groupe_anciennete = st.selectbox("Groupe d'ancienneté",
                                        list(TENURE_GROUP_MAP.keys()))

    # Calcul dynamique de service_bundle
    services_yes = sum([
        1,                                          # PhoneService toujours Yes
        1 if online_security == "Oui" else 0,
        1 if tech_support == "Oui" else 0,
        1 if internet != "Aucun" else 0,
    ])
    service_bundle = round(float(services_yes) * mensualite / max(mensualite, 1), 2) if mensualite > 0 else float(services_yes)

    if st.button("🔮 Prédire le risque de churn", type="primary", use_container_width=True):
        payload = {
            "gender": "Male" if genre == "Homme" else "Female",
            "SeniorCitizen": 1 if senior == "Oui" else 0,
            "Partner": "Yes" if partner == "Oui" else "No",
            "Dependents": "Yes" if dependents == "Oui" else "No",
            "tenure": anciennete,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic" if internet == "Fibre optique" else "DSL" if internet == "ADSL" else "No",
            "OnlineSecurity": "Yes" if online_security == "Oui" else "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "Yes" if tech_support == "Oui" else "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month" if type_contrat == "Mois par mois" else "One year" if type_contrat == "1 an" else "Two year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": mensualite,
            "TotalCharges": total_facture,
            "service_bundle": service_bundle,
            "high_value_customer": 1 if mensualite > 80 else 0,
            "tenure_group": TENURE_GROUP_MAP[groupe_anciennete],
        }

        with st.spinner("Analyse en cours..."):
            resp = requests.post(f"{API_URL}/predict", json=payload)

            if resp.status_code == 200:
                result = resp.json()
                st.session_state.last_client = payload
                st.session_state.last_prediction = result

                prob = result["churn_probability"]
                st.success(f"**Probabilité de départ : {prob:.1%}**")

                if prob >= 0.8:
                    st.error("🚨 RISQUE ÉLEVÉ – Action recommandée")
                elif prob >= result["threshold_used"]:
                    st.warning("⚠️ Risque Moyen")
                else:
                    st.info("✅ Risque Faible")

                st.json(result)

                if st.button("📈 Voir l'explication détaillée SHAP", type="secondary", use_container_width=True):
                    st.session_state.page = "📈 Explication SHAP"
                    st.rerun()
            else:
                st.error(f"Erreur : {resp.text}")

# ====================== PAGE 2 : PRÉDICTION EN MASSE ======================
elif page == "📊 Prédiction en Masse":
    st.subheader("Prédiction sur plusieurs clients (CSV ou Excel)")

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("⬇️ Télécharger le modèle de fichier"):
            resp = requests.get(f"{API_URL}/download_template")
            if resp.status_code == 200:
                st.download_button("📥 Télécharger template_clients_smartchurn.csv",
                                 resp.content, "template_clients_smartchurn.csv", "text/csv")

    uploaded_file = st.file_uploader("Uploader votre fichier", type=["csv", "xls", "xlsx"])

    if uploaded_file and st.button("🚀 Lancer l'analyse complète"):
        with st.spinner("Traitement des clients..."):
            file_bytes = uploaded_file.getvalue()
            files = {"file": (uploaded_file.name, file_bytes, uploaded_file.type)}
            resp = requests.post(f"{API_URL}/predict_batch", files=files)

            if resp.status_code == 200:
                data = resp.json()
                df = pd.DataFrame(data["predictions"])
                st.success(f"✅ {data['total_clients']} clients analysés – Taux de churn détecté : **{data['churn_rate']}%**")
                st.dataframe(df, use_container_width=True)
                st.download_button("⬇️ Télécharger les résultats complets",
                                 df.to_csv(index=False), "resultats_churn.csv", "text/csv")
            else:
                st.error(f"Erreur : {resp.text}")

# ====================== PAGE 3 : EXPLICATION SHAP ======================
elif page == "📈 Explication SHAP":
    st.subheader("Explication détaillée du risque de churn")

    if st.session_state.last_client is None:
        st.warning("⚠️ Aucune prédiction récente. Retourne sur **Prédiction Simple** pour analyser un client.")
        if st.button("🔙 Aller à la prédiction simple"):
            st.session_state.page = "🔍 Prédiction Simple"
            st.rerun()
    else:
        st.success("✅ Client chargé automatiquement depuis la dernière prédiction")

        # Affichage résumé du client
        st.write("**Client analysé :**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Ancienneté", f"{st.session_state.last_client['tenure']} mois")
        with col2:
            st.metric("Facture mensuelle", f"{st.session_state.last_client['MonthlyCharges']} €")
        with col3:
            st.metric("Type de contrat", st.session_state.last_client['Contract'])

        if st.button("📡 Obtenir l'explication SHAP", type="primary", use_container_width=True):
            with st.spinner("Calcul des facteurs d'influence..."):
                resp = requests.post(f"{API_URL}/explain", json=st.session_state.last_client)

                if resp.status_code == 200:
                    result = resp.json()

                    # Recommandation mise en avant
                    st.markdown(f"### Recommandation business")
                    st.info(result["recommendation"])

                    st.write(f"**Probabilité de churn : {result['churn_probability']:.1%}**")

                    # Tableau des features
                    st.subheader("🔑 Top 8 facteurs qui influencent le churn")
                    df_shap = pd.DataFrame(result["top_features"])
                    df_shap = df_shap.rename(columns={"feature": "Facteur", "shap_value": "Impact"})
                    st.dataframe(df_shap.style.format({"Impact": "{:+.4f}"}), use_container_width=True)

                else:
                    st.error(f"Erreur : {resp.text}")

st.caption("SmartChurn AI — Développé par Thierry Bahani • Mars 2026")
