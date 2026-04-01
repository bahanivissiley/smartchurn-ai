# 🚀 SmartChurn AI

**Prédiction de churn client + Explicabilité SHAP**  
Projet Data Science / MLOps – Portfolio Thierry Bahani (Mars 2026)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-00A86B?logo=lightgbm&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-FF9900?logo=shap&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

---

### 🎯 Objectif du projet

Créer en **5 jours** un **MVP complet et professionnel** capable de :
- Prédire la probabilité de départ d’un client télécom
- Expliquer la prédiction grâce à **SHAP** (explicabilité)
- Fournir des **recommandations business actionnables**
- Être déployable en production (API + Dashboard interactif)

---

### ✨ Fonctionnalités

- **🔍 Prédiction Simple** : saisie manuelle d’un client
- **📊 Prédiction en Masse** : upload CSV ou Excel (batch)
- **📈 Explication SHAP** : top 8 facteurs + recommandation business
- **⬇️ Template CSV** : téléchargeable en 1 clic avec les bonnes colonnes
- **Interface Streamlit** moderne et intuitive
- **API FastAPI** documentée avec Swagger

---

### 🛠️ Stack Technique

| Couche          | Technologie              |
|-----------------|--------------------------|
| Langage         | Python 3.11              |
| Modèle          | LightGBM                 |
| Explicabilité   | SHAP                     |
| API             | FastAPI + Pydantic       |
| Dashboard       | Streamlit                |
| Préprocessing   | scikit-learn Pipeline    |
| Déploiement     | Docker (prêt)            |

---

### 🚀 Installation & Lancement

```bash
# 1. Cloner le repository
git clone https://github.com/bahanivissiley/smartchurn-ai.git
cd smartchurn-ai

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer l'API (Terminal 1)
uvicorn api.main:app --reload --port 8000

# 4. Lancer le Dashboard (Terminal 2)
streamlit run dashboard/app.py

