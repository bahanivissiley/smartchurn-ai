from pathlib import Path
import joblib
import shap
import pandas as pd

# Chemins ROBUSTES (fonctionne peu importe d'où tu lances uvicorn)
BASE_DIR = Path(__file__).resolve().parent.parent  # → racine du projet
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "lgbm_best_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessing_pipeline.pkl"
THRESHOLD_PATH = MODELS_DIR / "best_threshold.pkl"
BUSINESS_PARAMS_PATH = MODELS_DIR / "business_params.pkl"

# Chargement global (une seule fois au démarrage de l'API)
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)
threshold = joblib.load(THRESHOLD_PATH)
business_params = joblib.load(BUSINESS_PARAMS_PATH)

explainer = shap.TreeExplainer(model)

print("✅ Tous les modèles et artefacts chargés avec succès depuis :", MODELS_DIR)
print(f"   • Modèle          : {MODEL_PATH.name}")
print(f"   • Threshold       : {threshold}")
print(f"   • Preprocessor    : {PREPROCESSOR_PATH.name}")