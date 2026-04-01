from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import Response
from .models import ClientInput, PredictionResponse, ExplanationResponse, TopFeature, BatchPredictionResponse
from .dependencies import model, preprocessor, threshold, explainer
import pandas as pd
import traceback
import io

router = APIRouter(prefix="/api", tags=["churn"])

# ====================== COLONNES EXACTES (très important) ======================
EXPECTED_COLUMNS = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
    'MonthlyCharges', 'TotalCharges', 'service_bundle', 'high_value_customer',
    'tenure_group'
]

CAT_COLS = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod', 'tenure_group'
]

# ====================== ROUTES ======================

@router.post("/predict", response_model=PredictionResponse)
async def predict_churn(client: ClientInput):
    try:
        data = pd.DataFrame([client.model_dump()])
        data = data[EXPECTED_COLUMNS]
        for col in CAT_COLS:
            data[col] = data[col].astype(str).replace('nan', None)

        X_processed = preprocessor.transform(data)
        proba = model.predict_proba(X_processed)[:, 1][0]

        prediction = "Churn" if proba >= threshold else "No Churn"
        risk = "Élevé" if proba >= 0.8 else "Moyen" if proba >= threshold else "Faible"

        return PredictionResponse(
            churn_probability=round(float(proba), 4),
            prediction=prediction,
            threshold_used=round(float(threshold), 4),
            risk_level=risk,
            timestamp=pd.Timestamp.now()
        )
    except Exception as e:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/explain", response_model=ExplanationResponse)
async def explain_churn(client: ClientInput):
    try:
        data = pd.DataFrame([client.model_dump()])
        data = data[EXPECTED_COLUMNS]
        for col in CAT_COLS:
            data[col] = data[col].astype(str).replace('nan', None)

        X_processed = preprocessor.transform(data)
        proba = model.predict_proba(X_processed)[:, 1][0]

        shap_values = explainer.shap_values(X_processed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        try:
            feature_names = preprocessor.get_feature_names_out()
        except AttributeError:
            feature_names = [f"feature_{i}" for i in range(X_processed.shape[1])]
        shap_impact = dict(zip(feature_names, shap_values[0]))
        top_features_list = sorted(shap_impact.items(), key=lambda x: abs(x[1]), reverse=True)[:8]

        top_features = [TopFeature(feature=f, shap_value=round(float(v), 4)) for f, v in top_features_list]

        recommendation = (
            "🚨 Offrir réduction 20% + appel urgent" if proba >= 0.75 else
            "⚠️ Envoyer offre fidélité WhatsApp" if proba >= threshold else
            "✅ Client stable - pas d'action"
        )

        return ExplanationResponse(
            churn_probability=round(float(proba), 4),
            top_features=top_features,
            recommendation=recommendation
        )
    except Exception as e:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(file: UploadFile = File(...)):
    """Upload CSV ou Excel → prédiction en masse"""
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Nom de fichier manquant")

        contents = await file.read()

        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(contents))
        elif file.filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail="Format supporté : .csv, .xls, .xlsx")

        # Validation colonnes
        missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
        if missing:
            raise HTTPException(status_code=400, detail=f"Colonnes manquantes : {missing}")

        data = df[EXPECTED_COLUMNS].copy()
        for col in CAT_COLS:
            data[col] = data[col].astype(str).replace('nan', None)

        X_processed = preprocessor.transform(data)
        probas = model.predict_proba(X_processed)[:, 1]

        df['churn_probability'] = [round(float(p), 4) for p in probas]
        df['prediction'] = ["Churn" if p >= threshold else "No Churn" for p in probas]
        df['risk_level'] = [
            "Élevé" if p >= 0.8 else "Moyen" if p >= threshold else "Faible" for p in probas
        ]

        churn_count = (df['prediction'] == "Churn").sum()
        churn_rate = round(churn_count / len(df) * 100, 2)

        return {
            "predictions": df.to_dict(orient="records"),
            "total_clients": len(df),
            "churn_count": int(churn_count),
            "churn_rate": churn_rate,
            "file_name": file.filename,
            "timestamp": pd.Timestamp.now().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/download_template")
async def download_template():
    """Bouton unique pour télécharger le template CSV"""
    try:
        template_df = pd.DataFrame(columns=EXPECTED_COLUMNS)

        examples = pd.DataFrame([
            {
                'gender': 'Male', 'SeniorCitizen': 1, 'Partner': 'No', 'Dependents': 'No',
                'tenure': 3, 'PhoneService': 'Yes', 'MultipleLines': 'Yes',
                'InternetService': 'Fiber optic', 'OnlineSecurity': 'No',
                'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': 'No',
                'StreamingTV': 'Yes', 'StreamingMovies': 'Yes', 'Contract': 'Month-to-month',
                'PaperlessBilling': 'Yes', 'PaymentMethod': 'Electronic check',
                'MonthlyCharges': 94.85, 'TotalCharges': 284.55,
                'service_bundle': 5.8, 'high_value_customer': 0,
                'tenure_group': '0-6 months'
            },
            {
                'gender': 'Female', 'SeniorCitizen': 0, 'Partner': 'Yes', 'Dependents': 'Yes',
                'tenure': 60, 'PhoneService': 'Yes', 'MultipleLines': 'No',
                'InternetService': 'DSL', 'OnlineSecurity': 'Yes',
                'OnlineBackup': 'Yes', 'DeviceProtection': 'Yes', 'TechSupport': 'Yes',
                'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': 'Two year',
                'PaperlessBilling': 'No', 'PaymentMethod': 'Bank transfer (automatic)',
                'MonthlyCharges': 55.3, 'TotalCharges': 3318.0,
                'service_bundle': 1.2, 'high_value_customer': 1,
                'tenure_group': '48+ months'
            }
        ])

        template_df = pd.concat([template_df, examples], ignore_index=True)

        csv_buffer = io.StringIO()
        template_df.to_csv(csv_buffer, index=False)

        return Response(
            content=csv_buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=template_clients_smartchurn.csv"}
        )
    except Exception as e:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))