from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from datetime import datetime

class TopFeature(BaseModel):
    feature: str
    shap_value: float

class ClientInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float
    service_bundle: Optional[float] = None
    high_value_customer: Optional[int] = None
    tenure_group: Optional[str] = None

class PredictionResponse(BaseModel):
    churn_probability: float
    prediction: str
    threshold_used: float
    risk_level: str
    timestamp: datetime

class ExplanationResponse(BaseModel):
    churn_probability: float
    top_features: List[TopFeature]          # ← FIX ici
    recommendation: str
    force_plot_html: Optional[str] = None

class BatchPredictionResponse(BaseModel):
    predictions: List[dict]          # une ligne par client
    total_clients: int
    churn_count: int
    churn_rate: float
    file_name: str
    timestamp: datetime