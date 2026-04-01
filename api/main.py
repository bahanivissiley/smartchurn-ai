from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import router
import uvicorn

app = FastAPI(
    title="SmartChurn AI - API",
    description="Prédiction de churn client + explicabilité SHAP (portfolio Thierry Bahani)",
    version="1.0.0",
    docs_url="/docs"
)

# CORS pour Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

@app.get("/")
async def root():
    return {"message": "🚀 SmartChurn AI API est en ligne !", "docs": "/docs"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}

# Pour lancer : uvicorn api.main:app --reload --port 8000
if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)