from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "service": "crime-detection"}

class PredictRequest(BaseModel):
    text: str

@app.post("/predict-typologies")
def predict(req: PredictRequest):
    # stub: return two fake labels with scores
    return {
        "labels": [
            {"name":"structuring","score":0.72},
            {"name":"fraudulent_dispute","score":0.61}
        ],
        "explanations": ["keyword: split deposits", "pattern: chargeback timeline"]
    }
