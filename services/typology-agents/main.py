from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "service": "typology-agents"}

class AnalyzeRequest(BaseModel):
    text: str
    labels: List[str] = []

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    # stub: two example signals
    return {
        "signals":[
            {"name":"geo_ip_mismatch","value":True,"confidence":0.68,"evidence":["IP: RU vs KYC: UK"]},
            {"name":"velocity_spike","value":3.1,"confidence":0.57,"evidence":["3 tx in 2 min"]}
        ]
    }
