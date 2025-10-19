from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "service": "privacy-guard"}

class MaskRequest(BaseModel):
    text: str

@app.post("/mask")
def mask(req: MaskRequest):
    # stub: pretend to mask names by replacing 'John' with <NAME_1>
    masked = req.text.replace("John", "<NAME_1>")
    return {"text": masked, "mask_map": [{"id":"NAME_1","type":"PERSON"}]}
