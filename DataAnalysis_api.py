from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import frequent_transactions_analysis

app = FastAPI()

class AnalysisRequest(BaseModel):
    csv_path: str

@app.post("/analyze")
async def analyze_transactions(request: AnalysisRequest):
    try:
        # Call the analysis function from frequent_transactions_analysis.py
        result = frequent_transactions_analysis.analyze_frequent_transactions(csv_path=request.csv_path)
        return {"message": "Analysis completed successfully", "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # For local testing, you can use uvicorn
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
