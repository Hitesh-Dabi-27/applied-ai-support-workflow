import traceback
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from pipeline import agent_answer, clean_and_triage, extract_lead, policy_answer

app = FastAPI(title="FDE Workflow API")


class AgentRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract-lead")
def api_extract_lead(text: str = Form(...)):
    try:
        return extract_lead(text)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/policy-ask")
def api_policy_ask(question: str = Form(...), policy_text: str = Form("")):
    try:
        return policy_answer(question)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/triage-csv")
async def api_triage_csv(
    file: UploadFile = File(...),
    text_col: str = Form("message"),
):
    try:
        raw_bytes = await file.read()
        triaged_csv_bytes = clean_and_triage(raw_bytes, text_col=text_col)
        csv_text = (
            triaged_csv_bytes.decode("utf-8")
            if isinstance(triaged_csv_bytes, bytes)
            else triaged_csv_bytes
        )
        return StreamingResponse(
            iter([csv_text]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=triaged_tickets.csv"},
        )
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/agent")
def run_agent(req: AgentRequest):
    try:
        return agent_answer(req.question)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc