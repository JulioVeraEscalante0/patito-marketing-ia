from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.action_agent import CampaignActionAgent
from app.config import CHAT_MODEL, EMBEDDING_MODEL
from app.orchestrator import MarketingOrchestrator
from app.schemas import CampaignRegistrationRequest, CampaignRegistrationResponse, HelpDeskResponse, QuestionRequest

app = FastAPI(title="Mesa de Ayuda IA - Marketing Patito S.A.", version="1.0.0")
orchestrator = MarketingOrchestrator()
action_agent = CampaignActionAgent()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "chat_model": CHAT_MODEL, "embedding_model": EMBEDDING_MODEL}


@app.post("/ask", response_model=HelpDeskResponse)
def ask(request: QuestionRequest) -> HelpDeskResponse:
    try:
        return orchestrator.answer(request.question)
    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="No fue posible consultar Gemini o el vector store.") from exc


@app.post("/campaigns/register", response_model=CampaignRegistrationResponse)
def register_campaign(request: CampaignRegistrationRequest) -> CampaignRegistrationResponse:
    return action_agent.process(request)

