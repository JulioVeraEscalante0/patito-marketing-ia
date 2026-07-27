"""from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, description="Consulta en lenguaje natural.")


class Source(BaseModel):
    document: str
    chunk: int
    excerpt: str


class AgentAnswer(BaseModel):
    agent: str
    answer: str
    sources: list[Source] = []


class HelpDeskResponse(BaseModel):
    answer: str
    agents: list[str]
    sources: list[Source]
    warnings: list[str] = []


class CampaignData(BaseModel):
    name: str | None = None
    objective: Literal["awareness", "leads", "conversion"] | None = None
    channels: list[str] = []
    target_audience: str | None = None
    budget_usd: float | None = Field(default=None, gt=0)
    start_date: date | None = None
    end_date: date | None = None
    marketing_consent: bool | None = None

    @model_validator(mode="after")
    def dates_are_valid(self) -> "CampaignData":
        if self.start_date and self.end_date and self.end_date < self.start_date:
            raise ValueError("La fecha de fin no puede ser anterior a la fecha de inicio.")
        return self


class CampaignRegistrationRequest(CampaignData):
    confirm: bool = False


class CampaignRegistrationResponse(BaseModel):
    status: Literal["missing_data", "awaiting_confirmation", "registered"]
    message: str
    missing_fields: list[str] = []
    registration_id: str | None = None

"""
#====================================
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, description="Consulta en lenguaje natural.")


class Source(BaseModel):
    document: str
    chunk: int
    excerpt: str


class AgentAnswer(BaseModel):
    agent: str
    answer: str
    sources: list[Source] = []


class HelpDeskResponse(BaseModel):
    answer: str
    agents: list[str]
    sources: list[Source]
    warnings: list[str] = []


class CampaignData(BaseModel):
    name: str | None = None
    objective: Literal["awareness", "leads", "conversion"] | None = None
    channels: list[str] = []
    target_audience: str | None = None
    budget_usd: float | None = Field(default=None, gt=0)
    start_date: date | None = None
    end_date: date | None = None
    marketing_consent: bool | None = None

    @model_validator(mode="after")
    def dates_are_valid(self) -> "CampaignData":
        if self.start_date and self.end_date and self.end_date < self.start_date:
            raise ValueError("La fecha de fin no puede ser anterior a la fecha de inicio.")
        return self


class CampaignRegistrationRequest(CampaignData):
    confirm: bool = False


class CampaignRegistrationResponse(BaseModel):
    status: Literal["missing_data", "awaiting_confirmation", "registered"]
    message: str
    missing_fields: list[str] = []
    registration_id: str | None = None


class RoutingDecision(BaseModel):
    """Salida estructurada del clasificador de intención (Gemini) del orquestador."""

    agents: list[Literal["marca", "campanas", "cumplimiento"]] = Field(
        default_factory=list,
        description="Subconjunto de agentes de lectura relevantes para la consulta.",
    )
    is_registration_request: bool = Field(
        default=False,
        description="True si el usuario quiere registrar/crear una solicitud de campaña.",
    )
    reasoning: str = Field(default="", description="Justificación breve, para trazabilidad.")

