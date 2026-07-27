from __future__ import annotations

import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app.action_agent import CampaignActionAgent
from app.agents import CAMPAIGNS_AGENT, COMPLIANCE_AGENT, MARKA_AGENT, NO_INFO, RAGAgent
from app.config import CHAT_MODEL, require_google_api_key
from app.schemas import HelpDeskResponse, RoutingDecision

logger = logging.getLogger(__name__)

AGENTS_BY_KEY: dict[str, RAGAgent] = {
    "marca": MARKA_AGENT,
    "campanas": CAMPAIGNS_AGENT,
    "cumplimiento": COMPLIANCE_AGENT,
}

CLASSIFIER_PROMPT = ChatPromptTemplate.from_template(
    """Clasifica la siguiente consulta de un usuario de Marketing de Patito S.A.

Agentes de lectura disponibles (puedes elegir varios si la consulta es mixta):
- "marca": identidad de marca, logotipo, colores, tipografías, tono de voz, plantillas.
- "campanas": tipos de campaña, canales, proceso de campaña, KPIs, reportes de cierre.
- "cumplimiento": claims publicitarios, consentimiento de marketing, uso de datos,
  influencers/contenido pagado.

Además determina si el usuario está pidiendo REGISTRAR/CREAR una solicitud de
campaña concreta (is_registration_request=true), en vez de solo pedir información.

Si la consulta no encaja en ningún agente, deja "agents" como lista vacía.

Consulta del usuario:
{question}
"""
)


class MarketingOrchestrator:
    """
    Clasifica la intención con Gemini (salida estructurada) y enruta a los
    agentes de lectura correspondientes o al agente de acción.

    Si la llamada de clasificación falla (por ejemplo, error de red o cuota
    de la API de Gemini), se aplica un enrutador de respaldo basado en
    palabras clave, para no dejar el servicio completamente caído.
    """

    action_agent = CampaignActionAgent()

    def _classifier(self):
        llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0, google_api_key=require_google_api_key())
        return CLASSIFIER_PROMPT | llm.with_structured_output(RoutingDecision)

    def classify(self, question: str) -> RoutingDecision:
        try:
            return self._classifier().invoke({"question": question})
        except Exception:
            logger.warning(
                "Fallback a enrutamiento por palabras clave: la clasificacion con Gemini fallo.",
                exc_info=True,
            )
            return self._fallback_route(question)

    def _fallback_route(self, question: str) -> RoutingDecision:
        text = question.lower()
        agents: list[str] = []
        if any(word in text for word in ("logo", "logotipo", "marca", "paleta", "color", "tono", "tipograf", "plantilla")):
            agents.append("marca")
        if any(word in text for word in ("campaña", "campana", "kpi", "cpl", "ctr", "roas", "lead", "canal", "presupuesto", "conversión", "conversion")):
            agents.append("campanas")
        if any(word in text for word in ("consentimiento", "email", "correo", "datos", "claim", "publicidad", "promoción", "promocion", "influencer", "baja")):
            agents.append("cumplimiento")
        is_registration = any(word in text for word in ("registrar", "registra", "registro", "crear solicitud"))
        return RoutingDecision(agents=agents, is_registration_request=is_registration, reasoning="fallback por palabras clave")

    def answer(self, question: str) -> HelpDeskResponse:
        decision = self.classify(question)

        if decision.is_registration_request:
            return HelpDeskResponse(
                answer=(
                    "El Agente de Acción y Registro puede procesar la solicitud. Usa POST /campaigns/register; "
                    "validará los campos obligatorios y requerirá confirm=true antes de escribir el registro."
                ),
                agents=[self.action_agent.name],
                sources=[],
            )

        agents = [AGENTS_BY_KEY[key] for key in decision.agents if key in AGENTS_BY_KEY]
        if not agents:
            return HelpDeskResponse(
                answer=NO_INFO,
                agents=[],
                sources=[],
                warnings=["Consulta fuera de las bases documentales disponibles."],
            )

        partials = [agent.answer(question) for agent in agents]
        answer = "\n\n".join(f"{item.agent}:\n{item.answer}" for item in partials)
        sources = [source for item in partials for source in item.sources]
        warnings = []
        if any(NO_INFO in item.answer for item in partials):
            warnings.append("Uno o más agentes no encontraron evidencia suficiente.")
        return HelpDeskResponse(
            answer=answer,
            agents=[item.agent for item in partials],
            sources=sources,
            warnings=warnings,
        )