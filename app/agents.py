from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import CHAT_MODEL, require_google_api_key
from app.knowledge import KNOWLEDGE_BASES, KnowledgeBase, retrieve
from app.schemas import AgentAnswer, Source

NO_INFO = "No encontré información suficiente en la base documental proporcionada"


def _extract_text(content) -> str:
    """
    Los modelos Gemini 3.x (como gemini-3.6-flash) devuelven `content` como una
    lista de bloques (texto, razonamiento interno, firmas de pensamiento) en vez
    de un string simple. Aquí nos quedamos solo con los bloques de tipo "text"
    y descartamos metadata interna (extras/signature, bloques "thinking", etc.)
    que no está pensada para mostrarse al usuario.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content)


@dataclass
class RAGAgent:
    name: str
    description: str
    base: KnowledgeBase

    def _llm(self) -> ChatGoogleGenerativeAI:
        # gemini-3.x tiene "thinking" (razonamiento interno) activado por defecto
        # en nivel alto, y ese razonamiento consume del mismo presupuesto de
        # tokens que la respuesta final. En preguntas complejas (p. ej. una
        # consulta mixta que junta varios documentos) esto puede dejar muy poco
        # presupuesto para la respuesta en sí. Bajamos el nivel de "thinking" y
        # fijamos un máximo de tokens de salida explícito para evitarlo.
        return ChatGoogleGenerativeAI(
            model=CHAT_MODEL,
            temperature=0,
            google_api_key=require_google_api_key(),
            thinking_level="low",
            max_output_tokens=2048,
        )

    def answer(self, question: str) -> AgentAnswer:
        documents = retrieve(self.base, question)
        context = "\n\n---\n\n".join(
            f"[Fragmento {doc.metadata['chunk']}]\n{doc.page_content}" for doc in documents
        )
        instruction = f"""Eres el {self.name} de Patito S.A. Responde solamente con la evidencia del CONTEXTO.
No uses conocimiento externo ni supongas reglas.

La pregunta del usuario puede combinar varios temas de Marketing a la vez (marca,
campañas, cumplimiento). Tú solo debes responder la parte de la pregunta que
corresponda a tu área de conocimiento ({self.description}); ignora por completo
las partes que no correspondan a tu área, ya que otros agentes especializados se
encargan de esas partes por separado. No es necesario que el CONTEXTO cubra la
pregunta completa, solo la parte que te corresponde.

Si ni siquiera para tu parte de la pregunta el CONTEXTO tiene evidencia suficiente,
escribe exactamente:
{NO_INFO}.

Responde en español claro, útil y conciso. No inventes fuentes ni menciones fragmentos que no estén en el contexto.

CONTEXTO:\n{context}"""
        result = self._llm().invoke([SystemMessage(content=instruction), HumanMessage(content=question)])
        sources = [
            Source(
                document=doc.metadata["document"],
                chunk=int(doc.metadata["chunk"]),
                excerpt=doc.page_content[:260].replace("\n", " "),
            )
            for doc in documents
        ]
        return AgentAnswer(agent=self.name, answer=_extract_text(result.content), sources=sources)


MARKA_AGENT = RAGAgent("Agente de Marca y Lineamientos", "marca, logotipo, colores, tono y plantillas", KNOWLEDGE_BASES["marca"])
CAMPAIGNS_AGENT = RAGAgent("Agente de Campañas y Performance", "campañas, canales, objetivos, presupuesto y KPIs", KNOWLEDGE_BASES["campanas"])
COMPLIANCE_AGENT = RAGAgent("Agente de Cumplimiento Publicitario", "claims, consentimiento, datos, email e influencers", KNOWLEDGE_BASES["cumplimiento"])