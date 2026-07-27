from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

from langchain_core.tools import tool

from app.config import DATA_DIR, REGISTRY_FILE
from app.schemas import CampaignData, CampaignRegistrationRequest, CampaignRegistrationResponse

REQUIRED_LABELS = {
    "name": "nombre de la campaña",
    "objective": "objetivo (awareness, leads o conversion)",
    "channels": "canal(es)",
    "target_audience": "público objetivo",
    "budget_usd": "presupuesto",
    "start_date": "fecha de inicio",
    "end_date": "fecha de fin",
}


def missing_fields(data: CampaignData) -> list[str]:
    missing = [label for field, label in REQUIRED_LABELS.items() if not getattr(data, field)]
    uses_email = any(channel.lower() in {"email", "email marketing", "correo"} for channel in data.channels)
    if uses_email and data.marketing_consent is not True:
        missing.append("confirmación de consentimiento de marketing para email")
    return missing


@tool
def registrar_solicitud_campana(record: str) -> str:
    """Registra una solicitud de campaña validada y confirmada en el archivo local de registro."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(record)
    if REGISTRY_FILE.exists():
        existing = REGISTRY_FILE.read_text(encoding="utf-8")
        signature = f'"name": "{payload["name"]}"'
        if signature in existing:
            return "DUPLICATE: ya existe una solicitud con el mismo nombre de campaña."
    with REGISTRY_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return f"REGISTERED:{payload['registration_id']}"


class CampaignActionAgent:
    name = "Agente de Acción y Registro"

    def process(self, request: CampaignRegistrationRequest) -> CampaignRegistrationResponse:
        data = CampaignData(**request.model_dump(exclude={"confirm"}))
        missing = missing_fields(data)
        if missing:
            return CampaignRegistrationResponse(
                status="missing_data",
                message="Faltan datos obligatorios. No se registró ninguna solicitud.",
                missing_fields=missing,
            )
        if not request.confirm:
            return CampaignRegistrationResponse(
                status="awaiting_confirmation",
                message="Datos validados. Envía la misma solicitud con confirm=true para registrarla.",
            )
        record = data.model_dump(mode="json")
        record["registration_id"] = f"CMP-{uuid4().hex[:8].upper()}"
        record["registered_at"] = datetime.now(timezone.utc).isoformat()
        outcome = registrar_solicitud_campana.invoke({"record": json.dumps(record, ensure_ascii=False)})
        if outcome.startswith("DUPLICATE"):
            return CampaignRegistrationResponse(status="awaiting_confirmation", message=outcome)
        return CampaignRegistrationResponse(
            status="registered", message="Solicitud registrada correctamente.", registration_id=record["registration_id"]
        )

