import math
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.intake import _IntakeLLMResult
from app.database import Base, SessionLocal, engine
from app.main import app
from app.models import (
    AuditLog,
    Grievance,
    IncidentGroup,
    IntakeDraft,
    Notification,
    SLAAlert,
    User,
    WebhookDelivery,
    WorkOrder,
)
from app.observability import scrub_pii
from app.services import llm as llm_svc
from app.services import safety as safety_svc
from app.services import webhook as webhook_svc
from app.services.safety import _SafetyScreenLLM


def _unit_vec(seed_idx: int, dim: int = 768) -> list[float]:
    vec = [0.0] * dim
    vec[seed_idx % dim] = 0.9
    vec[(seed_idx + 1) % dim] = 0.43588989
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _fake_embed(text: str) -> list[float]:
    t = text.lower()
    if "water" in t or "pipeline" in t or "leak" in t:
        return _unit_vec(10)
    if "pothole" in t or "road" in t:
        return _unit_vec(20)
    if "harass" in t or "women" in t or "threat" in t:
        return _unit_vec(30)
    return _unit_vec(abs(hash(t)) % 700 + 50)


@pytest.fixture(autouse=True)
def _clean_live_test_rows():
    """Keep seeded master/history/demo-user rows intact; remove live test rows after each test."""
    yield
    db = SessionLocal()
    try:
        db.query(SLAAlert).delete()
        db.query(Notification).delete()
        db.query(AuditLog).delete()
        db.query(WorkOrder).delete()
        db.query(WebhookDelivery).delete()
        db.query(Grievance).delete()
        db.query(IncidentGroup).delete()
        db.query(IntakeDraft).delete()
        db.query(User).filter(
            ~User.email.in_(["citizen@jansetu.in", "officer@jansetu.in", "admin@jansetu.in"])
        ).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()


@pytest.fixture
def client(monkeypatch) -> TestClient:
    test_client = TestClient(app)

    # Route mock webhook HTTP calls through the live TestClient ASGI app
    def _inprocess_post(url: str, headers: dict, json: dict):
        path = "/" + url.split("://", 1)[-1].split("/", 1)[-1]
        return test_client.post(path, headers=headers, json=json)

    webhook_svc.set_http_post_override(_inprocess_post)

    # Deterministic AI stubs for offline/repeatable tests
    monkeypatch.setattr("app.observability.get_langfuse_client", lambda: None)

    def _fake_generate_structured(prompt: str, response_schema, system_instruction: str = "", temperature: float = 0.1):
        # Extract only the complaint body so the category catalog text doesn't trigger keyword checks
        if "Raw complaint text:" in prompt:
            body = prompt.split("Raw complaint text:", 1)[1].lower()
        elif "Citizen grievance text:" in prompt:
            body = prompt.split("Citizen grievance text:", 1)[1].lower()
        else:
            body = prompt.lower()

        if response_schema is _SafetyScreenLLM:
            flagged = any(
                kw in body
                for kw in ("harass", "stalk", "threat", "exposed wire", "child abuse", "bribe")
            )
            return (
                _SafetyScreenLLM(
                    suspected_sensitive=flagged,
                    reason="Detected safety/harassment risk in raw text" if flagged else "Clear",
                ),
                "gemini-test-stub",
            )

        if response_schema is _IntakeLLMResult:
            if "women" in body or "harass" in body:
                return (
                    _IntakeLLMResult(
                        english_summary="Report of harassment and safety concern near market.",
                        category_id="C017",
                        taluka="Nanded",
                        locality="Station Road",
                        urgency="CRITICAL",
                        sentiment="DISTRESSED",
                        affected_population=5,
                        missing_details=[],
                        confidence=0.93,
                        reasoning="Matches C017 women safety concern",
                    ),
                    "gemini-test-stub",
                )
            if "pipeline" in body or "water" in body:
                return (
                    _IntakeLLMResult(
                        english_summary="Major water pipeline leakage wasting drinking water.",
                        category_id="C003",
                        taluka="Bhokar",
                        locality="Bhokar Town",
                        urgency="HIGH",
                        sentiment="FRUSTRATED",
                        affected_population=120,
                        missing_details=[],
                        confidence=0.91,
                        reasoning="Matches C003 pipeline leakage",
                    ),
                    "gemini-test-stub",
                )
            return (
                _IntakeLLMResult(
                    english_summary="Large potholes on main road causing traffic hazard.",
                    category_id="C001",
                    taluka="Nanded",
                    locality="Wazirabad",
                    urgency="HIGH",
                    sentiment="FRUSTRATED",
                    affected_population=200,
                    missing_details=[],
                    confidence=0.92,
                    reasoning="Matches C001 potholes",
                ),
                "gemini-test-stub",
            )
        raise AssertionError(f"Unexpected schema {response_schema}")

    monkeypatch.setattr("app.agents.intake.generate_structured", _fake_generate_structured)
    monkeypatch.setattr("app.services.safety.generate_structured", _fake_generate_structured)
    monkeypatch.setattr("app.agents.rag.embed_query", _fake_embed)
    monkeypatch.setattr(
        "app.agents.intake.transcribe_audio",
        lambda audio_bytes, filename, language="en": "माझ्या भागात मुख्य रस्त्यावर मोठे खड्डे पडले आहेत",
    )

    yield test_client
    webhook_svc.set_http_post_override(None)


def _login(client: TestClient, email: str, password: str = "password123") -> tuple[str, dict]:
    resp = client.post("/api/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    return data["access_token"], data


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_health_and_master_data(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"
    assert body["pgvector"] is True

    cats = client.get("/api/categories").json()
    depts = client.get("/api/departments").json()
    hist = client.get("/api/grievances/history?limit=50").json()
    assert len(cats) == 30
    assert len(depts) == 20
    assert len(hist) == 50
    assert any(row["resolution_text"] is None and row["resolution_date"] is None for row in hist)


def test_rls_enabled_on_all_tables(client: TestClient):
    db = SessionLocal()
    try:
        rows = db.execute(
            __import__("sqlalchemy").text(
                "SELECT tablename, rowsecurity FROM pg_tables WHERE schemaname = 'public'"
            )
        ).fetchall()
        rls_map = {r[0]: bool(r[1]) for r in rows}
        for table_name in Base.metadata.tables.keys():
            assert rls_map.get(table_name) is True, f"RLS not enabled on {table_name}"
    finally:
        db.close()


def test_auth_and_role_checks(client: TestClient):
    email = f"newcit_{uuid.uuid4().hex[:6]}@example.com"
    reg = client.post(
        "/api/auth/register",
        json={"name": "Asha Patil", "email": email, "password": "password123", "role": "admin"},
    )
    assert reg.status_code == 201
    assert reg.json()["role"] == "citizen"

    cit_tok, _ = _login(client, "citizen@jansetu.in")
    me = client.get("/api/auth/me", headers=_auth(cit_tok))
    assert me.status_code == 200
    assert me.json()["role"] == "citizen"

    # Citizen cannot access officer queue
    denied = client.get("/api/officer/queue", headers=_auth(cit_tok))
    assert denied.status_code == 403


def test_routine_auto_resolve_and_confirm(client: TestClient):
    cit_tok, _ = _login(client, "citizen@jansetu.in")
    off_tok, _ = _login(client, "officer@jansetu.in")

    draft_resp = client.post(
        "/api/intake/draft",
        data={"text": "Large potholes on Wazirabad road in Nanded causing accidents.", "language": "en"},
        headers=_auth(cit_tok),
    )
    assert draft_resp.status_code == 200, draft_resp.text
    draft = draft_resp.json()
    assert draft["category_id"] == "C001"

    g_resp = client.post(
        "/api/grievances",
        json={"draft_id": draft["draft_id"], "edits": {}},
        headers=_auth(cit_tok),
    )
    assert g_resp.status_code == 201, g_resp.text
    g = g_resp.json()
    assert g["policy_decision"] == "AUTO_ELIGIBLE"
    assert g["status"] == "RESOLVED"
    assert g["department_id"] == "D001"
    assert g["sensitive"] is False
    assert g["identity_hiding"] is False
    assert len(g["rag_evidence"]) <= 3
    assert "not yet confirmed fixed" in (g["resolution_text"] or "").lower()

    # Verify AI_SYSTEM logs recorded
    logs_resp = client.get(f"/api/audit-logs?grievance_id={g['id']}", headers=_auth(off_tok))
    assert logs_resp.status_code == 200
    agents_logged = {row["agent_name"] for row in logs_resp.json() if row["actor_type"] == "AI_SYSTEM"}
    assert {"Intake", "RAG", "Duplicate", "SafetyScreen", "Policy", "Predictive", "Action"}.issubset(
        agents_logged
    )

    # Citizen confirms -> CLOSED
    conf = client.post(f"/api/grievances/{g['id']}/confirm-resolution", headers=_auth(cit_tok))
    assert conf.status_code == 200
    assert conf.json()["status"] == "CLOSED"


def test_sensitive_stays_in_human_review_and_redacts(client: TestClient):
    cit_tok, _ = _login(client, "citizen@jansetu.in")

    draft = client.post(
        "/api/intake/draft",
        data={"text": "Women facing harassment near Nanded station road bus stand.", "language": "en"},
        headers=_auth(cit_tok),
    ).json()
    assert draft["category_id"] == "C017"

    g = client.post(
        "/api/grievances",
        json={"draft_id": draft["draft_id"], "edits": {}},
        headers=_auth(cit_tok),
    ).json()
    assert g["sensitive"] is True
    assert g["identity_hiding"] is True
    assert g["policy_decision"] == "HUMAN_REVIEW"
    assert g["status"] == "HUMAN_REVIEW"
    assert g["complainant_name"] == "[REDACTED - IDENTITY HIDING]"
    assert g["complainant_contact"] == "[REDACTED - IDENTITY HIDING]"


def test_tampered_request_cannot_bypass_policy_and_safety_screen(client: TestClient):
    cit_tok, _ = _login(client, "citizen@jansetu.in")

    # Routine C001 draft initially
    draft = client.post(
        "/api/intake/draft",
        data={"text": "Potholes on Wazirabad road in Nanded.", "language": "en"},
        headers=_auth(cit_tok),
    ).json()
    assert draft["category_id"] == "C001"

    # Client tries to tamper with flags/confidence AND edits text to include a death threat + harassment
    g_resp = client.post(
        "/api/grievances",
        json={
            "draft_id": draft["draft_id"],
            "edits": {
                "description": "Potholes on road and also death threat and women harassment near Wazirabad Nanded."
            },
            "sensitive": False,
            "identity_hiding": False,
            "auto_resolution_allowed": True,
            "confidence": 0.99,
            "policy_decision": "AUTO_ELIGIBLE",
            "status": "RESOLVED",
            "department_id": "D001",
            "sla_days": 999,
        },
        headers=_auth(cit_tok),
    )
    assert g_resp.status_code == 201, g_resp.text
    g = g_resp.json()
    assert g["sensitive"] is True
    assert g["policy_decision"] == "HUMAN_REVIEW"
    assert g["status"] == "HUMAN_REVIEW"


def test_duplicate_grouping_suggests_never_merges(client: TestClient):
    cit_tok, _ = _login(client, "citizen@jansetu.in")
    off_tok, _ = _login(client, "officer@jansetu.in")
    adm_tok, _ = _login(client, "admin@jansetu.in")

    d1 = client.post(
        "/api/intake/draft",
        data={"text": "Water pipeline leakage in Bhokar Town wasting drinking water.", "language": "en"},
        headers=_auth(cit_tok),
    ).json()
    g1 = client.post("/api/grievances", json={"draft_id": d1["draft_id"]}, headers=_auth(cit_tok)).json()

    d2 = client.post(
        "/api/intake/draft",
        data={"text": "Severe water pipeline leakage near Bhokar Town main lane.", "language": "en"},
        headers=_auth(cit_tok),
    ).json()
    g2 = client.post("/api/grievances", json={"draft_id": d2["draft_id"]}, headers=_auth(cit_tok)).json()

    assert g1["id"] != g2["id"]
    assert g2["incident_group_id"] is not None

    groups = client.get("/api/incidents/duplicates", headers=_auth(adm_tok)).json()
    matching = [grp for grp in groups if grp["group_id"] == g2["incident_group_id"]]
    assert len(matching) == 1
    assert matching[0]["status"] == "SUGGESTED"
    assert len(matching[0]["grievances"]) == 2

    confirmed = client.post(
        f"/api/incidents/{g2['incident_group_id']}/confirm",
        headers=_auth(adm_tok),
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "CONFIRMED"
    # Every grievance keeps its own ID
    ids = {item["id"] for item in confirmed.json()["grievances"]}
    assert ids == {g1["id"], g2["id"]}
    # Officer in D001 cannot see D002 incident groups
    d001_groups = client.get("/api/incidents/duplicates", headers=_auth(off_tok)).json()
    assert all(grp["group_id"] != g2["incident_group_id"] for grp in d001_groups)


def test_sla_alert_and_scheduled_check(client: TestClient):
    cit_tok, _ = _login(client, "citizen@jansetu.in")
    off_tok, _ = _login(client, "officer@jansetu.in")

    draft = client.post(
        "/api/intake/draft",
        data={"text": "Pothole repair urgent in Nanded Wazirabad.", "language": "en"},
        headers=_auth(cit_tok),
    ).json()
    g = client.post("/api/grievances", json={"draft_id": draft["draft_id"]}, headers=_auth(cit_tok)).json()

    # Backdate grievance to open + breached SLA
    db = SessionLocal()
    try:
        row = db.query(Grievance).filter(Grievance.id == g["id"]).first()
        row.status = "IN_PROGRESS"
        row.created_at = datetime.now(timezone.utc) - timedelta(days=7)
        row.sla_due_at = datetime.now(timezone.utc) - timedelta(days=2)
        db.commit()
    finally:
        db.close()

    # Unauthorized secret rejected
    bad = client.post("/api/internal/sla/check", headers={"X-Internal-Secret": "wrong"})
    assert bad.status_code == 403

    from app.config import get_settings

    ok = client.post(
        "/api/internal/sla/check",
        headers={"X-Internal-Secret": get_settings().WEBHOOK_SECRET},
    )
    assert ok.status_code == 200
    assert ok.json()["alerts_created"] >= 1

    alerts = client.get("/api/alerts/sla", headers=_auth(off_tok)).json()
    assert any(a["grievance_id"] == g["id"] and a["risk_level"] == "BREACHED" for a in alerts)


def test_dispute_reopens(client: TestClient):
    cit_tok, _ = _login(client, "citizen@jansetu.in")
    draft = client.post(
        "/api/intake/draft",
        data={"text": "Potholes on Wazirabad road in Nanded.", "language": "en"},
        headers=_auth(cit_tok),
    ).json()
    g = client.post("/api/grievances", json={"draft_id": draft["draft_id"]}, headers=_auth(cit_tok)).json()
    assert g["status"] == "RESOLVED"

    disputed = client.post(
        f"/api/grievances/{g['id']}/dispute",
        json={"reason": "Road has not been patched yet."},
        headers=_auth(cit_tok),
    )
    assert disputed.status_code == 200
    body = disputed.json()
    assert body["status"] == "REOPENED"
    assert body["policy_decision"] == "HUMAN_REVIEW"
    assert body["dispute_reason"] == "Road has not been patched yet."


def test_officer_cannot_see_another_department(client: TestClient):
    cit_tok, _ = _login(client, "citizen@jansetu.in")
    off_tok, _ = _login(client, "officer@jansetu.in")  # D001
    adm_tok, _ = _login(client, "admin@jansetu.in")

    # Submit a D002 (Water Supply) grievance
    d_water = client.post(
        "/api/intake/draft",
        data={"text": "Water pipeline burst in Bhokar Town.", "language": "en"},
        headers=_auth(cit_tok),
    ).json()
    g_water = client.post("/api/grievances", json={"draft_id": d_water["draft_id"]}, headers=_auth(cit_tok)).json()
    assert g_water["department_id"] == "D002"

    # Officer D001 queue excludes D002
    q_d1 = client.get("/api/officer/queue", headers=_auth(off_tok)).json()
    assert all(item["department_id"] == "D001" for item in q_d1)
    assert all(item["id"] != g_water["id"] for item in q_d1)

    # Officer D001 explicitly requesting D002 gets 403
    assert client.get("/api/officer/queue?department_id=D002", headers=_auth(off_tok)).status_code == 403
    assert (
        client.patch(
            f"/api/grievances/{g_water['id']}/status",
            json={"status": "IN_PROGRESS", "resolution_text": "Checking"},
            headers=_auth(off_tok),
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/work-orders",
            json={"grievance_id": g_water["id"], "notes": "test"},
            headers=_auth(off_tok),
        ).status_code
        == 403
    )
    assert (
        client.get(f"/api/audit-logs?grievance_id={g_water['id']}", headers=_auth(off_tok)).status_code
        == 403
    )

    # Admin CAN see D002
    q_adm = client.get("/api/officer/queue?department_id=D002", headers=_auth(adm_tok)).json()
    assert any(item["id"] == g_water["id"] for item in q_adm)


def test_ai_failure_falls_back_to_human_review(client: TestClient, monkeypatch):
    cit_tok, _ = _login(client, "citizen@jansetu.in")

    def _boom(*args, **kwargs):
        raise llm_svc.AIServiceError("Simulated Gemini outage")

    monkeypatch.setattr("app.agents.intake.generate_structured", _boom)
    monkeypatch.setattr("app.agents.rag.embed_query", _boom)

    draft = client.post(
        "/api/intake/draft",
        data={"text": "Streetlight is broken near school gate.", "language": "en"},
        headers=_auth(cit_tok),
    )
    assert draft.status_code == 200
    d_body = draft.json()
    assert d_body["confidence"] == 0.0

    g = client.post("/api/grievances", json={"draft_id": d_body["draft_id"]}, headers=_auth(cit_tok))
    assert g.status_code == 201
    g_body = g.json()
    assert g_body["status"] == "HUMAN_REVIEW"
    assert g_body["policy_decision"] == "HUMAN_REVIEW"


def test_webhook_idempotency_and_3_retries(client: TestClient):
    from app.config import get_settings

    cit_tok, _ = _login(client, "citizen@jansetu.in")
    draft = client.post(
        "/api/intake/draft",
        data={"text": "Potholes on Wazirabad road in Nanded.", "language": "en"},
        headers=_auth(cit_tok),
    ).json()
    g = client.post("/api/grievances", json={"draft_id": draft["draft_id"]}, headers=_auth(cit_tok)).json()

    # Test idempotent duplicate key on mock-webhooks/receive directly
    secret = get_settings().WEBHOOK_SECRET
    r1 = client.post(
        "/api/mock-webhooks/receive",
        headers={"X-Webhook-Secret": secret, "X-Idempotency-Key": "TEST-IDEM-1"},
        json={"mock_webhook_id": "MOCK-WEBHOOK-D001", "grievance_id": g["id"]},
    )
    r2 = client.post(
        "/api/mock-webhooks/receive",
        headers={"X-Webhook-Secret": secret, "X-Idempotency-Key": "TEST-IDEM-1"},
        json={"mock_webhook_id": "MOCK-WEBHOOK-D001", "grievance_id": g["id"]},
    )
    assert r1.json()["status"] == "received"
    assert r2.json()["status"] == "duplicate_ignored"

    # Test 3 retries when first 2 attempts fail
    attempts_seen = {"n": 0}

    class _FakeResp:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.text = str(body)

        def json(self):
            return self._body

    def _flaky_post(url: str, headers: dict, json: dict):
        attempts_seen["n"] += 1
        if attempts_seen["n"] < 3:
            return _FakeResp(500, {"detail": "transient error"})
        return client.post("/api/mock-webhooks/receive", headers=headers, json=json)

    webhook_svc.set_http_post_override(_flaky_post)
    off_tok, _ = _login(client, "officer@jansetu.in")
    wo = client.post(
        "/api/work-orders",
        json={"grievance_id": g["id"], "notes": "Retry test"},
        headers=_auth(off_tok),
    )
    assert wo.status_code == 201
    wo_body = wo.json()
    assert wo_body["attempts"] == 3
    assert wo_body["status"] == "DISPATCHED"


def test_voice_intake_draft_and_pii_scrubbing(client: TestClient):
    cit_tok, _ = _login(client, "citizen@jansetu.in")
    r = client.post(
        "/api/intake/draft",
        files={"audio": ("complaint.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={"language": "mr"},
        headers=_auth(cit_tok),
    )
    assert r.status_code == 200
    assert "खड्डे" in r.json()["original_text"]

    scrubbed = scrub_pii(
        {
            "complainant_name": "Ramesh Kulkarni",
            "phone": "9876543210",
            "note": "Ramesh Kulkarni called from 9876543210, House No. 42B, ramesh@example.com, near Wazirabad",
        },
        known_names=["Ramesh Kulkarni"],
        known_contacts=["9876543210", "ramesh@example.com"],
    )
    assert "Ramesh" not in str(scrubbed)
    assert "9876543210" not in str(scrubbed)
    assert "ramesh@example.com" not in str(scrubbed)
    assert "42B" not in str(scrubbed)
