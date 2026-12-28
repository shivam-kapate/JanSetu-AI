import logging
import re
import threading
import time
import uuid
from typing import Any, Optional

from sqlalchemy.orm import Session

from app.models import Category, ChatMessage, Department, Grievance, User
from app.schemas import ChatIntent, ChatLanguageOut, ChatResponse
from app.services.llm import generate_chat_reply
from app.services.observability import trace_chat_turn
from app.services.safety import SENSITIVE_PATTERNS


logger = logging.getLogger(__name__)

TRACKING_ID_RE = re.compile(r"\b((?:GRV|JS)-[A-Z0-9]{4,20})\b", re.IGNORECASE)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|hii+|namaste|namaskar|good\s+(?:morning|afternoon|evening)|"
    r"i\s+am\s+[a-zA-Z]+|i'?m\s+[a-zA-Z]+|my\s+name\s+is\s+[a-zA-Z]+|"
    r"mera\s+naam\s+[a-zA-Z]+|माझं\s+नाव|नमस्कार|नमस्ते)\b",
    re.IGNORECASE,
)
NAME_EXTRACT_RE = re.compile(
    r"(?:i\s+am|i'?m|my\s+name\s+is|mera\s+naam)\s+([A-Za-z]{2,25})",
    re.IGNORECASE,
)

MARATHI_MARKERS = {
    "आहे", "नाही", "माझी", "माझा", "तक्रार", "कधी", "कुठे", "रस्ता", "पाणी",
    "कृपया", "सांगा", "झाली", "होईल", "काय", "आमच्या", "येथे", "मदत",
}
HINGLISH_MARKERS = {
    "mera", "meri", "mere", "kya", "hai", "hain", "kab", "kaise", "kahan",
    "shikayat", "pani", "sadak", "madad", "batao", "karo", "nahi", "status",
    "hogaya", "hoga", "karna", "chahiye", "kripya", "bijli", "naam",
}
STATUS_MARKERS = {
    "status", "track", "progress", "update", "where", "grv-", "js-",
    "complaint", "complaints", "grievance", "grievances",
    "स्थिती", "स्थिति", "स्टेटस", "तक्रार", "shikayat", "kahan", "kab",
}
SLA_MARKERS = {
    "sla", "days", "time", "deadline", "how long", "kitne din", "kiti divas",
    "कितने दिन", "किती दिवस", "वेळ", "समय", "अवधि", "department", "departments",
}
FILE_MARKERS = {
    "file", "submit", "register", "complain", "draft", "report", "upload",
    "दर्ज", "दाखल", "शिकायत", "तक्रार नोंद", "kaise kare", "how to",
}
EMERGENCY_EXTRA_RE = re.compile(
    r"\b(emergency|immediate\s+danger|life\s+threat|bleeding|fire|ambulance|police|"
    r"112|100|181|1098|unsafe|threatened|attacked)\b|"
    r"(आपत्कालीन|बचाव|खतरा|बचाओ)",
    re.IGNORECASE,
)

# 10-minute in-memory cache for static departments & categories
_STATIC_CACHE_TTL_SECONDS = 600.0
_cache_lock = threading.Lock()
_static_cache: dict[str, Any] = {
    "expires_at": 0.0,
    "categories": [],
    "departments": [],
}


def _get_cached_static_data(db: Session) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    now = time.monotonic()
    with _cache_lock:
        if now < _static_cache["expires_at"] and _static_cache["categories"]:
            return _static_cache["categories"], _static_cache["departments"]

    cats = db.query(Category).order_by(Category.category_id.asc()).all()
    depts = db.query(Department).order_by(Department.department_id.asc()).all()
    cat_list = [
        {
            "id": c.category_id,
            "category": c.category,
            "subcategory": c.subcategory,
            "dept_id": c.responsible_department_id,
            "sla_days": c.sla_days,
        }
        for c in cats
    ]
    dept_list = [
        {"id": d.department_id, "name": d.department_name}
        for d in depts
    ]

    with _cache_lock:
        _static_cache["categories"] = cat_list
        _static_cache["departments"] = dept_list
        _static_cache["expires_at"] = now + _STATIC_CACHE_TTL_SECONDS

    return cat_list, dept_list


def detect_language(message: str, requested: str = "auto") -> ChatLanguageOut:
    if requested in ("en", "hi", "mr"):
        return requested  # type: ignore[return-value]

    text = message or ""
    if DEVANAGARI_RE.search(text):
        words = set(re.findall(r"[\u0900-\u097F]+", text))
        if words & MARATHI_MARKERS:
            return "mr"
        return "hi"

    lower_words = set(re.findall(r"[a-z]+", text.lower()))
    if lower_words & HINGLISH_MARKERS:
        return "hi"
    return "en"


def _is_emergency(message: str) -> bool:
    if EMERGENCY_EXTRA_RE.search(message or ""):
        return True
    for _, pat in SENSITIVE_PATTERNS:
        if pat.search(message or ""):
            return True
    return False


def _needs_grievance_lookup(message: str) -> tuple[list[str], bool]:
    requested_ids = [m.upper() for m in TRACKING_ID_RE.findall(message or "")]
    lower = (message or "").lower()
    asks_status = bool(requested_ids) or any(tok in lower for tok in STATUS_MARKERS)
    return requested_ids, asks_status


def _detect_intent_heuristic(message: str, has_grievance: bool, asks_status: bool) -> ChatIntent:
    if _is_emergency(message):
        return "EMERGENCY_SAFETY"
    lower = (message or "").lower()
    if has_grievance or asks_status:
        return "TRACK_STATUS"
    if any(tok in lower for tok in SLA_MARKERS):
        return "SLA_INFO"
    if any(tok in lower for tok in FILE_MARKERS):
        return "FILE_HELP"
    return "GENERAL"


def _lookup_authorized_grievances(
    db: Session,
    *,
    requested_ids: list[str],
    asks_status: bool,
    current_user: User | None,
) -> tuple[list[Grievance], bool]:
    """Query grievances ONLY when tracking code or status/complaints are requested."""
    if not asks_status:
        return [], False
    if current_user is None:
        return [], bool(requested_ids)

    if requested_ids:
        rows = db.query(Grievance).filter(Grievance.id.in_(requested_ids)).all()
        authorized = [
            g
            for g in rows
            if current_user.role == "admin"
            or (current_user.role == "officer" and g.department_id == current_user.department_id)
            or g.citizen_id == current_user.id
        ]
        return authorized, False

    q = db.query(Grievance)
    if current_user.role == "citizen":
        q = q.filter(Grievance.citizen_id == current_user.id)
    elif current_user.role == "officer":
        q = q.filter(Grievance.department_id == current_user.department_id)
    return q.order_by(Grievance.created_at.desc()).limit(3).all(), False


def _emergency_reply(lang: ChatLanguageOut) -> tuple[str, list[str]]:
    if lang == "hi":
        return (
            "यदि आप तत्काल खतरे या आपात स्थिति में हैं, तो अभी कॉल करें: 112 (आपातकाल), 100 (पुलिस), 181 (महिला हेल्पलाइन), या 1098 (चाइल्डलाइन)।\n"
            "आप JanSetu पर गोपनीय (Identity Hiding) शिकायत भी दर्ज कर सकते हैं — आपकी पहचान सुरक्षित रखकर केस सीधे अधिकारी समीक्षा को भेजा जाएगा।",
            ["112 पर कॉल करें", "गोपनीय शिकायत दर्ज करें", "महिला हेल्पलाइन 181"],
        )
    if lang == "mr":
        return (
            "तुम्ही तात्काळ धोका किंवा आपत्कालीन परिस्थितीत असाल, तर लगेच कॉल करा: 112 (आणीबाणी), 100 (पोलीस), 181 (महिला हेल्पलाइन), किंवा 1098 (चाइल्डलाइन).\n"
            "तुम्ही JanSetu वर गोपनीय (Identity Hiding) तक्रारही नोंदवू शकता — तुमची ओळख लपवून प्रकरण थेट अधिकारी पुनरावलोकनाकडे पाठवले जाईल.",
            ["112 वर कॉल करा", "गोपनीय तक्रार नोंदवा", "महिला हेल्पलाइन 181"],
        )
    return (
        "If you are in immediate danger, call 112 (Emergency), 100 (Police), 181 (Women Helpline), or 1098 (Childline) right now.\n"
        "You can also submit a confidential (Identity Hiding) grievance on JanSetu—your identity stays protected and goes directly to human review.",
        ["Call 112 now", "File confidential complaint", "Women Helpline 181"],
    )


def _default_actions(lang: ChatLanguageOut) -> list[str]:
    if lang == "hi":
        return ["नई शिकायत दर्ज करें", "शिकायत स्थिति जांचें", "SLA समय-सीमा पूछें"]
    if lang == "mr":
        return ["नवीन तक्रार नोंदवा", "तक्रार स्थिती तपासा", "SLA कालावधी पहा"]
    return ["File a grievance", "Check grievance status", "Ask SLA timelines"]


def _smart_offline_fallback(
    *,
    message: str,
    lang: ChatLanguageOut,
    intent: ChatIntent,
    grievances: list[Grievance],
    unauth_id_requested: bool,
    categories: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Tier 3 smart fallback used ONLY if every Groq & Gemini model fails."""
    if intent == "EMERGENCY_SAFETY":
        return _emergency_reply(lang)

    if unauth_id_requested:
        if lang == "hi":
            return (
                "विशिष्ट शिकायत का स्टेटस देखने के लिए कृपया अपने JanSetu खाते में लॉगिन करें।",
                ["लॉगिन करें", "नई शिकायत दर्ज करें"],
            )
        if lang == "mr":
            return (
                "विशिष्ट तक्रारीची स्थिती पाहण्यासाठी कृपया तुमच्या JanSetu खात्यात लॉगिन करा.",
                ["लॉगिन करा", "नवीन तक्रार नोंदवा"],
            )
        return (
            "Please log in to your JanSetu account to view the live status of a specific grievance.",
            ["Log in", "File a grievance"],
        )

    if grievances:
        top = grievances[0]
        due = top.sla_due_at.strftime("%Y-%m-%d") if top.sla_due_at else "N/A"
        if lang == "hi":
            return (
                f"शिकायत {top.id} ({top.category_name}) अभी {top.status} है।\n"
                f"विभाग: {top.department_name} | प्राथमिकता: {top.priority_score:.0f}/100 | SLA अंतिम तिथि: {due} ({top.sla_risk_level})।",
                ["मेरी शिकायतें देखें", "समाधान की पुष्टि/विवाद करें"],
            )
        if lang == "mr":
            return (
                f"तक्रार {top.id} ({top.category_name}) सध्या {top.status} आहे.\n"
                f"विभाग: {top.department_name} | प्राधान्य: {top.priority_score:.0f}/100 | SLA तारीख: {due} ({top.sla_risk_level}).",
                ["माझ्या तक्रारी पहा", "निराकरणाची खात्री/तक्रार करा"],
            )
        return (
            f"Grievance {top.id} ({top.category_name}) is currently {top.status}.\n"
            f"Department: {top.department_name} | Priority: {top.priority_score:.0f}/100 | SLA due: {due} ({top.sla_risk_level}).",
            ["View My Grievances", "Confirm or Dispute"],
        )

    # Greeting / introduction match
    if GREETING_RE.search(message or ""):
        name_m = NAME_EXTRACT_RE.search(message or "")
        name_str = name_m.group(1).capitalize() if name_m else ""
        if lang == "hi":
            who = f" {name_str}" if name_str else ""
            return (
                f"नमस्ते{who}! मैं JanSetu सहायक हूँ। आज मैं आपकी शिकायत दर्ज करने, स्टेटस जांचने, या विभाग के SLA बताने में कैसे मदद कर सकता हूँ?",
                _default_actions("hi"),
            )
        if lang == "mr":
            who = f" {name_str}" if name_str else ""
            return (
                f"नमस्कार{who}! मी JanSetu सहाय्यक आहे. आज मी तुम्हाला तक्रार नोंदवायला, स्थिती तपासायला किंवा SLA जाणून घ्यायला कशी मदत करू?",
                _default_actions("mr"),
            )
        who = f" {name_str}" if name_str else ""
        return (
            f"Hi{who}! I'm JanSetu Sahayak. How can I help you today—would you like to file a civic grievance, check a complaint status, or look up department SLA timelines?",
            _default_actions("en"),
        )

    if intent == "SLA_INFO" and categories:
        lower_msg = (message or "").lower()
        matched_cats = [
            c
            for c in categories
            if any(
                w in c["subcategory"].lower() or w in c["category"].lower()
                for w in re.findall(r"[a-z]{4,}", lower_msg)
            )
        ]
        chosen = (matched_cats or categories)[:4]
        sample = "; ".join(f"{c['subcategory']} ({c['sla_days']} days)" for c in chosen)
        if lang == "hi":
            return (
                f"JanSetu में संबंधित श्रेणियों की SLA समय-सीमा: {sample}।",
                ["नई शिकायत दर्ज करें", "शिकायत स्थिति जांचें"],
            )
        if lang == "mr":
            return (
                f"JanSetu मधील संबंधित श्रेणींचा SLA कालावधी: {sample}.",
                ["नवीन तक्रार नोंदवा", "तक्रार स्थिती तपासा"],
            )
        return (
            f"Here are the exact JanSetu SLA timelines from our directory: {sample}.",
            ["File a grievance", "Check grievance status"],
        )

    if lang == "hi":
        return (
            "मैं JanSetu सहायक हूँ। आप मुझसे अपनी शिकायत की स्थिति (GRV-... आईडी), विभाग के SLA समय, या नई शिकायत दर्ज करने की प्रक्रिया पूछ सकते हैं।",
            _default_actions("hi"),
        )
    if lang == "mr":
        return (
            "मी JanSetu सहाय्यक आहे. तुम्ही मला तुमच्या तक्रारीची स्थिती (GRV-... आयडी), विभागाचे SLA दिवस किंवा नवीन तक्रार कशी नोंदवायची हे विचारू शकता.",
            _default_actions("mr"),
        )
    return (
        "I'm JanSetu Sahayak, here to help with civic grievances in Maharashtra. You can share a GRV-... ID to check status, ask about exact SLA timelines, or get guidance on filing a complaint.",
        _default_actions("en"),
    )


def run_civic_chatbot(
    db: Session,
    *,
    message: str,
    session_id: str | None = None,
    language: str = "auto",
    current_user: User | None = None,
) -> ChatResponse:
    """
    Conversational, multi-model failover civic chatbot (JanSetu Sahayak):
      1. Instant emergency short-circuit (excluding casual phrases like 'help me')
      2. 10-min in-memory cache for static departments/categories + conditional grievance lookup
      3. Last 6 turns of session memory passed to Groq -> Gemini multi-model fallback
      4. Smart offline fallback only if every Groq & Gemini model fails
      5. Safe chat_messages persistence & non-blocking daemon Langfuse trace
    """
    sid = (session_id or "").strip() or str(uuid.uuid4())
    target_lang = detect_language(message, requested=language)

    # 1. Instant emergency short-circuit BEFORE any DB/LLM work
    if _is_emergency(message):
        final_reply, suggested_actions = _emergency_reply(target_lang)
        final_intent: ChatIntent = "EMERGENCY_SAFETY"
        related_id = None
        used_fallback = False
    else:
        requested_ids, asks_status = _needs_grievance_lookup(message)
        categories, departments = _get_cached_static_data(db)
        grievances, unauth_id_requested = _lookup_authorized_grievances(
            db,
            requested_ids=requested_ids,
            asks_status=asks_status,
            current_user=current_user,
        )
        related_id = grievances[0].id if grievances else None
        heuristic_intent = _detect_intent_heuristic(
            message, has_grievance=bool(grievances), asks_status=asks_status
        )

        # Load last 6 messages for true multi-turn conversation memory
        recent_turns = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == sid)
            .order_by(ChatMessage.created_at.desc())
            .limit(6)
            .all()
        )
        recent_turns.reverse()

        grievance_ctx = [
            {
                "id": g.id,
                "status": g.status,
                "category": g.category_name,
                "department": g.department_name,
                "priority_score": round(g.priority_score, 1),
                "sla_due_at": g.sla_due_at.strftime("%Y-%m-%d %H:%M UTC") if g.sla_due_at else None,
                "sla_risk_level": g.sla_risk_level,
            }
            for g in grievances
        ]
        cat_ctx = [
            f"{c['id']}: {c['subcategory']} (Dept {c['dept_id']}, SLA {c['sla_days']}d)"
            for c in categories
        ]
        dept_ctx = [f"{d['id']}: {d['name']}" for d in departments]

        lang_label = {
            "en": "English",
            "hi": "Hindi or Hinglish matching user's script",
            "mr": "Marathi",
        }[target_lang]

        system_prompt = (
            "You are JanSetu Sahayak, a warm, smart, helpful civic grievance AI assistant for Maharashtra, India.\n"
            "Return valid JSON with keys: reply (string), language ('en'|'hi'|'mr'), "
            "intent ('TRACK_STATUS'|'FILE_HELP'|'SLA_INFO'|'EMERGENCY_SAFETY'|'GENERAL'), "
            "suggested_actions (array of 2-3 short clickable strings).\n"
            f"Rules:\n"
            f"- Answer directly, accurately, and naturally in {lang_label} in 2 to 4 short sentences (or max 3 crisp bullet points).\n"
            "- If the user greets you, introduces themselves (e.g. 'hi', 'i am shivam'), or asks a general question, answer warmly and concisely, then gently offer JanSetu help if relevant.\n"
            "- If the user asks about complaint status, departments, or SLA timelines, use ONLY the exact live PostgreSQL context below—never invent tracking IDs or SLA days.\n"
            "- If unauthenticated_id_requested=true, politely ask the user in 1-2 sentences to log in first.\n\n"
            f"Live DB Context:\n"
            f"- Authenticated: {current_user is not None} ({current_user.role if current_user else 'guest'})\n"
            f"- unauthenticated_id_requested: {unauth_id_requested}\n"
            f"- User grievances: {grievance_ctx}\n"
            f"- Departments: {dept_ctx}\n"
            f"- Categories & exact SLAs: {cat_ctx}"
        )

        llm_messages = [
            {"role": ("assistant" if t.role == "assistant" else "user"), "content": t.content}
            for t in recent_turns
            if t.content
        ]
        llm_messages.append({"role": "user", "content": message})

        used_fallback = False
        final_intent = heuristic_intent
        final_reply = ""
        suggested_actions = []

        try:
            payload, provider_used = generate_chat_reply(
                messages=llm_messages,
                system_instruction=system_prompt,
                detected_lang=target_lang,
                default_intent=heuristic_intent,
                default_actions=_default_actions(target_lang),
                temperature=0.3,
            )
            final_reply = payload["reply"]
            final_intent = payload["intent"]
            if payload.get("language") in ("en", "hi", "mr"):
                target_lang = payload["language"]
            suggested_actions = payload["suggested_actions"]
            logger.info("[Chatbot OK] provider=%s intent=%s", provider_used, final_intent)
        except Exception as exc:
            used_fallback = True
            logger.error("[Chatbot ERROR] All LLM tiers failed: %s", exc, exc_info=True)
            print(f"[Chatbot ERROR] All LLM tiers failed: {exc}", flush=True)
            final_reply, suggested_actions = _smart_offline_fallback(
                message=message,
                lang=target_lang,
                intent=heuristic_intent,
                grievances=grievances,
                unauth_id_requested=unauth_id_requested,
                categories=categories,
            )

    # 4. Safe chat_messages persistence (never crashes /api/chat on DB hiccup)
    try:
        db.add(
            ChatMessage(
                id=f"MSG-{uuid.uuid4().hex[:12].upper()}",
                session_id=sid,
                user_id=current_user.id if current_user else None,
                role="user",
                content=message,
                language=target_lang,
                intent=final_intent,
                related_grievance_id=related_id,
            )
        )
        db.add(
            ChatMessage(
                id=f"MSG-{uuid.uuid4().hex[:12].upper()}",
                session_id=sid,
                user_id=current_user.id if current_user else None,
                role="assistant",
                content=final_reply,
                language=target_lang,
                intent=final_intent,
                related_grievance_id=related_id,
            )
        )
        db.commit()
    except Exception as db_exc:
        db.rollback()
        logger.error("[Chatbot ERROR] Failed saving chat_messages: %s", db_exc)
        print(f"[Chatbot ERROR] Failed saving chat_messages: {db_exc}", flush=True)

    # 5. Non-blocking background Langfuse trace
    trace_chat_turn(
        session_id=sid,
        user_message=message,
        bot_reply=final_reply,
        intent=final_intent,
        language=target_lang,
        used_fallback=used_fallback,
        known_names=[current_user.name] if current_user else None,
        known_contacts=[current_user.email, current_user.contact or ""] if current_user else None,
    )

    return ChatResponse(
        session_id=sid,
        reply=final_reply,
        language=target_lang,
        intent=final_intent,
        suggested_actions=suggested_actions[:3],
        related_grievance_id=related_id,
    )
