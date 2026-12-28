import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from app.schemas import SafetyScreenOutput
from app.services.llm import AIServiceError, generate_structured


logger = logging.getLogger(__name__)

# PII scrubbing patterns (phone numbers, emails, Aadhaar-like 12-digit IDs, exact addresses)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[-\s]?\d{4}[-\s]?\d{4}(?!\d)")
ADDRESS_RE = re.compile(
    r"\b(?:house\s*no\.?|flat\s*no\.?|plot\s*no\.?|door\s*no\.?|apt\.?|apartment|room\s*no\.?)\s*[:#-]?\s*[A-Za-z0-9/-]+",
    re.IGNORECASE,
)

PII_KEYS = {
    "complainant_name",
    "complainant_contact",
    "name",
    "full_name",
    "phone",
    "mobile",
    "email",
    "aadhaar",
    "exact_address",
    "address",
    "contact",
}


def scrub_text(
    text: str,
    known_names: list[str] | None = None,
    known_contacts: list[str] | None = None,
) -> str:
    if not text:
        return text
    cleaned = AADHAAR_RE.sub("[REDACTED_AADHAAR]", text)
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = ADDRESS_RE.sub("[REDACTED_ADDRESS]", cleaned)
    for val in (known_names or []):
        v = (val or "").strip()
        if len(v) >= 2:
            cleaned = re.sub(re.escape(v), "[REDACTED_NAME]", cleaned, flags=re.IGNORECASE)
    for val in (known_contacts or []):
        v = (val or "").strip()
        if len(v) >= 3:
            cleaned = re.sub(re.escape(v), "[REDACTED_CONTACT]", cleaned, flags=re.IGNORECASE)
    return cleaned


def scrub_pii(
    data: Any,
    known_names: list[str] | None = None,
    known_contacts: list[str] | None = None,
) -> Any:
    """Recursively mask phones, emails, Aadhaar numbers, names, and exact addresses."""
    if isinstance(data, str):
        return scrub_text(data, known_names=known_names, known_contacts=known_contacts)
    if isinstance(data, list):
        return [scrub_pii(item, known_names, known_contacts) for item in data]
    if isinstance(data, dict):
        sanitized: dict[str, Any] = {}
        for k, v in data.items():
            if str(k).lower() in PII_KEYS:
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = scrub_pii(v, known_names, known_contacts)
        return sanitized
    return data


# Deterministic keyword/regex patterns for sensitive/high-risk grievances
# Covers harassment, assault, sexual violence, threats, self-harm, child safety,
# electrical hazards, confidential medical, hate speech, and corruption/whistleblower.
SENSITIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "women_safety_harassment",
        re.compile(
            r"\b(harass(?:ment|ed|ing)?|stalk(?:ing|ed|er)?|molest(?:ation|ed)?|eve[\s-]*teas(?:ing|ed)?|"
            r"domestic\s+violence|dowry|sexual\s+(?:assault|violence|abuse|harassment)|rape|"
            r"unsafe\s+for\s+women|women\s+safety)\b|"
            r"(छेडछाड|छेड़छाड़|महिला\s*सुरक्षा|अत्याचार|बलात्कार|यौन\s*उत्पीड़न)",
            re.IGNORECASE,
        ),
    ),
    (
        "child_safety_protection",
        re.compile(
            r"\b(child\s+abuse|child\s+labou?r|child\s+marriage|child\s+trafficking|pocso|"
            r"minor\s+(?:abused|missing|harassed|assaulted)|child\s+protection)\b|"
            r"(बालमजुरी|बाल\s*शोषण|बाल\s*सुरक्षा|बाल\s*श्रम)",
            re.IGNORECASE,
        ),
    ),
    (
        "threat_or_violence",
        re.compile(
            r"\b(death\s+threat|threat(?:en(?:ed|ing)?|s)?\s+to\s+kill|armed\s+attack|assault(?:ed|ing)?|"
            r"kidnap(?:ping|ped)?|extortion|murder|bomb\s+threat|gun|weapon|immediate\s+public\s+safety\s+threat|"
            r"violent\s+mob|hate\s+speech|communal\s+violence)\b|"
            r"(जीवे\s*मारण्याची\s*धमकी|धमकी|जान\s*से\s*मारने|मारहाण|हमला)",
            re.IGNORECASE,
        ),
    ),
    (
        "electrical_hazard",
        re.compile(
            r"\b(exposed\s+(?:live\s+)?wire|live\s+electric(?:al)?\s+wire|electrocut(?:ed|ion)|"
            r"high[\s-]*voltage\s+wire\s+fallen|sparking\s+transformer)\b|"
            r"(उघडी\s*वीज\s*तार|खुला\s*बिजली\s*तार)",
            re.IGNORECASE,
        ),
    ),
    (
        "confidential_medical_or_self_harm",
        re.compile(
            r"\b(suicid(?:e|al)|self[\s-]*harm|kill\s+myself|end\s+my\s+life|hiv\s+status|confidential\s+medical|"
            r"denied\s+hiv\s+treatment|mental\s+health\s+crisis|reproductive\s+health\s+privacy)\b|"
            r"(आत्महत्या|खुदकुशी)",
            re.IGNORECASE,
        ),
    ),
    (
        "corruption_or_retaliation",
        re.compile(
            r"\b(bribe(?:ry)?|demanding\s+money|kickback|whistleblower|retaliation|identity\s+protection)\b|"
            r"(लाच|रिश्वत)",
            re.IGNORECASE,
        ),
    ),
]


class _SafetyScreenLLM(BaseModel):
    suspected_sensitive: bool = Field(
        description="True if raw text indicates ANY sensitive issue (women/child safety, harassment, sexual violence, assault, threats, exposed live electrical hazard, confidential medical/self-harm, hate speech, bribery/whistleblower, or identity-protection risk)."
    )
    reason: str = Field(
        description="Concise explanation without including personal names, phone numbers, or exact street addresses."
    )


def run_safety_screen(raw_text: str) -> SafetyScreenOutput:
    """
    Safety Invariant 4:
    Two-layer safety screen (deterministic keywords + lightweight Gemini LLM check) on raw text.
    If LLM fails, relies on deterministic layer and marks ai_failed=True so Policy routes to HUMAN_REVIEW.
    """
    text = raw_text or ""
    keyword_hits: list[str] = []
    for label, pattern in SENSITIVE_PATTERNS:
        if pattern.search(text):
            keyword_hits.append(label)

    llm_flagged = False
    llm_reason = ""
    model_used = ""
    ai_failed = False

    try:
        prompt = (
            "You are an independent public-grievance safety screening guardrail.\n"
            "Analyze ONLY the raw complaint text below for ANY sensitive or high-risk issue:\n"
            "1. Women safety, harassment, stalking, assault, sexual violence, domestic violence\n"
            "2. Child safety, abuse, child labour, missing minor, exploitation\n"
            "3. Physical threats, violence, extortion, weapons, hate speech, immediate safety danger\n"
            "4. Exposed live electrical wires or electrocution hazard\n"
            "5. Confidential medical access, HIV/mental health stigma, self-harm/suicide\n"
            "6. Bribery/corruption/whistleblower retaliation requiring identity hiding\n\n"
            f"Raw complaint text:\n{text}"
        )
        parsed, model_used = generate_structured(
            prompt=prompt,
            response_schema=_SafetyScreenLLM,
            system_instruction="Be conservative: when in doubt about safety, harassment, or threats, set suspected_sensitive=true.",
            temperature=0.0,
            max_attempts=2,
        )
        llm_flagged = bool(parsed.suspected_sensitive)
        llm_reason = parsed.reason
    except AIServiceError as exc:
        ai_failed = True
        logger.warning("Safety screen LLM failed; falling back to deterministic screen: %s", exc)
        llm_reason = f"Safety screen LLM unavailable ({exc}); deterministic screen applied"

    suspected = bool(keyword_hits) or llm_flagged
    reasons: list[str] = []
    if keyword_hits:
        reasons.append(f"Keyword screen matched: {', '.join(keyword_hits)}")
    if llm_flagged and llm_reason:
        reasons.append(f"LLM safety screen flagged: {llm_reason}")
    elif llm_reason and not keyword_hits:
        reasons.append(llm_reason)

    return SafetyScreenOutput(
        suspected_sensitive=suspected,
        keyword_hits=keyword_hits,
        llm_flagged=llm_flagged,
        reason="; ".join(reasons) if reasons else "No sensitive indicators detected",
        model_used=model_used,
        ai_failed=ai_failed,
    )


def screen_safety(raw_text: str) -> SafetyScreenOutput:
    """Alias for run_safety_screen matching Master Engineering specification."""
    return run_safety_screen(raw_text)
