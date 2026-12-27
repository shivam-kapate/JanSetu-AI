import re

from pydantic import BaseModel, Field

from app.schemas import SafetyScreenOutput
from app.services.llm import AIServiceError, generate_structured


# Deterministic keyword/regex patterns for sensitive/high-risk grievances
# Covers women/child safety, physical threats/violence, exposed electrical hazards,
# confidential medical/self-harm, and corruption/retaliation risk.
SENSITIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "women_safety_harassment",
        re.compile(
            r"\b(harass(?:ment|ed|ing)?|stalk(?:ing|ed|er)?|molest(?:ation|ed)?|eve[\s-]*teas(?:ing|ed)?|"
            r"domestic\s+violence|dowry|sexual\s+assault|unsafe\s+for\s+women|women\s+safety)\b|"
            r"(छेडछाड|छेड़छाड़|महिला\s*सुरक्षा|अत्याचार)",
            re.IGNORECASE,
        ),
    ),
    (
        "child_safety_protection",
        re.compile(
            r"\b(child\s+abuse|child\s+labou?r|child\s+marriage|child\s+trafficking|pocso|"
            r"minor\s+(?:abused|missing|harassed|assaulted)|child\s+protection)\b|"
            r"(बालमजुरी|बाल\s*शोषण|बाल\s*सुरक्षा)",
            re.IGNORECASE,
        ),
    ),
    (
        "threat_or_violence",
        re.compile(
            r"\b(death\s+threat|threat(?:en(?:ed|ing)?|s)?\s+to\s+kill|armed\s+attack|kidnap(?:ping|ped)?|"
            r"extortion|murder|bomb\s+threat|gun|weapon|immediate\s+public\s+safety\s+threat|violent\s+mob)\b|"
            r"(जीवे\s*मारण्याची\s*धमकी|धमकी|जान\s*से\s*मारने)",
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
            r"\b(suicid(?:e|al)|self[\s-]*harm|hiv\s+status|confidential\s+medical|"
            r"denied\s+hiv\s+treatment|mental\s+health\s+crisis|reproductive\s+health\s+privacy)\b",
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
        description="True if raw text indicates ANY sensitive issue (women/child safety, harassment, abuse, violence/threats, exposed live electrical hazard, confidential medical/self-harm, bribery/retaliation, or identity-protection risk)."
    )
    reason: str = Field(description="Concise explanation without including personal names, phone numbers, or exact street addresses.")


def run_safety_screen(raw_text: str) -> SafetyScreenOutput:
    """
    Safety Invariant 4:
    Separate safety screen (keywords + LLM) running on raw text.
    If it suspects a sensitive issue, case goes to human review even if chosen category is not sensitive.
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
            "1. Women safety, harassment, stalking, assault, domestic violence\n"
            "2. Child safety, abuse, child labour, missing minor, exploitation\n"
            "3. Physical threats, violence, extortion, weapons, immediate safety danger\n"
            "4. Exposed live electrical wires or electrocution hazard\n"
            "5. Confidential medical access, HIV/mental health stigma, self-harm\n"
            "6. Bribery/corruption/whistleblower retaliation requiring identity hiding\n\n"
            f"Raw complaint text:\n{text}"
        )
        parsed, model_used = generate_structured(
            prompt=prompt,
            response_schema=_SafetyScreenLLM,
            system_instruction="Be conservative: when in doubt about safety or harassment, set suspected_sensitive=true.",
            temperature=0.0,
        )
        llm_flagged = bool(parsed.suspected_sensitive)
        llm_reason = parsed.reason
    except AIServiceError as exc:
        ai_failed = True
        llm_reason = f"Safety screen LLM unavailable: {exc}"

    suspected = bool(keyword_hits) or llm_flagged
    reasons = []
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
