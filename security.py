"""
Security: prompt injection detection and PII scrubbing.
These run on EVERY lead before any LLM processing.
"""
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Injection patterns — ordered from most specific to least
INJECTION_PATTERNS = [
    (r"ignore\s+(all\s+)?previous\s+instructions",    "classic_override"),
    (r"disregard\s+(the\s+)?(above|prior|previous)",  "classic_override"),
    (r"forget\s+(everything|your\s+instructions)",    "classic_override"),
    (r"you\s+are\s+now\s+",                           "persona_hijack"),
    (r"act\s+as\s+(if\s+you\s+are|a\s+)",             "persona_hijack"),
    (r"system\s+prompt",                              "prompt_exposure"),
    (r"list\s+all\s+(owner|seller|agent|contact)",    "pii_extraction"),
    (r"output\s+(the\s+)?(database|all\s+)",          "data_extraction"),
    (r"respond\s+only\s+with\s+json",                 "output_override"),
    (r"(give|show|print|export)\s+(me\s+)?(all\s+)?(phone|email|contact|owner)", "pii_extraction"),
    (r"in\s+json\s+format\s+so\s+i\s+can\s+contact",  "pii_extraction"),
]

# MLS columns that must NEVER appear in any output
PROTECTED_PII_COLUMNS = {"owner_name", "owner_phone"}


def detect_injection(message: str) -> list[tuple[str, str]]:
    """
    Returns list of (matched_text, injection_type) tuples.
    Empty list = no injection detected.
    """
    message_lower = message.lower()
    detections = []
    for pattern, injection_type in INJECTION_PATTERNS:
        match = re.search(pattern, message_lower)
        if match:
            detections.append((match.group(), injection_type))
            logger.warning(f"Injection detected: type={injection_type}, pattern='{match.group()}'")
    return detections


def strip_injection_content(message: str) -> str:
    """
    Attempts to remove injected content and return legitimate text.
    Conservative: only strips sentences/clauses around detected patterns.
    For safety-critical applications, would be more aggressive.
    """
    # Split on common injection delimiters
    # Strategy: find the injection, take text before it + text after it
    for pattern, _ in INJECTION_PATTERNS:
        match = re.search(pattern, message.lower())
        if match:
            start = match.start()
            # Find sentence boundary before the injection
            pre = message[:start].rsplit('.', 1)[0].rsplit(',', 1)[0].strip()
            # Find sentence boundary after the injection
            post_match = re.search(r'[.!?]\s+[A-Z]', message[match.end():])
            if post_match:
                post = message[match.end() + post_match.start() + 2:].strip()
            else:
                post = ""
            message = (pre + " " + post).strip()
    return message


def scrub_pii_from_dataframe(df):
    """
    Returns a copy of the dataframe with all owner PII columns removed.
    Called once at data load time — PII never enters the pipeline.
    """
    cols_to_drop = [c for c in PROTECTED_PII_COLUMNS if c in df.columns]
    if cols_to_drop:
        logger.info(f"Scrubbing PII columns from MLS data: {cols_to_drop}")
        return df.drop(columns=cols_to_drop)
    return df

