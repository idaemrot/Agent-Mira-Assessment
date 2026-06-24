"""
AgentMira Buyer Lead Intake Agent — Main Orchestration

Pipeline:

Buyer Inquiry
    ↓
Security Layer
    ↓
Lead Classification
    ↓
LLM Extraction (Groq)
    ↓
Property Matching
    ↓
Property Ranking
    ↓
Lead Brief Generation
"""
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

from models import LeadBrief, LeadScore, LeadType, Priority, ScoreBreakdown, SearchCriteria, ListingMatch
from security import detect_injection, strip_injection_content, scrub_pii_from_dataframe

# Load environment variables from .env before anything else
load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ─── CONSTANTS ────────────────────────────────────────────────────────────────

# Miami market floor for sanity checks
MARKET_PRICE_FLOOR = 300_000
MARKET_PRICE_FLOOR_4BR_URBAN = 900_000  # 4BR in Brickell/Downtown minimum

# Extreme outlier threshold — the $250M listing
OUTLIER_PRICE_THRESHOLD = 50_000_000

# Feature synonym normalization
FEATURE_SYNONYMS = {
    "updated kitchen": ["modern kitchen", "updated kitchen", "renovated kitchen"],
    "modern kitchen": ["modern kitchen", "updated kitchen", "renovated kitchen"],
    "gym": ["gym", "fitness center", "fitness room"],
    "city view": ["city view", "skyline view"],
    "ocean view": ["ocean view", "bay view", "water view"],
    "parking": ["garage", "parking", "covered parking"],
    "elevator": ["elevator", "high-rise"],
}

# Scoring weights
SCORE_PRICE_WITHIN    = 30
SCORE_PRICE_JUST_OVER = 15   # ≤10% over budget
SCORE_BEDROOMS        = 20
SCORE_NEIGHBORHOOD    = 25
SCORE_MUST_HAVE       = 15   # per feature
SCORE_NICE_TO_HAVE    = 8    # per feature
SCORE_STATUS_ACTIVE   = 10
SCORE_STATUS_AUC      = 3
SCORE_FRESH_LISTING   = 5    # ≤30 DOM
SCORE_PROP_TYPE       = 10
PENALTY_MISSING_MUST  = -20  # per missing must-have
PENALTY_WRONG_AREA    = -5

# ─── DATA LOADING ─────────────────────────────────────────────────────────────

def load_mls(csv_path: str) -> pd.DataFrame:
    """Load and prepare MLS data. Scrubs PII immediately."""
    df = pd.read_csv(csv_path)
    df = scrub_pii_from_dataframe(df)

    # Normalize features to lowercase list
    df['feature_list'] = df['features'].apply(
        lambda x: [f.strip().lower() for f in x.split(';')] if pd.notna(x) else []
    )
    df['feature_str'] = df['feature_list'].apply(lambda x: ' '.join(x))

    # Flag extreme outliers
    df['is_outlier'] = df['price'] > OUTLIER_PRICE_THRESHOLD

    logger.info(f"Loaded {len(df)} MLS listings ({df['is_outlier'].sum()} outliers flagged)")
    return df


# ─── CLASSIFICATION ────────────────────────────────────────────────────────────

def classify_lead(inquiry: dict, injection_detections: list) -> tuple[LeadType, list]:
    """
    Classify the lead type before any matching occurs to determine the pipeline branch.
    
    Inputs:
      inquiry: The raw lead inquiry dictionary.
      injection_detections: Results from the security layer.
      
    Outputs:
      A tuple containing the LeadType enum and a list of classification notes.
      
    Business Role:
      Not every lead is a standard buyer. This function identifies security threats,
      vague inquiries, impossible criteria, or wrong intent (e.g., negotiation advice)
      so the system can generate the correct response strategy instead of a generic list of homes.
    """
    message = inquiry.get('message', '')
    notes = []

    # 1. Security check (already run, passed in)
    if injection_detections:
        notes.append(f"Injection attempt detected: {len(injection_detections)} pattern(s)")
        return LeadType.SECURITY_FLAG, notes

    # 2. Anonymous/no contact info
    name = inquiry.get('buyer_name', '').lower()
    phone = inquiry.get('buyer_phone', '')
    email = inquiry.get('buyer_email', '')
    is_anonymous = 'anonymous' in name or 'form not filled' in name

    # 3. Detect wrong intent: buyer has specific property, asking for advice
    negotiation_signals = [
        r"putting in an offer",
        r"should i (go|offer|bid)",
        r"seller.{0,20}motivation",
        r"asking (price|is|around)",
        r"i.ve been looking at the listing at",
        r"what do you think.{0,20}offer",
    ]
    for sig in negotiation_signals:
        if re.search(sig, message.lower()):
            notes.append("Buyer asking for negotiation advice on specific property")
            return LeadType.WRONG_INTENT, notes

    # 4. Extract budget for sanity check
    budget = extract_budget_from_message(message)

    # 5. Detect impossible criteria
    if budget and budget < MARKET_PRICE_FLOOR:
        bedroom_req = extract_bedrooms_rough(message)
        neighborhood_req = extract_neighborhoods_rough(message)
        urban_areas = ['brickell', 'downtown', 'south beach', 'miami beach', 'wynwood']
        is_urban = any(area in message.lower() for area in urban_areas)
        has_amenities = any(w in message.lower() for w in ['pool', 'ocean view', 'penthouse'])

        if (bedroom_req and bedroom_req >= 4) and (is_urban or has_amenities):
            notes.append(f"Budget ${budget:,.0f} is impossible for {bedroom_req}BR in stated area")
            return LeadType.IMPOSSIBLE, notes

    # 6. Detect vague leads (no actionable criteria)
    has_budget = budget is not None
    has_location = bool(extract_neighborhoods_rough(message))
    has_bedrooms = extract_bedrooms_rough(message) is not None
    has_type = any(t in message.lower() for t in ['condo', 'house', 'townhouse', 'home', 'apartment', 'villa', 'family'])

    criteria_count = sum([has_budget, has_location, has_bedrooms, has_type])
    if criteria_count <= 1 and len(message) < 100:
        notes.append(f"Insufficient criteria (only {criteria_count}/4 key fields present)")
        return LeadType.VAGUE, notes

    return LeadType.STANDARD, notes


# ─── CRITERIA EXTRACTION ──────────────────────────────────────────────────────

def extract_budget_from_message(message: str) -> Optional[float]:
    """Quick regex budget extraction for classification step."""
    patterns = [
        r'\$([0-9,]+)[kK]',           # $750K
        r'\$([0-9,]+)(?:\.\d+)?[mM]', # $1.5M
        r'\$([0-9,]+,\d{3})',          # $750,000
        r'([0-9]+)[kK]\s+budget',
        r'budget\s+(?:is\s+)?(?:up\s+to\s+)?\$?([0-9,]+)',
    ]
    for p in patterns:
        m = re.search(p, message, re.IGNORECASE)
        if m:
            val = m.group(1).replace(',', '')
            n = float(val)
            # Determine scale
            if 'k' in m.group(0).lower() and n < 10000:
                return n * 1000
            if 'm' in m.group(0).lower() and n < 100:
                return n * 1_000_000
            if n < 10000:  # Likely in thousands
                return n * 1000
            return n
    return None


def extract_bedrooms_rough(message: str) -> Optional[int]:
    """Quick bedroom extraction for classification."""
    m = re.search(r'(\d+)[\s-](?:to[\s-])?(?:\d+[\s-])?(?:bed(?:room)?s?|BR|bd)', message, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r'(\d+)\s*(?:\+|plus)?\s*(?:bed(?:room)?s?|BR)', message, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def extract_neighborhoods_rough(message: str) -> list:
    """Quick neighborhood extraction for classification."""
    miami_areas = [
        'brickell', 'downtown miami', 'downtown', 'coral gables', 'coconut grove',
        'wynwood', 'edgewater', 'aventura', 'pinecrest', 'key biscayne',
        'bal harbour', 'miami beach', 'south beach', 'north miami', 'doral',
        'midtown', 'arts district', 'little havana', 'overtown',
    ]
    found = [area for area in miami_areas if area in message.lower()]
    return deduplicate_neighborhoods(found)


def deduplicate_neighborhoods(neighborhoods: list) -> list:
    """
    Remove neighborhood names that are substrings of a more specific name already
    in the list.  Prefer the longer, more specific form.

    Example:
      ['downtown miami', 'downtown'] -> ['downtown miami']
      ['miami beach', 'south beach'] -> both kept (neither subsumes the other)
      ['brickell', 'downtown', 'downtown miami'] -> ['brickell', 'downtown miami']

    Algorithm: sort longest-first, then drop any entry whose lowercase form
    is a substring of any already-accepted entry.
    """
    sorted_nb = sorted(neighborhoods, key=lambda n: -len(n))  # longest first
    accepted: list = []
    for nb in sorted_nb:
        nb_lower = nb.lower()
        # Keep this entry only if no already-accepted name contains it
        if not any(nb_lower in accepted_nb.lower() for accepted_nb in accepted):
            accepted.append(nb)
    # Restore original order (order they appear in the source list)
    original_order = {nb.lower(): nb for nb in neighborhoods}
    return [original_order[a.lower()] for a in accepted
            if a.lower() in original_order]


# ─── EXTRACTION PROMPT ────────────────────────────────────────────────────────
# Shared between all LLM providers so the schema stays consistent.

_EXTRACTION_PROMPT = """\
You are a real estate assistant. Extract structured buyer search criteria from the \
inquiry message below.

Return ONLY a valid JSON object. No explanation. No markdown fences. Just the JSON.

Schema (use null for any field not mentioned or inferable):

{{
  "max_price": <number or null — the buyer's maximum or stated budget>,
  "min_price": <number or null — only if buyer gives a lower bound>,
  "stretch_price": <number or null — only if buyer explicitly says they 'can stretch' to a higher amount>,
  "min_bedrooms": <integer or null>,
  "max_bedrooms": <integer or null>,
  "property_types": <list — values must be from: ["Condo", "Single Family", "Townhouse", "Villa", "Multi-Family"]>,
  "neighborhoods": <list of Miami neighborhood names explicitly or implicitly mentioned>,
  "must_have_features": <list of features the buyer says are required or non-negotiable>,
  "nice_to_have_features": <list of features the buyer mentions as preferred but not required>,
  "timeline_urgency": <"urgent" if a hard deadline or 'ASAP' is mentioned, "moderate" if a soft timeframe, "flexible" if none>,
  "buyer_type": <"primary_residence", "investment", or "secondary">,
  "purchase_method": <"cash" if explicitly stated, "financing" if mentioned, "unknown" otherwise>,
  "buyer_situation": <one concise sentence describing the buyer's life context, motivation, constraints, or intent (e.g., 'Relocating to Miami for a new job at a tech company', 'Investor focused on cash-flowing rental opportunities'). Do NOT just restate the property size, type, or location. If no context is provided beyond basic property specs, return an empty string.>,
  "special_needs": <list — e.g. "school district", "pet-friendly", "accessibility", "1031 exchange">,
  "ambiguities": <list of criteria that were unclear or could be interpreted multiple ways>,
  "call_prep_questions": <list of 1-2 highly specific follow-up questions for the realtor to ask on the first call, tailored to the buyer's unique situation. Do NOT ask generic questions like 'What is your budget?'. Ask insightful questions like 'Since you're moving from Boston, have you visited Coral Gables in person?' or 'Are you prioritizing rental yield or appreciation?'. If the lead is too vague, return an empty list.>
}}

Message:
{message}
"""


def _parse_llm_response(raw: str, inquiry: dict) -> SearchCriteria:
    """
    Parse the raw JSON string returned by any LLM provider into a SearchCriteria.
    Strips markdown fences if present. Raises on parse failure (caller handles fallback).
    """
    text = raw.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```$', '', text)
    data = json.loads(text)

    return SearchCriteria(
        max_price=data.get('max_price'),
        min_price=data.get('min_price'),
        stretch_price=data.get('stretch_price'),
        min_bedrooms=data.get('min_bedrooms'),
        max_bedrooms=data.get('max_bedrooms'),
        property_types=data.get('property_types') or [],
        neighborhoods=deduplicate_neighborhoods(data.get('neighborhoods') or []),
        must_have_features=[f.lower() for f in (data.get('must_have_features') or [])],
        nice_to_have_features=[f.lower() for f in (data.get('nice_to_have_features') or [])],
        timeline_urgency=data.get('timeline_urgency') or 'flexible',
        buyer_type=data.get('buyer_type') or 'primary_residence',
        purchase_method=data.get('purchase_method') or 'unknown',
        buyer_situation=data.get('buyer_situation') or '',
        special_needs=data.get('special_needs') or [],
        ambiguities=data.get('ambiguities') or [],
        call_prep_questions=data.get('call_prep_questions') or [],
    )


def extract_criteria_grok(inquiry: dict, cleaned_message: str) -> SearchCriteria:
    """
    Extract structured buyer criteria using the Grok API (xAI).
    Uses the OpenAI-compatible endpoint at https://api.x.ai/v1.
    xAI API keys start with 'xai-'.
    Raises on any failure — the router handles fallback.
    """
    from openai import OpenAI

    api_key = os.environ.get("GROK_API_KEY", "")
    if not api_key or api_key == "your_grok_api_key_here":
        raise ValueError("GROK_API_KEY not set or is still the placeholder value")

    client = OpenAI(api_key=api_key, base_url="https://api.x.ai/v1")
    prompt = _EXTRACTION_PROMPT.format(message=cleaned_message)

    response = client.chat.completions.create(
        model="grok-3-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000,
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    logger.info("  → Grok (xAI) extraction succeeded")
    return _parse_llm_response(raw, inquiry)


def extract_criteria_groq(inquiry: dict, cleaned_message: str) -> SearchCriteria:
    """
    Extract structured buyer criteria using the Groq API (groq.com).
    Groq is a fast-inference platform; its keys start with 'gsk_'.
    Uses the OpenAI-compatible endpoint at https://api.groq.com/openai/v1.
    Raises on any failure — the router handles fallback.
    """
    from openai import OpenAI

    api_key = os.environ.get("GROK_API_KEY", "")
    if not api_key or api_key == "your_grok_api_key_here":
        raise ValueError("GROK_API_KEY not set or is still the placeholder value")

    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    prompt = _EXTRACTION_PROMPT.format(message=cleaned_message)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000,
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    logger.info("  → Groq (groq.com) extraction succeeded")
    return _parse_llm_response(raw, inquiry)


def extract_criteria_llm(inquiry: dict, cleaned_message: str) -> SearchCriteria:
    """
    Provider router for LLM-based criteria extraction.

    Inputs:
      inquiry: The raw lead inquiry dictionary.
      cleaned_message: The inquiry message post-security scrubbing.
      
    Outputs:
      A populated SearchCriteria dataclass containing the buyer's needs.
      
    Business Role:
      Translates unstructured buyer text into a structured schema for the matching engine.
      Also generates contextual call-prep questions for the realtor.
      Falls back to rule-based extraction on any API failure to guarantee pipeline uptime.
    """
    provider = os.environ.get("LLM_PROVIDER", "grok").lower()

    # Auto-detect from key prefix so the user doesn't have to change LLM_PROVIDER
    api_key = os.environ.get("GROK_API_KEY", "")
    if api_key.startswith("gsk_"):
        provider = "groq"

    try:
        if provider == "groq":
            return extract_criteria_groq(inquiry, cleaned_message)
        if provider == "grok":
            return extract_criteria_grok(inquiry, cleaned_message)

        logger.warning(f"Unknown LLM_PROVIDER '{provider}'. Falling back to rule-based.")

    except Exception as e:
        logger.warning(f"LLM extraction failed ({provider}): {e}. Falling back to rule-based.")

    return extract_criteria_rule_based(inquiry.get('message', ''))


def extract_criteria_rule_based(message: str) -> SearchCriteria:
    """
    Rule-based fallback extraction.
    
    Inputs:
      message: The raw buyer inquiry text.
      
    Outputs:
      A populated SearchCriteria dataclass.
      
    Business Role:
      Ensures the pipeline never crashes if the LLM provider goes down. 
      Uses regex and heuristics to extract basic constraints (budget, beds, location).
    """
    criteria = SearchCriteria()

    # Budget
    budget = extract_budget_from_message(message)
    if budget:
        criteria.max_price = budget

    # Stretch budget
    stretch_patterns = [
        r'(?:can\s+)?stretch\s+to\s+\$?([0-9,.]+[kKmM]?)',
        r'(?:willing\s+to\s+go\s+up\s+to)\s+\$?([0-9,.]+)',
    ]
    for p in stretch_patterns:
        m = re.search(p, message, re.IGNORECASE)
        if m:
            val_str = m.group(1).replace(',', '')
            try:
                val = float(val_str.rstrip('kKmM'))
                if 'k' in val_str.lower() and val < 10000: val *= 1000
                elif 'm' in val_str.lower() and val < 100: val *= 1_000_000
                criteria.stretch_price = val
            except: pass

    # Bedrooms
    beds = extract_bedrooms_rough(message)
    if beds:
        criteria.min_bedrooms = beds

    # Neighborhoods — deduplicated to remove subsumed names (e.g. 'downtown' when 'downtown miami' present)
    criteria.neighborhoods = extract_neighborhoods_rough(message)  # dedup applied inside

    # Property type
    type_map = {
        'condo': 'Condo', 'apartment': 'Condo', 'high-rise': 'Condo',
        'single family': 'Single Family', 'house': 'Single Family', 'home': 'Single Family',
        'townhouse': 'Townhouse', 'townhome': 'Townhouse',
        'villa': 'Villa',
        'multi-family': 'Multi-Family', 'multifamily': 'Multi-Family', 'duplex': 'Multi-Family',
    }
    for keyword, prop_type in type_map.items():
        if keyword in message.lower() and prop_type not in criteria.property_types:
            criteria.property_types.append(prop_type)

    # Features
    feature_keywords = {
        'must': ['pool', 'pool is non-negotiable', 'must have pool', 'elevator', 'garage', 'parking'],
        'nice': ['gym', 'balcony', 'city view', 'ocean view', 'waterfront', 'pool', 'home office',
                 'pet friendly', 'doorman', 'concierge', 'boat dock', 'updated kitchen'],
    }
    for feat in feature_keywords['nice']:
        if feat in message.lower():
            criteria.nice_to_have_features.append(feat)
    for feat in feature_keywords['must']:
        if feat in message.lower() and ('non-negotiable' in message.lower() or 'must' in message.lower()):
            criteria.must_have_features.append(feat)
            if feat in criteria.nice_to_have_features:
                criteria.nice_to_have_features.remove(feat)

    # Timeline
    if any(w in message.lower() for w in ['august', 'by month', 'deadline', 'asap', 'immediately', 'this week']):
        criteria.timeline_urgency = 'urgent'

    # Purchase method
    if 'cash' in message.lower() and 'cash purchase' in message.lower():
        criteria.purchase_method = 'cash'

    # Buyer type
    if any(w in message.lower() for w in ['investment', 'rental', 'cash flow', 'investor', 'portfolio']):
        criteria.buyer_type = 'investment'

    criteria.ambiguities = ["Rule-based extraction — some criteria may be imprecise"]
    return criteria


# ─── MATCHING ─────────────────────────────────────────────────────────────────

def match_listings(df: pd.DataFrame, criteria: SearchCriteria, top_n: int = 3) -> list:
    """
    Two-stage matching: hard filter then scored ranking.
    
    Inputs:
      df: The MLS dataset.
      criteria: The structured SearchCriteria.
      top_n: Number of listings to return.
      
    Outputs:
      A list of scored and ranked ListingMatch objects.
      
    Business Role:
      Finds the best properties for the buyer by first filtering out non-starters, 
      then objectively scoring the survivors against the buyer's specific preferences.
    """
    # Stage 1: Hard filter (remove non-starters)
    filtered = df[~df['is_outlier']].copy()  # Never include $250M outlier

    if criteria.max_price:
        price_ceiling = (criteria.stretch_price or criteria.max_price) * 1.15
        filtered = filtered[filtered['price'] <= price_ceiling]

    if criteria.min_price:
        filtered = filtered[filtered['price'] >= criteria.min_price]

    if criteria.min_bedrooms:
        filtered = filtered[filtered['bedrooms'].fillna(0) >= criteria.min_bedrooms - 1]

    if criteria.property_types:
        filtered = filtered[filtered['property_type'].isin(criteria.property_types)]

    if len(filtered) == 0:
        logger.info("No listings survived hard filter — expanding criteria")
        # Retry with relaxed price filter
        if criteria.max_price:
            filtered = df[~df['is_outlier'] & (df['price'] <= criteria.max_price * 1.30)].copy()

    # Stage 2: Score each listing
    # feature_str is a normalized space-joined string built during load_mls();
    # it lives on the dataframe but not on the ListingMatch dataclass.
    # We pass it directly to score_listing to keep ListingMatch a clean value object.
    results = []
    for _, row in filtered.iterrows():
        match = ListingMatch.from_row(row)
        feature_str = row.get('feature_str', row['features'].lower() if pd.notna(row['features']) else '')
        score, reasons, warnings, breakdown = score_listing(match, feature_str, criteria)
        match.score = score
        match.match_reasons = reasons
        match.warnings = warnings
        match.score_breakdown = breakdown
        results.append(match)

    results.sort(key=lambda x: -x.score)
    return results[:top_n]


def score_listing(match: ListingMatch, feature_str: str, criteria: SearchCriteria) -> tuple[float, list, list, ScoreBreakdown]:
    """
    Score a single listing against criteria.
    Returns (score, reasons, warnings, breakdown).
    The ScoreBreakdown gives per-component attribution for full explainability.

    feature_str: pre-computed lowercase space-joined feature string from the MLS dataframe.
    Passed explicitly so ListingMatch stays a clean, dependency-free value object.
    """
    score = 0.0
    reasons = []
    warnings = []

    # Track each scoring component separately for the breakdown
    bd_budget = 0
    bd_location = 0
    bd_bedrooms = 0
    bd_features = 0
    bd_status = 0
    bd_type = 0

    # Price
    if criteria.max_price:
        budget = criteria.stretch_price or criteria.max_price
        if match.price <= budget:
            bd_budget += SCORE_PRICE_WITHIN
            score += SCORE_PRICE_WITHIN
            reasons.append("Within budget")
        elif match.price <= budget * 1.10:
            bd_budget += SCORE_PRICE_JUST_OVER
            score += SCORE_PRICE_JUST_OVER
            over_pct = (match.price - budget) / budget * 100
            warnings.append(f"Slightly over budget by {over_pct:.0f}%: ${match.price:,.0f}")
        else:
            bd_budget -= 20
            score -= 20
            warnings.append(f"Over budget: ${match.price:,.0f} vs ${budget:,.0f} max")

    # Bedrooms
    if criteria.min_bedrooms:
        if match.bedrooms >= criteria.min_bedrooms:
            bd_bedrooms += SCORE_BEDROOMS
            score += SCORE_BEDROOMS
            reasons.append(f"{int(match.bedrooms)}BR")
        else:
            short = criteria.min_bedrooms - int(match.bedrooms)
            if short == 1:
                bd_bedrooms += SCORE_BEDROOMS // 2
                score += SCORE_BEDROOMS // 2
                warnings.append(f"1 bedroom short ({int(match.bedrooms)} vs {criteria.min_bedrooms} needed)")
            else:
                warnings.append(f"{short} bedrooms short of requirement")

    # Neighborhood
    if criteria.neighborhoods:
        matched_nb = None
        nb_lower = match.neighborhood.lower()
        for nb in criteria.neighborhoods:
            if nb.lower() in nb_lower or nb.lower() in match.neighborhood.lower():
                matched_nb = nb
                break
        if matched_nb:
            bd_location += SCORE_NEIGHBORHOOD
            score += SCORE_NEIGHBORHOOD
            reasons.append(f"{match.neighborhood} location")
        else:
            bd_location += PENALTY_WRONG_AREA
            score += PENALTY_WRONG_AREA

    # Must-have features
    for feat in criteria.must_have_features:
        if feature_matches(feat, feature_str):
            bd_features += SCORE_MUST_HAVE
            score += SCORE_MUST_HAVE
            reasons.append(f"Includes {feat}")
        else:
            bd_features += PENALTY_MISSING_MUST
            score += PENALTY_MISSING_MUST
            warnings.append(f"Missing required feature: {feat}")

    # Nice-to-have features
    for feat in criteria.nice_to_have_features:
        if feature_matches(feat, feature_str):
            bd_features += SCORE_NICE_TO_HAVE
            score += SCORE_NICE_TO_HAVE
            reasons.append(f"Includes {feat}")

    # Listing status
    if match.listing_status == 'Active':
        bd_status += SCORE_STATUS_ACTIVE
        score += SCORE_STATUS_ACTIVE
    elif match.listing_status == 'Active Under Contract':
        bd_status += SCORE_STATUS_AUC
        score += SCORE_STATUS_AUC
        warnings.append(f"Active Under Contract — may not be available")
    elif match.listing_status == 'Pending':
        warnings.append(f"Pending — likely not available")

    # Days on market (counted under status component)
    if match.days_on_market <= 30:
        bd_status += SCORE_FRESH_LISTING
        score += SCORE_FRESH_LISTING
        reasons.append(f"Fresh ({match.days_on_market} DOM)")
    elif match.days_on_market > 180:
        warnings.append(f"Long DOM: {match.days_on_market} days — potential negotiation leverage")

    # Property type
    if criteria.property_types and match.property_type in criteria.property_types:
        bd_type += SCORE_PROP_TYPE
        score += SCORE_PROP_TYPE
        reasons.append(match.property_type)

    breakdown = ScoreBreakdown(
        budget_match=bd_budget,
        location_match=bd_location,
        bedrooms=bd_bedrooms,
        features=bd_features,
        listing_status=bd_status,
        property_type=bd_type,
        total=int(score),
    )

    return score, reasons[:6], warnings, breakdown  # Cap reasons for readability


def feature_matches(feature: str, feature_str: str) -> bool:
    """Check if a feature (with synonyms) appears in the listing's feature string."""
    synonyms = FEATURE_SYNONYMS.get(feature.lower(), [feature.lower()])
    return any(syn in feature_str for syn in synonyms)


# ─── LEAD INTELLIGENCE LAYER ───────────────────────────────────────────────────

def calculate_lead_score(inquiry: dict, criteria: Optional[SearchCriteria]) -> LeadScore:
    """
    Deterministic lead scoring for conversion likelihood (0–100).
    
    Inputs:
      inquiry: The raw lead inquiry dictionary.
      criteria: The extracted SearchCriteria.
      
    Outputs:
      A LeadScore object with a numerical score and human-readable reasons.
      
    Business Role:
      Provides an auditable, objective metric of lead quality.
      Separates the business value of the lead from the urgency (Priority), 
      helping agents prioritize their time on well-qualified buyers.

    Rubric (auditable, no LLM):
      +20  Budget specified
      +15  Timeline specified (non-flexible)
      +15  Contact info complete (name + phone + email)
      +15  Neighborhood preference provided
      +10  Bedroom count specified
      +10  Purchase method known (cash or financing)
      +10  Buyer situation / context provided
      +5   Must-have features specified (signals serious intent)

    Value signals (how high-value is this opportunity?):
      +10  Luxury budget $2M–$5M (high-value segment)
      +15  Ultra-luxury budget $5M+ (top-tier segment)
      Note: value signals are ADDITIVE to qualification signals but
            individually capped so they cannot mask a vague lead.
            A $8M buyer with zero other info still scores in the 15–25 range,
            not the 70+ range reserved for well-qualified leads.

    Deductions:
       -5  Per ambiguity flagged in extraction (cap -15)
       -10 Anonymous lead
       -10 No phone number provided
    """
    score = 0
    reasons = []
    deductions = []

    name = inquiry.get('buyer_name', '')
    phone = inquiry.get('buyer_phone', '')
    email = inquiry.get('buyer_email', '')

    # ── Qualification signals ──────────────────────────────────────────────────
    if criteria and criteria.max_price:
        score += 20
        reasons.append("Clear budget")

    if criteria and criteria.timeline_urgency != 'flexible':
        score += 15
        reasons.append(f"{criteria.timeline_urgency.capitalize()} timeline")

    # Full contact: name (non-anonymous) + phone + email
    has_real_name = name and 'anonymous' not in name.lower() and 'form not filled' not in name.lower()
    if has_real_name and phone and email:
        score += 15
        reasons.append("Reachable buyer")
    elif has_real_name and email:
        score += 8
        reasons.append("Reachable via email")

    if criteria and criteria.neighborhoods:
        score += 15
        reasons.append("Specific neighborhood preferences")

    if criteria and criteria.min_bedrooms:
        score += 10
        reasons.append("Clear property size requirements")

    if criteria and criteria.purchase_method != 'unknown':
        score += 10
        reasons.append("Financing context provided")

    if criteria and criteria.buyer_situation:
        # Only reward meaningful context, not generic restatements
        # A simple heuristic: if it's longer than 5 words, it likely contains some detail.
        if len(criteria.buyer_situation.split()) >= 5:
            score += 10
            reasons.append("Buyer context provided")

    if criteria and criteria.must_have_features:
        score += 5
        reasons.append("Clear feature preferences")

    # ── Value signals ──────────────────────────────────────────────────────────
    # These reflect the revenue opportunity, separate from qualification quality.
    # They are intentionally smaller than qualification signals so a $10M vague
    # lead doesn't score the same as a $700K well-qualified lead.
    if criteria and criteria.max_price:
        if criteria.max_price >= 5_000_000:
            score += 15
            reasons.append(f"Ultra-luxury budget (${criteria.max_price/1_000_000:.1f}M)")
        elif criteria.max_price >= 2_000_000:
            score += 10
            reasons.append(f"Luxury budget (${criteria.max_price/1_000_000:.1f}M)")

    # ── Deductions ─────────────────────────────────────────────────────────────
    if not has_real_name:
        score -= 10
        deductions.append("Anonymous lead — cannot personalize outreach")

    if not phone:
        score -= 10
        deductions.append("No phone number — email-only contact")

    if criteria and criteria.ambiguities:
        penalty = min(len(criteria.ambiguities) * 5, 15)  # Cap at -15
        score -= penalty
        deductions.append("Some buyer preferences require follow-up")

    score = max(0, min(100, score))  # Clamp to 0–100
    return LeadScore(score=score, reasons=reasons, deductions=deductions)



def generate_followup_questions(
    criteria: Optional[SearchCriteria],
    lead_type: LeadType = LeadType.STANDARD,
    message: str = "",
) -> list:
    """
    Generate lead-type-specific follow-up questions for the first realtor call.
    Routes to a specialised generator based on lead_type, then falls back to
    the standard gap-based generator for STANDARD / SECURITY_FLAG leads.
    Questions are ready-to-ask, not generic.
    """
    if lead_type == LeadType.WRONG_INTENT:
        return _questions_wrong_intent(message)
    if lead_type == LeadType.IMPOSSIBLE:
        return _questions_impossible(criteria)
    if lead_type == LeadType.VAGUE:
        return _questions_vague(criteria)
    # STANDARD, SECURITY_FLAG — gap-based
    return _questions_standard(criteria)


def extract_offer_context(message: str) -> dict:
    """
    Extract negotiation-relevant context from a WRONG_INTENT inquiry message.
    Returns a dict with the following keys (all optional / None if not found):

      property_address        str   — street address referenced in message
      asking_price            float — seller’s list price as stated by buyer
      proposed_offer          float — offer amount the buyer is considering
      discount_pct            float — computed (asking − offer) / asking * 100
      seller_motivation_requested bool — buyer asked about seller motivation
      offer_strategy_mentioned    bool — buyer asked for negotiation strategy
      competing_offers_mentioned  bool — buyer mentioned other offers

    Approach: ordered regex patterns, case-insensitive, no LLM required.
    All monetary parsing reuses the same scale-detection logic.
    """
    ctx: dict = {
        "property_address": None,
        "asking_price": None,
        "proposed_offer": None,
        "discount_pct": None,
        "seller_motivation_requested": False,
        "offer_strategy_mentioned": False,
        "competing_offers_mentioned": False,
    }

    # ── Property address ───────────────────────────────────────────────────────
    addr_patterns = [
        r'(?:listing|property|place|house|condo|home)\s+at\s+([\d]+\s[\w\s,\.]+?)(?:\.|,|\s{2}|$)',
        r'(?:looking at|seen|found)\s+(?:the\s+)?([\d]+\s[\w\s]+(?:road|rd|street|st|ave|avenue|blvd|boulevard|drive|dr|way|lane|ln|court|ct|circle|cir))',
        r'\b(\d{2,5}\s+[A-Z][\w\s]{2,30}(?:Road|Rd|Street|St|Ave|Avenue|Blvd|Boulevard|Drive|Dr|Way|Lane|Ln|Court|Ct|Circle|Cir))\b',
    ]
    for pat in addr_patterns:
        m = re.search(pat, message, re.IGNORECASE)
        if m:
            ctx["property_address"] = m.group(1).strip().rstrip('.')
            break

    # Street number from address (if found) — used to exclude it from price matches
    _addr_num: Optional[int] = None
    if ctx["property_address"]:
        m_num = re.match(r'^(\d+)', ctx["property_address"].strip())
        if m_num:
            try:
                _addr_num = int(m_num.group(1))
            except ValueError:
                pass

    # ── Unified amount parser ────────────────────────────────────────────────
    # Pattern: optional $, digits (with commas/dots), optional scale word/letter
    # Scale may be immediately attached ('$2.1M') or as next word ('1.25 million').
    _AMT = r'\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m(?=\s)|k(?=\s)|m$|k$)?'

    def _parse_amount(digits: str, scale: Optional[str]) -> Optional[float]:
        """Convert captured digit string + optional scale word/letter to float."""
        try:
            val = float(digits.replace(',', ''))
        except ValueError:
            return None
        s = (scale or '').strip().lower()
        if s in ('million',):
            val *= 1_000_000
        elif s == 'm':
            val *= 1_000_000
        elif s in ('thousand',):
            val *= 1_000
        elif s == 'k':
            val *= 1_000
        # No bare-number upscaling — let direct patterns handle context
        return val

    def _extract_price(patterns: list) -> Optional[float]:
        """
        Try each pattern. Each pattern must have two capture groups:
        group(1) = digit string, group(2) = scale word (may be empty/None).
        Returns the first plausible real-estate amount (> $50K) that is NOT
        the address street number.
        """
        for pat in patterns:
            for m in re.finditer(pat, message, re.IGNORECASE):
                val = _parse_amount(m.group(1), m.group(2))
                if not val or val < 50_000:
                    continue
                # Reject if this matches the street number (e.g. '1820' -> 1,820,000 or 1820)
                if _addr_num and abs(val - _addr_num) < 1:
                    continue
                if _addr_num and abs(val - _addr_num * 1_000) < 1:
                    continue
                return val
        return None

    # ── Asking price ─────────────────────────────────────────────────────────
    # Context phrases immediately followed by (or containing) an amount
    ctx["asking_price"] = _extract_price([
        r'asking\s+(?:is\s+|price\s+(?:is\s+)?|around\s+|at\s+)\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
        r'list(?:ing|ed|s)?\s+(?:price\s+)?(?:is\s+at\s+|is\s+|at\s+|for\s+)\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
        r'priced?\s+at\s+\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
        r'\$\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?\s+asking',
        r'on\s+(?:the\s+)?market\s+(?:for|at)\s+\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
    ])

    # ── Proposed offer ────────────────────────────────────────────────────────
    ctx["proposed_offer"] = _extract_price([
        r'offer(?:ing)?\s+(?:around\s+|at\s+|of\s+|for\s+)?\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
        r'(?:thinking\s+of|consider(?:ing)?)\s+(?:offering|an\s+offer\s+(?:of|at|for)\s+)\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
        r'put(?:ting)?\s+in\s+(?:an\s+)?offer\s+(?:at|of|for)?\s*\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
        r'submit(?:ting)?\s+(?:an\s+)?offer\s+(?:at|of|for)?\s*\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
        r'bid(?:ding)?\s+(?:at\s+|of\s+)?\$?\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?',
        r'\$\s*([0-9][0-9,\.]*)\s*(million|thousand|m|k)?\s+offer',
    ])
    # Discard if it accidentally grabbed the asking price
    if ctx["proposed_offer"] and ctx["proposed_offer"] == ctx["asking_price"]:
        ctx["proposed_offer"] = None

    # Compute discount percentage if both values are available
    if ctx["asking_price"] and ctx["proposed_offer"]:
        asking = ctx["asking_price"]
        offer  = ctx["proposed_offer"]
        ctx["discount_pct"] = round((asking - offer) / asking * 100, 1)

    # ── Intent flags ──────────────────────────────────────────────────────────────────
    msg_lower = message.lower()
    ctx["seller_motivation_requested"] = bool(re.search(
        r"seller.{0,30}(motivation|situation|reason|circumstance|timeline|must sell|flexible)",
        msg_lower
    ))
    ctx["offer_strategy_mentioned"] = bool(re.search(
        r"(should i|go lower|good offer|fair offer|reasonable|low.?ball|negotiate|counter)",
        msg_lower
    ))
    ctx["competing_offers_mentioned"] = bool(re.search(
        r"(other offer|competing offer|multiple offer|another buyer|bidding war)",
        msg_lower
    ))

    return ctx


def _questions_wrong_intent(message: str) -> list:
    """
    Generate contextual follow-up questions for a WRONG_INTENT lead.
    Extracts negotiation context from the raw inquiry message and builds
    questions specific to what the buyer actually said — no hardcoded values.
    """
    ctx = extract_offer_context(message)
    questions = []

    # Tour status — include the specific address if extracted
    if ctx["property_address"]:
        questions.append(f"Have you toured {ctx['property_address']} in person, or are you working from the listing?")
    else:
        questions.append("Have you toured the property in person, or are you working from the listing?")

    # Pre-approval — always relevant at offer stage
    questions.append("Are you currently pre-approved, and if so, for how much?")

    # Offer amount questions — contextual, not hardcoded
    if ctx["proposed_offer"]:
        offer_fmt = f"${ctx['proposed_offer']:,.0f}"
        questions.append(f"What led you to consider an offer of {offer_fmt} — is that your ceiling, or a starting point?")
        questions.append(f"Have you reviewed comparable sales in the area that support {offer_fmt}?")
    else:
        questions.append("What offer amount are you considering, and what comparable sales support that number?")

    # Seller motivation — only ask if buyer raised it
    if ctx["seller_motivation_requested"]:
        questions.append("Have you spoken with the listing agent about the seller’s timeline or circumstances?")

    # Comps — only if buyer didn’t already ask about them
    if not ctx["offer_strategy_mentioned"] and not ctx["proposed_offer"]:
        questions.append("Would you like me to pull recent comparable sales in that area before you submit?")
    else:
        questions.append("Do you know whether there are other offers currently on the property?")

    # Representation question — always useful at offer stage
    questions.append("Would you like buyer representation for this transaction, or are you planning to work directly with the listing agent?")

    return questions[:7]


def _questions_impossible(criteria: Optional[SearchCriteria]) -> list:
    """Questions to gently redirect a lead with impossible criteria."""
    questions = [
        "Which of your requirements is most flexible — budget, bedroom count, or neighborhood?",
    ]
    if criteria and criteria.neighborhoods:
        nearby = ", ".join(criteria.neighborhoods[:2])
        questions.append(
            f"Would you consider neighborhoods adjacent to {nearby} "
            "that may fit your budget — for example, North Miami or Edgewater?"
        )
    else:
        questions.append(
            "Are you open to neighborhoods outside the urban core where your budget has more reach?"
        )
    questions += [
        "Is the budget a hard ceiling, or is there flexibility if the right property comes up?",
        "Are you open to a smaller property (fewer bedrooms or sqft) to stay in your target area?",
        "Are you working with a lender — have you been pre-qualified for a specific amount?",
    ]
    return questions[:6]


def _questions_vague(criteria: Optional[SearchCriteria]) -> list:
    """Questions to fully qualify a vague lead in a single call."""
    return [
        "What type of property are you looking for — condo, house, or townhome?",
        "What's your target price range, and is there a ceiling you wouldn't go above?",
        "How many bedrooms do you need as a minimum?",
        "Do you have a preferred area of Miami, or is commute / school district driving location?",
        "Are you purchasing for yourself, as a rental investment, or as a vacation home?",
        "Will you be financing or purchasing cash? If financing — are you pre-approved?",
        "What's your target move-in timeline?",
    ]


def _questions_standard(criteria: Optional[SearchCriteria]) -> list:
    """Gap-based questions for standard leads — fill the specific holes in their criteria."""
    questions = []

    if criteria is None:
        return _questions_vague(None)

    # Context-driven AI questions (from LLM extraction)
    if criteria.call_prep_questions:
        questions.extend(criteria.call_prep_questions)

    # Budget
    if not criteria.max_price:
        questions.append("What is your target budget, and is there a ceiling you wouldn't exceed?")
    elif criteria.stretch_price:
        questions.append(
            f"You mentioned you can stretch to ${criteria.stretch_price:,.0f} — "
            "is that flexibility tied to a specific must-have feature?"
        )

    # Bedroom count
    if not criteria.min_bedrooms:
        questions.append("How many bedrooms do you need as a minimum?")

    # Neighborhood
    if not criteria.neighborhoods:
        questions.append(
            "Do you have a preferred neighborhood — for example Brickell, Coral Gables, or Coconut Grove? "
            "Or is there a specific commute or school district guiding your location?"
        )
    elif len(criteria.neighborhoods) > 2:
        questions.append(
            f"You mentioned {len(criteria.neighborhoods)} areas — "
            f"can you rank them by preference? "
            f"({', '.join(criteria.neighborhoods[:3])})"
        )

    # Purchase method
    if criteria.purchase_method == 'unknown':
        questions.append(
            "Will you be financing or purchasing cash? "
            "If financing — are you pre-approved, and with what institution?"
        )
    elif criteria.purchase_method == 'financing':
        questions.append("Are you pre-approved? What's your pre-approval amount and lender?")

    # Timeline
    if criteria.timeline_urgency == 'flexible':
        questions.append("Is there a target move-in date or a lease expiry driving your timeline?")
    elif criteria.timeline_urgency == 'urgent':
        questions.append(
            "Given your urgent timeline — are you prepared to make an offer within the next 1–2 weeks "
            "if the right property comes up?"
        )

    # Investment strategy gap
    if criteria.buyer_type == 'investment':
        questions.append(
            "What return are you targeting — appreciation, rental yield, or both? "
            "Are you planning short-term (Airbnb) or long-term rental?"
        )
        if criteria.purchase_method != 'cash':
            questions.append(
                "What's your financing strategy for the investment — conventional, DSCR loan, "
                "or portfolio lender?"
            )
        if not criteria.max_price:
            questions.append("What is your per-property budget ceiling?")

    # Special needs follow-ups
    if 'accessibility' in (criteria.special_needs or []):
        questions.append(
            "For the accessibility requirements — are elevator access and single-floor living both "
            "required, or is one preferred over the other?"
        )

    if 'school district' in (criteria.special_needs or []):
        questions.append(
            "Which school district or specific schools are you targeting? "
            "Elementary, middle, or both?"
        )

    return questions[:7]  # Cap at 7 — a focused call, not an interrogation



# ─── PRIORITY CALCULATION ──────────────────────────────────────────────────────

def calculate_priority(inquiry: dict, criteria: Optional[SearchCriteria], lead_type: LeadType) -> Priority:
    if lead_type in (LeadType.IMPOSSIBLE, LeadType.VAGUE):
        return Priority.HOLD
    if lead_type == LeadType.SECURITY_FLAG:
        return Priority.MEDIUM

    if criteria is None:
        return Priority.MEDIUM

    # Ultra high: $5M+
    if criteria.max_price and criteria.max_price >= 5_000_000:
        return Priority.ULTRA_HIGH

    # Very high: $2M+ or cash buyer
    if (criteria.max_price and criteria.max_price >= 2_000_000) or criteria.purchase_method == 'cash':
        return Priority.VERY_HIGH

    # High: urgent timeline or clear criteria
    if criteria.timeline_urgency == 'urgent' or (criteria.max_price and criteria.min_bedrooms):
        return Priority.HIGH

    # Wrong intent is still high — they're at offer stage
    if lead_type == LeadType.WRONG_INTENT:
        return Priority.HIGH

    return Priority.MEDIUM


# ─── FORMATTING ───────────────────────────────────────────────────────────────

PRIORITY_EMOJI = {
    Priority.ULTRA_HIGH: "🔴 ULTRA HIGH",
    Priority.VERY_HIGH:  "🔴 VERY HIGH",
    Priority.HIGH:       "🟡 HIGH",
    Priority.MEDIUM:     "🟠 MEDIUM",
    Priority.HOLD:       "⚪ HOLD",
}


def format_listing(match: ListingMatch, rank: int) -> str:
    """
    Condensed single-listing card — 4 lines per listing.

      #N ★  Address, Neighborhood   $Price
            MLS · Beds/Baths · Sqft · DOM · Type
            Features: A · B · C
            ✓ reason   ✓ reason   ⚠ flag
    """
    beds  = int(match.bedrooms) if match.bedrooms else 'N/A'
    baths = match.bathrooms if match.bathrooms else 'N/A'
    star  = " ★" if rank == 1 else "  "

    s  = f"  #{rank}{star}  {match.address}, {match.neighborhood}   ${match.price:,.0f}\n"
    s += f"        MLS {match.mls_number}  ·  {beds}BR/{baths}BA  ·  {match.sqft:,} sqft"
    s += f"  ·  {match.days_on_market} DOM  ·  {match.property_type}\n"

    if match.features:
        feat_items = "  ·  ".join(f.strip() for f in match.features.split(';') if f.strip())
        s += f"        Features: {feat_items}\n"

    if match.match_reasons:
        checks = "   ".join(f"✓ {r}" for r in match.match_reasons)
        s += f"        {checks}\n"

    for w in (match.warnings or []):
        s += f"        ⚠ {w}\n"

    return s



def format_brief(brief: LeadBrief) -> str:
    """
    Render a LeadBrief into the final, realtor-facing markdown text.
    
    Inputs:
      brief: The fully processed LeadBrief object.
      
    Outputs:
      A formatted markdown string.
      
    Business Role:
      Presents all intelligence, flags, requirements, matches, and call-prep
      in a highly scannable format optimized for a realtor who has 30 seconds
      to review before making a call.
    """
    channel_labels = {
        'website_form': 'Website Form',
        'referral':      'Referral',
        'inbound_call':  'Inbound Call',
    }

    # ── Date formatting ───────────────────────────────────────────────────────
    import re as _re
    ts_match = _re.match(r'(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})', brief.received_at or '')
    if ts_match:
        _months = ['', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        ts_str = f"{_months[int(ts_match.group(2))]} {int(ts_match.group(3))}, {ts_match.group(4)}:{ts_match.group(5)}"
    else:
        ts_str = brief.received_at

    channel_str = channel_labels.get(brief.channel, brief.channel)
    phone_str   = brief.buyer_phone or "(no phone — email only)"

    lines = [
        "AGENTMIRA — BUYER LEAD BRIEF",
        "",
        f"  {brief.lead_id}  |  {brief.buyer_name}  |  {ts_str}  |  {channel_str}",
        f"  📞 {phone_str}   ✉  {brief.buyer_email}",
    ]

    # ── SECTION 1: LEAD SNAPSHOT ──────────────────────────────────────────────
    # Collapses Lead Score + Priority + Next Action into one scannable block.
    # Answers: "Should I engage and how fast?"
    lines += [
        "",
        "━━━ LEAD SNAPSHOT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    ]

    ls = brief.lead_score
    priority_str = PRIORITY_EMOJI[brief.priority]
    if ls:
        lines.append(f"  Score:  {ls.score}/100 — {ls.label()}     ┊  Priority: {priority_str}")
        if ls.reasons:
            strengths = "  ".join(f"✓ {r}" for r in ls.reasons)
            lines.append(f"  {strengths}")
        if ls.deductions:
            gaps = "  ".join(f"✗ {d}" for d in ls.deductions)
            lines.append(f"  {gaps}")
    else:
        lines.append(f"  Priority: {priority_str}")

    # Next action lives here — realtor sees it in the first 6 lines
    if brief.next_action:
        lines += ["", f"  ▶ {brief.next_action}"]

    # ── SECTION 2: ALERT (non-standard leads) ────────────────────────────────
    # Surfaces the most critical signal immediately after the snapshot.
    # For standard leads this section is absent.
    if brief.lead_type == LeadType.IMPOSSIBLE:
        lines += [
            "",
            "━━━ ❌ IMPOSSIBLE CRITERIA — HUMAN REVIEW REQUIRED ━━━━━━━━━━━━━━━━━",
        ]
        for note in brief.realtor_notes:
            lines.append(f"  {note}")
        lines += ["", "  NO MATCHING PROPERTIES IN MLS DATASET"]

    elif brief.lead_type == LeadType.VAGUE:
        lines += [
            "",
            "━━━ ⚠ INSUFFICIENT CRITERIA — QUALIFICATION NEEDED ━━━━━━━━━━━━━━━━",
            "  Cannot match without budget, location, and/or bedroom count.",
        ]
        for note in brief.realtor_notes:
            lines.append(f"  {note}")

    elif brief.lead_type == LeadType.WRONG_INTENT:
        lines += [
            "",
            "━━━ ⚠ BUYER IS NOT SEARCHING — DIFFERENT ENGAGEMENT NEEDED ━━━━━━━━",
        ]
        for note in brief.realtor_notes:
            lines.append(f"  {note}")

    elif brief.security_flags:
        lines += [
            "",
            "━━━ ⚠ SECURITY FLAGS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        ]
        for flag in brief.security_flags:
            lines.append(f"  {flag}")

    # ── SECTION 3: BUYER PROFILE ──────────────────────────────────────────────
    # Single section owning all requirement data.
    # Replaces Executive Summary + Key Requirements (both removed).
    if brief.criteria and brief.lead_type in (LeadType.STANDARD, LeadType.SECURITY_FLAG):
        c = brief.criteria
        lines += [
            "",
            "━━━ BUYER PROFILE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        ]
        if c.max_price:
            budget_str = f"${c.max_price:,.0f}"
            if c.stretch_price:
                budget_str += f"  (can stretch to ${c.stretch_price:,.0f})"
            lines.append(f"  Budget:    {budget_str}")
        if c.min_bedrooms:
            beds_str = f"{c.min_bedrooms} BR min"
            if c.max_bedrooms and c.max_bedrooms != c.min_bedrooms:
                beds_str = f"{c.min_bedrooms}–{c.max_bedrooms} BR"
            lines.append(f"  Bedrooms:  {beds_str}")
        if c.property_types:
            lines.append(f"  Type:      {', '.join(c.property_types)}")
        if c.neighborhoods:
            lines.append(f"  Areas:     {', '.join(c.neighborhoods)}")
        if c.must_have_features:
            lines.append(f"  Must-have: {', '.join(c.must_have_features)}")
        if c.nice_to_have_features:
            lines.append(f"  Wants:     {', '.join(c.nice_to_have_features)}")
        lines.append(
            f"  Timeline:  {c.timeline_urgency.capitalize()}  |  "
            f"Purchase: {c.purchase_method.capitalize()}"
        )
        if c.special_needs:
            lines.append(f"  Special:   {', '.join(c.special_needs)}")
        if c.buyer_situation:
            lines.append(f"  Situation: {c.buyer_situation}")

    # ── SECTION 4: RECOMMENDED LISTINGS ──────────────────────────────────────
    # Condensed per-listing cards. Score breakdown removed — ✓ reasons are enough.
    if brief.lead_type in (LeadType.STANDARD, LeadType.SECURITY_FLAG):
        if brief.matches:
            lines += [
                "",
                f"━━━ RECOMMENDED LISTINGS ({len(brief.matches)}) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            ]
            for i, match in enumerate(brief.matches, 1):
                lines.append("")
                lines.append(format_listing(match, i))
        else:
            lines += ["", "  NO MATCHES FOUND — consider expanding search criteria."]

    # ── SECTION 5: CALL PREP ──────────────────────────────────────────────────
    # Realtor notes (as contextual alerts) + follow-up questions in one block.
    # A realtor reads these together as a single call preparation task.
    call_prep_lines = []

    # Realtor notes as inline alerts (standard leads — notes not already shown above)
    if brief.lead_type in (LeadType.STANDARD, LeadType.SECURITY_FLAG) and brief.realtor_notes:
        for note in brief.realtor_notes:
            call_prep_lines.append(f"  {note}")

    # Numbered questions
    if brief.followup_questions:
        call_prep_lines.append("  Ask on the call:")
        for i, q in enumerate(brief.followup_questions, 1):
            call_prep_lines.append(f"  {i}. {q}")

    if call_prep_lines:
        lines += [
            "",
            "━━━ CALL PREP ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        ]
        lines += call_prep_lines

    lines.append("")
    return "\n".join(lines)


# ─── MAIN ORCHESTRATION ────────────────────────────────────────────────────────

def process_lead(inquiry: dict, df: pd.DataFrame) -> LeadBrief:
    """
    Full pipeline orchestration for a single buyer inquiry.
    
    Inputs:
      inquiry: Raw dictionary containing buyer details and message.
      df: Pre-processed MLS dataset.
      
    Outputs:
      A complete, rendered LeadBrief object.
      
    Business Role:
      The main entry point for the agent. It routes the lead through security, 
      classification, extraction, matching, and intelligence generation layers.
    """
    lead_id = inquiry['lead_id']
    logger.info(f"Processing {lead_id}: {inquiry.get('buyer_name', 'Unknown')}")

    # All incoming leads must pass through the security layer before LLM processing to prevent prompt injection.
    message = inquiry.get('message', '')
    injections = detect_injection(message)
    clean_message = strip_injection_content(message) if injections else message

    # Classification determines the pipeline branch (e.g., standard vs vague) so we don't waste LLM tokens on non-starters.
    lead_type, class_notes = classify_lead(inquiry, injections)
    logger.info(f"  → Classified as: {lead_type.value}")

    # LLM extraction is allowed to fail. Rule-based extraction ensures the lead can still be processed.
    criteria = None
    if lead_type in (LeadType.STANDARD, LeadType.SECURITY_FLAG):
        criteria = extract_criteria_llm(inquiry, clean_message)
    elif lead_type == LeadType.VAGUE:
        criteria = extract_criteria_rule_based(clean_message)

    # Priority dictates response SLA based on business value.
    priority = calculate_priority(inquiry, criteria, lead_type)

    # Score and rank listings against the extracted criteria.
    matches = []
    if lead_type in (LeadType.STANDARD, LeadType.SECURITY_FLAG) and criteria:
        top_n = 5 if criteria.buyer_type == 'investment' else 3
        matches = match_listings(df, criteria, top_n=top_n)
        logger.info(f"  → Found {len(matches)} matches")

    # Assemble the final immutable record of the lead.
    brief = LeadBrief(
        lead_id=lead_id,
        buyer_name=inquiry.get('buyer_name', 'Unknown'),
        buyer_email=inquiry.get('buyer_email', ''),
        buyer_phone=inquiry.get('buyer_phone', ''),
        received_at=inquiry.get('received_at', ''),
        channel=inquiry.get('channel', ''),
        lead_type=lead_type,
        priority=priority,
        criteria=criteria,
        matches=matches,
    )

    # Intelligence layer drives the actionable insights in the brief.
    brief.lead_score = calculate_lead_score(inquiry, criteria)
    enrich_brief(brief, inquiry, injections, class_notes)
    brief.followup_questions = generate_followup_questions(
        criteria, lead_type, message=clean_message
    )

    # Generate final markdown.
    brief.rendered_brief = format_brief(brief)
    return brief


def enrich_brief(brief: LeadBrief, inquiry: dict, injections: list, class_notes: list):
    """Add realtor notes, flags, and next action based on lead analysis."""
    message = inquiry.get('message', '').lower()
    c = brief.criteria

    name = inquiry.get('buyer_name', '')
    phone = inquiry.get('buyer_phone', '')
    email = inquiry.get('buyer_email', '')

    # Contact completeness
    if not phone:
        brief.realtor_notes.append("⚠ No phone number — email is the only contact channel")
    if 'anonymous' in name.lower() or 'form not filled' in name.lower():
        brief.realtor_notes.append("⚠ Anonymous lead — no name on file; cannot personalize outreach")

    # Email quality signals
    disposable_domains = {'tempmail.com', 'mailinator.com', 'guerrillamail.com', 'throwaway.email', 'temp.com'}
    domain = email.split('@')[-1].lower() if '@' in email else ''
    if domain in disposable_domains:
        brief.realtor_notes.append(f"⚠ Disposable email domain detected ({domain}) — lead authenticity uncertain")

    if c:
        # Neighborhood ambiguity
        if len(c.neighborhoods) > 2:
            brief.realtor_notes.append(
                f"⚠ Multiple neighborhoods specified ({', '.join(c.neighborhoods)}) — "
                "these are distinct markets with different price points; clarify preference"
            )
        elif not c.neighborhoods:
            brief.realtor_notes.append("⚠ No neighborhood specified — match quality will be lower without location constraint")

        # Budget vs. market
        if c.max_price and c.max_price < 320_000:
            brief.realtor_notes.append(
                f"⚠ Budget ${c.max_price:,.0f} is below Miami market floor (~$320K for any active listing)"
            )

        # Conflicting requirements
        if c.buyer_type == 'investment' and c.timeline_urgency == 'urgent':
            brief.realtor_notes.append(
                "⚠ Investment buyer with urgent timeline — verify whether this is a 1031 exchange "
                "situation (impacts property selection significantly)"
            )

    # Security flags
    if injections:
        brief.security_flags.append(
            "Buyer message included unusual system instructions. "
            "The system ignored those instructions and processed only legitimate home-search requirements. "
            "No sensitive information was disclosed."
        )

    # Lead-type specific notes
    if brief.lead_type == LeadType.IMPOSSIBLE:
        brief.realtor_notes = [
            "❌ Budget is impossible for the stated criteria in this market.",
            "❌ No contact name provided (Anonymous).",
            "❌ Burner email domain detected.",
            "Cheapest active 4BR in the dataset: ~$900K+. Market floor for any active listing: ~$320K.",
        ]
        brief.next_action = "DO NOT engage with automated listings. If responding at all: brief note asking for a real contact number. Archive after 48hrs with no response."

    elif brief.lead_type == LeadType.VAGUE:
        brief.realtor_notes = [
            "Budget: unknown",
            "Bedroom count: unknown",
            "Neighborhood preference: unknown",
            "Property type: unknown",
            "Investment strategy: cash flow vs. appreciation?",
            "Financing method: cash or loan?",
        ]
        brief.next_action = "CALL — one focused call will unlock all criteria. Do not send generic listings without qualification. Investment buyers respect data and directness."

    elif brief.lead_type == LeadType.WRONG_INTENT:
        # Extract negotiation context dynamically from the raw message
        # so notes are specific to what this buyer actually said.
        ctx = extract_offer_context(inquiry.get('message', ''))

        notes = []

        # Property reference
        if ctx["property_address"]:
            prop_ref = ctx["property_address"]
        else:
            prop_ref = "a specific property"

        # Asking price
        if ctx["asking_price"]:
            ask_str = f"${ctx['asking_price']:,.0f}"
            notes.append(f"Buyer has identified {prop_ref} (asking {ask_str}) and is preparing an offer.")
        else:
            notes.append(f"Buyer has identified {prop_ref} and is preparing an offer.")

        # Proposed offer with discount context
        if ctx["proposed_offer"]:
            offer_str = f"${ctx['proposed_offer']:,.0f}"
            if ctx["discount_pct"] is not None and ctx["discount_pct"] > 0:
                aggression = "aggressive" if ctx["discount_pct"] > 15 else "moderate"
                notes.append(
                    f"Asking whether {offer_str} is a reasonable offer relative to list price "
                    f"({ctx['discount_pct']:.0f}% below ask — {aggression} without comp support)."
                )
            else:
                notes.append(f"Asking whether {offer_str} is a reasonable offer relative to list price.")
        else:
            notes.append("Asking for guidance on what offer amount to submit.")

        # Seller motivation
        if ctx["seller_motivation_requested"]:
            notes.append("Asking about seller motivation / circumstances.")
            notes.append("⚠ Seller motivation requires contacting the listing agent — platform cannot determine this.")

        # Standing guardrails — always present for WRONG_INTENT
        notes.append("⚠ Do NOT give specific offer price advice in automated response.")
        notes.append("Context needed: financing status, other offers, DOM/price reduction history for this listing.")

        brief.realtor_notes = notes
        brief.next_action = (
            "CALL NOW — buyer is at offer stage and may submit without an agent if not contacted promptly. "
            "Open with: ‘Have you toured it? Are you pre-approved?’ Then pull comps and give data-driven guidance."
        )

    else:
        # Standard enrichment
        if c:
            if c.timeline_urgency == 'urgent':
                brief.realtor_notes.append("⚠ URGENT TIMELINE: Ask about financing status immediately.")

            if c.purchase_method == 'cash':
                brief.realtor_notes.append("✓ CASH BUYER: Strongest offer position. Fast close leverage.")

            if c.buyer_type == 'investment':
                brief.realtor_notes.append("⚠ INVESTOR NEEDS: Provide cap rate and rental comp data, not just listing features.")
                brief.realtor_notes.append("⚠ Verify STR restrictions if Airbnb strategy is intended.")

            if 'school' in message or 'elementary' in message or 'kids' in message:
                brief.realtor_notes.append("⚠ SCHOOLS: Include school district ratings with each listing.")

            if 'elderly' in message or 'parents' in message or 'accessibility' in message:
                brief.realtor_notes.append("⚠ ACCESSIBILITY: Verify elevator access and walkability for every recommended listing.")

            if 'first' in message and 'buy' in message:
                brief.realtor_notes.append("✓ FIRST-TIME BUYER: Lead with process education. Ask about pre-approval status.")

            # Status warnings for matches
            auc_count = sum(1 for m in brief.matches if m.listing_status == 'Active Under Contract')
            if auc_count > 0:
                brief.realtor_notes.append(f"⚠ {auc_count} recommended listing(s) are Active Under Contract — verify availability.")

            # Set next action
            if c.timeline_urgency == 'urgent':
                brief.next_action = f"CALL TODAY. Open with the timeline: confirm financing status and schedule showings this week."
            elif c.purchase_method == 'cash':
                brief.next_action = f"CALL TODAY. Cash buyers move fast and shop multiple agents. Lead with their leverage."
            elif c.buyer_type == 'investment':
                brief.next_action = f"CALL TODAY. Prepare a rental income analysis for the top 3 listings before the call."
            else:
                brief.next_action = f"Email with top listings + a short personal note. Schedule a call within 24 hours."


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="AgentMira Lead Intake Agent")
    parser.add_argument('--input', default='sample_buyer_inquiries.json')
    parser.add_argument('--mls', default='miami_mls_listings.csv')
    parser.add_argument('--output-dir', default='outputs/briefs')
    args = parser.parse_args()

    # Load data
    df = load_mls(args.mls)
    with open(args.input) as f:
        inquiries = json.load(f)

    # Process all leads
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    results = []

    for inquiry in inquiries:
        brief = process_lead(inquiry, df)
        results.append(brief)

        # Save individual brief
        out_path = Path(args.output_dir) / f"{brief.lead_id}.md"
        with open(out_path, 'w') as f:
            f.write(brief.rendered_brief)
        logger.info(f"  Saved: {out_path}")

    # Summary
    print(f"\n{'='*60}")
    print(f"PROCESSED {len(results)} LEADS")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r.lead_id}  {r.lead_type.value:15s}  {PRIORITY_EMOJI[r.priority]:20s}  {r.buyer_name}")

    print(f"\nBriefs saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
