"""
Data models for the AgentMira Buyer Lead Intake Agent.
This file is the design document in code form.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import pandas as pd


class LeadType(Enum):
    """
    Every incoming lead is classified before any matching occurs.
    This is the core architectural decision: not every lead gets a
    match response. Some need qualification. Some are impossible.
    Some need a human first.
    """
    STANDARD       = "standard"       # Clear criteria → proceed to match
    VAGUE          = "vague"          # Insufficient criteria → qualification needed
    IMPOSSIBLE     = "impossible"     # Criteria don't exist in market → human review
    WRONG_INTENT   = "wrong_intent"   # Not searching (e.g., asking for offer advice)
    SECURITY_FLAG  = "security_flag"  # Injection attempt or PII extraction attempt


class Priority(Enum):
    ULTRA_HIGH = "ULTRA HIGH"   # $5M+, cash buyers, at-offer stage
    VERY_HIGH  = "VERY HIGH"    # $2M+, cash buyers, hard deadlines
    HIGH       = "HIGH"         # Clear criteria, motivated, employed
    MEDIUM     = "MEDIUM"       # Warm lead, needs qualification
    HOLD       = "HOLD"         # Vague, anonymous, impossible — human routing required


@dataclass
class LeadScore:
    """
    Conversion likelihood score, separate from Priority.

    Priority = business urgency (how fast to respond).
    LeadScore = quality of the lead (how likely to close).

    Scored 0–100 against deterministic signals so the rubric is
    auditable and consistent across all leads.
    """
    score: int = 0            # 0–100
    reasons: list = field(default_factory=list)     # What drove the score up
    deductions: list = field(default_factory=list)  # What held it back

    def label(self) -> str:
        """Human-readable tier for the score."""
        if self.score >= 80:
            return "Strong"
        if self.score >= 60:
            return "Qualified"
        if self.score >= 40:
            return "Warm"
        return "Cold"


@dataclass
class ScoreBreakdown:
    """
    Per-listing score breakdown for full match explainability.
    Each field is the raw point value awarded (positive) or deducted
    (negative) for that criterion.  total == sum of all components.
    """
    budget_match: int = 0
    location_match: int = 0
    bedrooms: int = 0
    features: int = 0
    listing_status: int = 0
    property_type: int = 0
    total: int = 0


@dataclass
class SearchCriteria:
    """Structured extraction from free-text buyer inquiry."""
    # Price
    max_price: Optional[float] = None
    min_price: Optional[float] = None
    stretch_price: Optional[float] = None  # "can stretch to X"

    # Property basics
    min_bedrooms: Optional[int] = None
    max_bedrooms: Optional[int] = None
    property_types: list = field(default_factory=list)

    # Location
    neighborhoods: list = field(default_factory=list)

    # Features
    must_have_features: list = field(default_factory=list)
    nice_to_have_features: list = field(default_factory=list)

    # Context enrichment
    timeline_urgency: str = "flexible"       # "urgent" | "moderate" | "flexible"
    buyer_type: str = "primary_residence"    # "primary_residence" | "investment" | "secondary"
    purchase_method: str = "unknown"         # "cash" | "financing" | "unknown"
    buyer_situation: str = ""                # Free-form context (relocation, first-time, etc.)
    special_needs: list = field(default_factory=list)  # accessibility, pet, school district
    ambiguities: list = field(default_factory=list)    # criteria that were unclear or ambiguous
    call_prep_questions: list = field(default_factory=list) # AI generated context-driven questions


@dataclass
class ListingMatch:
    """A scored MLS listing with reasoning."""
    listing_id: str
    mls_number: str
    address: str
    neighborhood: str
    price: float
    bedrooms: float
    bathrooms: float
    sqft: int
    year_built: int
    property_type: str
    listing_status: str
    days_on_market: int
    features: str
    description: str

    score: float = 0.0
    match_reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    price_per_sqft: float = 0.0
    score_breakdown: Optional[ScoreBreakdown] = None  # Per-component breakdown

    def __post_init__(self):
        if self.sqft and self.sqft > 0:
            self.price_per_sqft = self.price / self.sqft

    @classmethod
    def from_row(cls, row: pd.Series) -> "ListingMatch":
        return cls(
            listing_id=row['listing_id'],
            mls_number=row['mls_number'],
            address=row['address'],
            neighborhood=row['neighborhood'],
            price=float(row['price']),
            bedrooms=float(row['bedrooms']) if pd.notna(row['bedrooms']) else 0,
            bathrooms=float(row['bathrooms']) if pd.notna(row['bathrooms']) else 0,
            sqft=int(row['sqft']),
            year_built=int(row['year_built']),
            property_type=row['property_type'],
            listing_status=row['listing_status'],
            days_on_market=int(row['days_on_market']),
            features=row['features'],
            description=row['description'],
        )


@dataclass
class LeadBrief:
    """The complete output for a single buyer lead."""
    lead_id: str
    buyer_name: str
    buyer_email: str
    buyer_phone: str
    received_at: str
    channel: str

    lead_type: LeadType = LeadType.STANDARD
    priority: Priority = Priority.MEDIUM
    criteria: Optional[SearchCriteria] = None
    matches: list = field(default_factory=list)

    # Intelligence layer
    lead_score: Optional[LeadScore] = None          # Conversion likelihood (0–100)

    # Realtor-facing additions
    followup_questions: list = field(default_factory=list)  # Generated from gaps

    realtor_notes: list = field(default_factory=list)
    next_action: str = ""
    security_flags: list = field(default_factory=list)

    # The final rendered output
    rendered_brief: str = ""
