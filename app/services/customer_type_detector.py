"""
Customer Type Detector.

Identifies whether the customer is an Enterprise, Reseller, or Distributor
based on the words and intent expressed in their query.

Detection Strategy:
  1. Phrase-level keyword matching (case-insensitive) on the current message.
  2. If no type found in current message, scan recent conversation history.
  3. Returns one of: "enterprise", "reseller", "distributor", or None.

Customer Type → Price Column Mapping:
  Enterprise  → Corporate Price
  Reseller    → Reseller Price
  Distributor → Distributor Price

Usage:
    from app.services.customer_type_detector import detect_customer_type, detect_from_history

    ctype = detect_customer_type("We are buying for our office")
    # → "enterprise"
"""

import re
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Keyword / Phrase Mappings
# ──────────────────────────────────────────────

# Phrases are matched as whole phrases (not character substrings).
# Each list is checked in order; the first full match wins.
# Longer/more specific phrases are listed first to prevent partial-match shadowing.

_ENTERPRISE_PHRASES = [
    "corporate buyer",
    "corporate office",
    "corporate purchase",
    "bulk company",
    "company purchase",
    "company order",
    "institutional purchase",
    "our organization",
    "our organisation",
    "our company",
    "our office",
    "for our office",
    "for the office",
    "for my office",
    "for my company",
    "for our company",
    "buying for my office",
    "buying for my company",
    "buying for the office",
    "buying for the company",
    "business premises",
    "headquarters",
    "workplace",
    "enterprise",
    "corporate",
    "organization",
    "organisation",
    "company",
    "office",
]

_RESELLER_PHRASES = [
    "i want to sell it to customers",
    "i want to buy and sell",
    "i want to buy this product and sell",
    "i plan to sell",
    "my business is selling",
    "i run a store",
    "i run a retail",
    "i have a retail",
    "selling to customers",
    "selling to my customers",
    "sell to customers",
    "will sell these products",
    "i will sell these",
    "i will sell these products",
    "buy and sell",
    "buying and selling",
    "buying for resale",
    "buying to resell",
    "buy to resell",
    "sell to retail",
    "for my store to sell",
    "for my shop to sell",
    "for resale",
    "resale",
    "reselling",
    "resell",
    "reseller",
    "i sell",
    "we sell",
    "our customers buy",
    "retail selling",
    "sell it to customers",
    "want to resell",
    "want to sell",
    "sell it",
    "sell these",
    "sell them",
    "sell those",
    "sell products",
    "selling products",
    "selling goods",
    "sell goods",
]

_DISTRIBUTOR_PHRASES = [
    "wholesale distribution",
    "wholesale",
    "supply to shops",
    "supplying to shops",
    "supply to retailers",
    "small business",
    "local shop",
    "my dealership",
    "our dealership",
    "my distribution",
    "our distribution",
    "distribute to",
    "distribution",
    "distributor",
    "dealership",
    "dealer",
    "stockist",
    "buying for my shop",
    "buying for the shop",
    "my shop",
    "our shop",
    "small shop",
    "shop owner",
    "shop",
]

# Priority order: reseller > distributor > enterprise
# "shop" is a weak signal; reseller specific phrases win first.
# Reseller must beat distributor because "sell" in "sell to customers"
# must NOT be confused with distributor's "shop".
_DETECTION_PRIORITY: List[tuple] = [
    ("reseller", _RESELLER_PHRASES),
    ("distributor", _DISTRIBUTOR_PHRASES),
    ("enterprise", _ENTERPRISE_PHRASES),
]

# Regex to detect explicit cross-type price requests that should be blocked.
# e.g. a reseller asking "what is the corporate price?" — we note the type mismatch.
_CROSS_TYPE_RE = re.compile(
    r"\b(?:corporate\s+price|reseller\s+price|distributor\s+(?:price|rate))\b",
    re.IGNORECASE,
)


def _normalise(text: str) -> str:
    """Lowercase and collapse whitespace."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _match_phrases(text: str, phrases: List[str]) -> bool:
    """Return True if any phrase is found as a substring in the normalised text."""
    normalised = _normalise(text)
    for phrase in phrases:
        if phrase in normalised:
            return True
    return False


def detect_customer_type(message: str) -> Optional[str]:
    """
    Detect customer type from a single message string.

    Returns:
        "enterprise" | "reseller" | "distributor" | None
    """
    if not message or not message.strip():
        return None

    for ctype, phrases in _DETECTION_PRIORITY:
        if _match_phrases(message, phrases):
            logger.info(f"Customer type detected: '{ctype}' from message: '{message[:80]}'")
            return ctype

    logger.debug(f"No customer type detected in message: '{message[:80]}'")
    return None


def detect_from_history(
    conversation_history: List[dict],
    max_turns: int = 10,
) -> Optional[str]:
    """
    Scan recent USER turns in conversation history to find a previously stated
    customer type.  Only considers the last `max_turns` user messages.

    Args:
        conversation_history: List of {"role": ..., "content": ...} dicts.
        max_turns:            How many recent user turns to check (most recent first).

    Returns:
        "enterprise" | "reseller" | "distributor" | None
    """
    if not conversation_history:
        return None

    user_turns = [
        turn for turn in conversation_history if turn.get("role") == "user"
    ][-max_turns:]

    # Check from most recent to oldest
    for turn in reversed(user_turns):
        content = turn.get("content", "")
        ctype = detect_customer_type(content)
        if ctype:
            logger.info(
                f"Customer type '{ctype}' inherited from conversation history."
            )
            return ctype

    return None


def get_price_label(customer_type: Optional[str]) -> str:
    """
    Return the human-readable price column label for a given customer type.
    Used in LLM prompts.
    """
    mapping = {
        "enterprise": "Corporate Price",
        "reseller": "Reseller Price",
        "distributor": "Distributor Price",
    }
    return mapping.get(customer_type, "Price")


def get_clarification_question() -> str:
    """
    Standard clarification question to ask when customer type is unknown.
    Called by the RAG service before returning any price.
    """
    return (
        "To make sure I show you the right pricing, could you let me know "
        "how you're planning to use these products? "
        "Are you buying as an Enterprise, Reseller, or Distributor?"
    )
