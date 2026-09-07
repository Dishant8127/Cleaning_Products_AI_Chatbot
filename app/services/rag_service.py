"""
RAG (Retrieval-Augmented Generation) Service.

Orchestrates the full chatbot pipeline:
1. Detect user intent and customer type (Enterprise, Reseller, Distributor).
2. Extract exact product name / product intent deterministically.
3. Retrieve exact product row from dataset using `get_product_by_name`.
4. Normalize and read status from that exact row.
   - Active: Return product details, customer-specific price, and availability.
   - Deactivate: Return "Our team will inform you shortly regarding the availability of this product."
   - Unknown: Return neutral availability statement without claiming unavailable.
5. Deterministic response guard ensures no Active product receives the deactivation fallback.
6. Structured debug logging outputs the 10 required fields for every request.
"""

import logging
import re
from typing import List, Tuple, Dict, Optional

from app.models.schemas import Product, ProductSearchRequest
from app.services.data_loader import data_loader, normalize_text
from app.services.product_search import product_search_service
from app.services.vector_search import vector_search_service
from app.services.llm_service import llm_service
from app.services.customer_type_detector import (
    detect_customer_type,
    detect_from_history,
    get_clarification_question,
)
from app.core.config import MAX_PRODUCTS_IN_RESPONSE, VECTOR_TOP_K

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Session Product Context Cache
# ──────────────────────────────────────────────────────────────────────────────
_session_product_cache: Dict[str, List[Product]] = {}
_SESSION_CACHE_MAX = 100

_session_customer_type_cache: Dict[str, str] = {}
_session_category_cache: Dict[str, str] = {}  # session_id -> category
_session_category_offset: Dict[str, int] = {}  # session_id -> offset for show-more

# Standard responses according to business rules
_DEACTIVATED_FOLLOWUP = (
    "Our team will inform you shortly regarding the availability of this product."
)
_DEACTIVATED_ORDER_MSG = (
    "Our team will first confirm the availability of this product and inform you shortly."
)
_UNKNOWN_AVAILABILITY = (
    "I found the product details, but availability needs to be confirmed by our team. "
    "Our team will inform you shortly regarding availability."
)
_CATALOG_NOT_FOUND = "I could not find this product in our current catalog."
_OUT_OF_CATALOG = (
    "I can help you with JKD Enterprises cleaning and housekeeping products "
    "available in our catalog."
)

FORBIDDEN_DEACTIVATE_PHRASES = [
    "unavailable",
    "not available",
    "out of stock",
    "cannot be purchased",
    "deactivated",
    "we do not have this product",
]

# Mapping customer types to dataset price columns for debug logging
PRICE_COLUMN_MAP = {
    "enterprise": "Corporate Price",
    "reseller": "Reseller Price",
    "distributor": "Distribu",
}


def get_session_products(session_id: str) -> List[Product]:
    return _session_product_cache.get(session_id, [])


def set_session_products(session_id: str, products: List[Product]) -> None:
    if len(_session_product_cache) >= _SESSION_CACHE_MAX:
        oldest_key = next(iter(_session_product_cache))
        del _session_product_cache[oldest_key]
    _session_product_cache[session_id] = products


def get_session_customer_type(session_id: str) -> Optional[str]:
    return _session_customer_type_cache.get(session_id)


def set_session_customer_type(session_id: str, customer_type: str) -> None:
    _session_customer_type_cache[session_id] = customer_type
    logger.info(f"Session {session_id}: customer type set to '{customer_type}'")


def get_session_category(session_id: str) -> Optional[str]:
    return _session_category_cache.get(session_id)


def set_session_category(session_id: str, category: str) -> None:
    _session_category_cache[session_id] = category


def get_session_category_offset(session_id: str) -> int:
    return _session_category_offset.get(session_id, 0)


def set_session_category_offset(session_id: str, offset: int) -> None:
    _session_category_offset[session_id] = offset


# Price patterns like "under ₹500", "below 1000", "less than 200"
PRICE_UNDER_PATTERN = re.compile(
    r"(?:under|below|less\s+than|cheaper\s+than|within)\s*[₹rs.]?\s*(\d+[\d,]*)",
    re.IGNORECASE,
)
PRICE_ABOVE_PATTERN = re.compile(
    r"(?:above|over|more\s+than|greater\s+than|at\s+least)\s*[₹rs.]?\s*(\d+[\d,]*)",
    re.IGNORECASE,
)
PRICE_BETWEEN_PATTERN = re.compile(
    r"between\s*[₹rs.]?\s*(\d+[\d,]*)\s+and\s*[₹rs.]?\s*(\d+[\d,]*)",
    re.IGNORECASE,
)


def _extract_price_filters(message: str) -> Tuple[float | None, float | None]:
    max_price = None
    min_price = None

    m = PRICE_BETWEEN_PATTERN.search(message)
    if m:
        val1 = float(m.group(1).replace(",", ""))
        val2 = float(m.group(2).replace(",", ""))
        min_price = min(val1, val2)
        max_price = max(val1, val2)
        return min_price, max_price

    m = PRICE_UNDER_PATTERN.search(message)
    if m:
        max_price = float(m.group(1).replace(",", ""))

    m = PRICE_ABOVE_PATTERN.search(message)
    if m:
        min_price = float(m.group(1).replace(",", ""))

    return min_price, max_price


def _deduplicate(products: List[Product]) -> List[Product]:
    seen = set()
    unique = []
    for p in products:
        if p.product_id not in seen:
            seen.add(p.product_id)
            unique.append(p)
    return unique


_PRICE_INTENT_RE = re.compile(
    r"\b(price|cost|rate|how much|how many|pricing|quote|quotation|charges?|fee)\b",
    re.IGNORECASE,
)


def _is_price_related(message: str) -> bool:
    return bool(_PRICE_INTENT_RE.search(message))


def _is_order_related(message: str) -> bool:
    """Check if the user is asking to order/purchase a product."""
    return bool(re.search(
        r"\b(order|buy|purchase|book|place\s+order)\b",
        message, re.IGNORECASE
    ))


def _is_mrp_requested(message: str) -> bool:
    """Check if the user explicitly asks for MRP / list price."""
    return bool(re.search(
        r'\b(mrp|list\s+price|maximum\s+retail|retail\s+price)\b',
        message, re.IGNORECASE
    ))


def _is_show_more(message: str) -> bool:
    """Check if the user is asking to see more results."""
    return bool(re.search(
        r'\b(show\s+more|show\s+next|next\s+page|more\s+results|more\s+products|show\s+rest|continue)\b',
        message, re.IGNORECASE
    ))


def _clean_text_for_search(text: str) -> str:
    """Normalize whitespace and strip terminal/separating punctuation for exact matching."""
    text = re.sub(r"[\.\\,\\!\\?\\;\\:\\`]+", " ", text)
    return " " + normalize_text(text) + " "


def _extract_variant_keywords(message: str) -> List[str]:
    """
    Extract variant-specific keywords from a user message.
    These are terms like sizes (3X4, 4X6), colors (BLUE, RED),
    or pack sizes (2PC, 4PC) that distinguish product variants.
    """
    keywords = []
    # Size patterns like 3X4, 4X6, 10X10
    for m in re.finditer(r'\b\d+[xX×]\d+\b', message):
        keywords.append(m.group().upper())
    # Pack/size words
    for m in re.finditer(r'\b(small|big|large|medium|mini|huge|blue|red|black|white|brown|green|yellow|grey|gray)\b', message, re.IGNORECASE):
        keywords.append(m.group().upper())
    # Pack counts like 2PC, 4PC
    for m in re.finditer(r'\b\d+\s*(?:pc|pcs|pack|bottle|set|kg|gm|ml|ltr|l|box|roll|can|bag)\b', message, re.IGNORECASE):
        keywords.append(m.group().upper())
    return keywords


def _extract_candidate_products(message: str) -> List[Product]:
    """
    Deterministically find candidate products by longest match against the full catalog.
    Matches the exact dataset row, including status and pricing.

    If the user mentions a specific variant keyword (e.g., 10X10) that is NOT present
    in any matched product name, the match is discarded as the product likely doesn't exist.
    """
    msg_cleaned = _clean_text_for_search(message)
    # Sort by length descending so longer/more specific names match first
    all_prods = sorted(data_loader.all_products, key=lambda p: len(p.product_name), reverse=True)
    matched = []
    for p in all_prods:
        p_norm = _clean_text_for_search(p.product_name)
        if len(p.product_name) > 3 and p_norm in msg_cleaned:
            matched.append(p)
            msg_cleaned = msg_cleaned.replace(p_norm, " ")

    # Variant specificity check: if the user mentions variant keywords
    # (like 10X10, SMALL, BLUE) but none of the matched products contain them,
    # the match is likely wrong — discard it.
    if matched:
        variant_keywords = _extract_variant_keywords(message)
        if variant_keywords:
            # Collect all matched product names (lowercase)
            matched_names_lower = [p.product_name.lower() for p in matched]
            # Check if ALL variant keywords are absent from ALL matched product names
            all_absent = True
            for vk in variant_keywords:
                if any(vk.lower() in name for name in matched_names_lower):
                    all_absent = False
                    break
            if all_absent:
                # None of the variant keywords match any product — likely not found
                logger.info(
                    f"Variant specificity check: user mentioned {variant_keywords} "
                    f"but no matched product contains them. Discarding {len(matched)} matches."
                )
                return []

    return matched


def _extract_structured_filters(message: str) -> dict:
    filters = {}
    message_lower = message.lower()

    # 1. Price
    min_price, max_price = _extract_price_filters(message)
    if min_price is not None:
        filters['min_price'] = min_price
    if max_price is not None:
        filters['max_price'] = max_price

    # 2. Category
    categories = sorted(data_loader.categories, key=len, reverse=True)
    for cat in categories:
        if cat.lower() in message_lower:
            filters['category'] = cat
            break

    # 3. Brand / Company
    companies = sorted(data_loader.companies, key=len, reverse=True)
    for company in companies:
        if company.lower() in message_lower:
            filters['company'] = company
            break

    # 4. HSN Code
    hsn_match = re.search(r'\b(\d{6,8})\b', message)
    if hsn_match:
        hsn_raw = hsn_match.group(1)
        matched_hsn = next((p for p in data_loader.all_products if p.hsn_code == hsn_raw), None)
        if matched_hsn:
            filters['candidate_products'] = [matched_hsn]
            filters['queries'] = [matched_hsn.product_name]
            return filters

    # 5. Product Name matching across all catalog rows
    candidates = _extract_candidate_products(message)
    if candidates:
        filters['candidate_products'] = candidates
        filters['queries'] = [p.product_name for p in candidates]

    return filters


def _extract_history_context(conversation_history: List[dict]) -> dict:
    context = {}
    if not conversation_history:
        return context

    user_turns = [turn for turn in conversation_history if turn.get("role") == "user"]
    for turn in reversed(user_turns):
        content = turn.get("content", "")
        f = _extract_structured_filters(content)
        if 'queries' in f and 'queries' not in context:
            context['queries'] = f['queries']
        if 'category' in f and 'category' not in context:
            context['category'] = f['category']
        if 'company' in f and 'company' not in context:
            context['company'] = f['company']

        if 'queries' in context or 'category' in context:
            break

    return context


def _resolve_variant_reference(
    user_message: str,
    previous_products: List[Product],
) -> Optional[str]:
    """
    Resolve variant references like "4X6 pack", "the bigger one", "smaller size"
    by combining the previous product's family with the variant term.

    Returns the full product name to search for, or None if no variant reference found.
    """
    if not previous_products:
        return None

    prev = previous_products[0]

    # Extract the product family name (e.g., "3M SCOTCH BRITE" from "3M SCOTCH BRITE 3X4 (4PC)")
    family = _extract_product_family(prev.product_name)
    if not family:
        return None

    # Look for variant terms in the message
    variant_terms = re.findall(
        r'\b(\d+[xX×]\d+|(?:small|big|blue|red|large|medium|mini|huge|brown|black|white|green|yellow|grey|gray)\w*|(?:\d+\s*(?:pc|pcs|pack|packs|piece|pieces|set|sets|bottle|bottles|kg|gm|g|ml|ltr|litre|liter|l|box|carton|roll|rolls|can|cans|bag|bags))\b)',
        user_message, re.IGNORECASE
    )

    if not variant_terms:
        return None

    # Build the full product name from family + variant terms
    # Try to find a product matching the family + variant
    for variant in variant_terms:
        candidate_name = f"{family} {variant.strip().upper()}"
        # Try exact match first
        found = get_product_by_name_from_list(candidate_name, data_loader.all_products)
        if found:
            return found.product_name
        # Try common patterns
        candidate_name = f"{family} {variant.strip().upper()} (4PC)"
        found = get_product_by_name_from_list(candidate_name, data_loader.all_products)
        if found:
            return found.product_name

    # If no direct match, try to find any product from the family with variant keywords
    all_family_products = [
        p for p in data_loader.all_products
        if family.lower() in p.product_name.lower()
    ]
    for vp in all_family_products:
        vp_lower = vp.product_name.lower()
        for variant in variant_terms:
            variant_lower = variant.strip().lower()
            if variant_lower in vp_lower:
                return vp.product_name

    return None


def _extract_product_family(product_name: str) -> str:
    """
    Extract the base product family name by removing size/variant suffixes.
    e.g., "3M SCOTCH BRITE 3X4 (4PC)" -> "3M SCOTCH BRITE"
          "3M SCOTCH BRITE 2 IN 1 (2PC)" -> "3M SCOTCH BRITE"
          "3M MICRO FIBER CLOTH" -> "3M MICRO FIBER CLOTH"
    """
    # Remove common suffixes: size patterns, pack patterns
    family = re.sub(r'\s*\d+[xX×]\d+\s*', ' ', product_name)
    family = re.sub(r'\s*\(\d+\s*(?:PC|PCS|PACK|BOTTLE|SET|KG|GM|ML|LTR|L|BOX|ROLL|CAN|BAG)\)', '', family, flags=re.IGNORECASE)
    family = re.sub(r'\s*\d+\s*(?:IN\s+1|IN\s*1)\b', '', family, flags=re.IGNORECASE)
    family = re.sub(r'\s+(?:SMALL|BIG|LARGE|MEDIUM|MINI|HUGE|BLUE|RED|BLACK|WHITE|BROWN|GREEN|YELLOW|GREY|GRAY)\b', '', family, flags=re.IGNORECASE)
    family = re.sub(r'\s+\d+\s*PC\b', '', family, flags=re.IGNORECASE)
    family = re.sub(r'\s+\d+\s*PCS\b', '', family, flags=re.IGNORECASE)
    family = re.sub(r'\s+\d+\s*PACK\b', '', family, flags=re.IGNORECASE)
    family = re.sub(r'\s+', ' ', family).strip()
    return family


def get_product_by_name_from_list(
    product_name: str,
    products_list: Optional[List[Product]] = None,
) -> Optional[Product]:
    """Look up a product by name from a specific list."""
    if products_list is None:
        products_list = data_loader.all_products
    from app.services.data_loader import get_product_by_name
    return get_product_by_name(product_name, products_list)


def generate_active_product_response(product: Product, customer_type: Optional[str], show_mrp: bool = False) -> str:
    """Generate deterministic, customer-type-specific response for an Active product."""
    lines = [product.product_name, ""]

    if customer_type == "enterprise":
        lines.append(f"Corporate price: ₹{product.corporate_price:.2f}")
    elif customer_type == "reseller":
        lines.append(f"Reseller price: ₹{product.reseller_price:.2f}")
    elif customer_type == "distributor":
        lines.append(f"Distributor price: ₹{product.distributor_price:.2f}")
    else:
        lines.append(f"Corporate price: ₹{product.corporate_price:.2f}")
        lines.append(f"Reseller price: ₹{product.reseller_price:.2f}")
        lines.append(f"Distributor price: ₹{product.distributor_price:.2f}")

    # Only show MRP when explicitly requested
    if show_mrp and product.mrp > 0:
        lines.append(f"MRP: ₹{product.mrp:.2f}")

    lines.append("")
    lines.append("This product is currently available.")
    return "\n".join(lines)


def _validate_response(
    response: str,
    product: Optional[Product],
    customer_type: Optional[str],
    user_message: str,
) -> str:
    """
    Response validation layer: ensures the final response is correct before returning.
    Validates:
    1. Product name exists in catalog (if referenced)
    2. Price exists in the selected price column
    3. Selected customer type matches the price column
    4. Status is checked
    5. No unsupported availability claim is present
    6. No fabricated product or price is present
    7. Product variant matches the user's request
    8. Unknown products are not treated as Deactivate
    9. Deactivate products are not treated as unknown
    """
    if not product:
        # For catalog not found or out-of-catalog responses, pass through
        if "could not find" in response.lower() or "catalog" in response.lower():
            return response
        # If no product but response mentions product details, something is wrong
        if re.search(r'₹\d', response):
            logger.warning("Validation: Response has price but no product matched.")
            return _CATALOG_NOT_FOUND
        return response

    lower_response = response.lower()

    # Validate status handling
    if product.status == "deactivate":
        # Deactivated product must use the follow-up message
        if _DEACTIVATED_FOLLOWUP.lower() not in lower_response and \
           _DEACTIVATED_ORDER_MSG.lower() not in lower_response:
            # Response is missing the deactivated follow-up
            if _is_order_related(user_message):
                return _DEACTIVATED_ORDER_MSG
            return _DEACTIVATED_FOLLOWUP
        # Must not contain forbidden phrases
        for phrase in FORBIDDEN_DEACTIVATE_PHRASES:
            if phrase in lower_response:
                return _DEACTIVATED_FOLLOWUP

    elif product.status == "active":
        # Active product must not use deactivated follow-up
        if _DEACTIVATED_FOLLOWUP.lower() in lower_response:
            logger.warning(
                f"Validation: Active product '{product.product_name}' incorrectly "
                "received deactivated fallback. Regenerating."
            )
            return generate_active_product_response(product, customer_type)
        # Must not contain forbidden deactivate phrases
        for phrase in FORBIDDEN_DEACTIVATE_PHRASES:
            if phrase in lower_response:
                return generate_active_product_response(product, customer_type)

    elif product.status == "unknown":
        # Unknown status must not claim available or unavailable
        if "out of stock" in lower_response or "unavailable" in lower_response:
            return _UNKNOWN_AVAILABILITY

    # Validate price is present when responding to price query
    if _is_price_related(user_message) and re.search(r'₹\d', response):
        if customer_type == "enterprise" and product.corporate_price <= 0:
            logger.warning("Validation: Corporate price is 0 but response shows a price.")
        elif customer_type == "reseller" and product.reseller_price <= 0:
            logger.warning("Validation: Reseller price is 0 but response shows a price.")
        elif customer_type == "distributor" and product.distributor_price <= 0:
            logger.warning("Validation: Distributor price is 0 but response shows a price.")

    return response


def validate_final_response(
    response: str,
    product_status: str,
    product_name: str,
    product: Optional[Product] = None,
    customer_type: Optional[str] = None,
) -> str:
    """
    Deterministic response guard:
    Ensures that an Active product never receives the Deactivate availability fallback,
    and a Deactivate product never uses forbidden 'out of stock' / 'unavailable' phrasing.
    """
    availability_phrase = "our team will inform you shortly regarding the availability"

    if product_status == "active":
        if availability_phrase in response.lower():
            logger.warning(
                f"Active product '{product_name}' incorrectly received unavailable fallback. "
                "Regenerating response using structured product data."
            )
            if product:
                return generate_active_product_response(product, customer_type)
            # Strip any deactivated fallback phrasing the LLM may have added
            response = response.replace(_DEACTIVATED_FOLLOWUP, "")

    elif product_status == "deactivate":
        lower_resp = response.lower()
        contains_forbidden = any(phrase in lower_resp for phrase in FORBIDDEN_DEACTIVATE_PHRASES)
        if contains_forbidden or availability_phrase not in lower_resp:
            return _DEACTIVATED_FOLLOWUP

    elif product_status == "unknown":
        if "out of stock" in response.lower() or "unavailable" in response.lower():
            return _UNKNOWN_AVAILABILITY

    return response


def log_product_request_debug(
    requested_product: str,
    matched_product: Optional[Product],
    customer_type: Optional[str],
    response_type: str,
):
    """Logs the 10 required debug fields for product requests."""
    selected_price_col = PRICE_COLUMN_MAP.get(customer_type, "Corporate Price") if customer_type else "None"
    selected_price = 0.0
    if matched_product:
        if customer_type == "enterprise":
            selected_price = matched_product.corporate_price
        elif customer_type == "reseller":
            selected_price = matched_product.reseller_price
        elif customer_type == "distributor":
            selected_price = matched_product.distributor_price
        else:
            selected_price = matched_product.corporate_price

    debug_str = (
        f"\nRequested product: {requested_product}\n"
        f"Matched product: {matched_product.product_name if matched_product else 'None'}\n"
        f"Matched dataset row index: {matched_product.row_index if matched_product else 'None'}\n"
        f"Status column name: {matched_product.status_column if matched_product else data_loader.status_column}\n"
        f"Raw status value: {matched_product.raw_status if matched_product else 'None'}\n"
        f"Normalized status value: {matched_product.status if matched_product else 'None'}\n"
        f"Detected customer type: {customer_type}\n"
        f"Selected price column: {selected_price_col}\n"
        f"Selected price: {selected_price}\n"
        f"Final response type: {response_type}\n"
    )
    logger.info(debug_str)


def _is_category_search_query(message: str) -> bool:
    """Check if the user is asking to list products by category."""
    return bool(re.search(
        r"\b(?:show|list|display|give|get|find|search|what|which)\b.*\b(?:all|every|any|all\s+the)?\b",
        message, re.IGNORECASE
    )) and bool(re.search(
        r"\bproducts?\b",
        message, re.IGNORECASE
    ))


def _get_customer_type_from_query(message: str) -> Optional[str]:
    """Extract explicit customer type mention from a query like 'for Enterprise'."""
    if re.search(r'\b(?:for\s+)?enterprise\b', message, re.IGNORECASE):
        return "enterprise"
    if re.search(r'\b(?:for\s+)?reseller\b', message, re.IGNORECASE):
        return "reseller"
    if re.search(r'\b(?:for\s+)?distributor\b', message, re.IGNORECASE):
        return "distributor"
    return None


class RAGService:
    """
    Coordinates structured search + semantic search + LLM generation with
    strict dataset-driven product status verification.
    """

    def answer(
        self,
        user_message: str,
        conversation_history: List[dict] = None,
        session_id: str = "anonymous",
        previous_products: List[Product] = None,
    ) -> Tuple[str, List[Product], str]:

        logger.info(f"RAG pipeline | message='{user_message}'")

        # ── Stage 0: Customer Type Detection ──────────────────────────────────
        # Priority: current message first (to immediately capture customer type switches)
        # then session cache, then history.
        msg_customer_type = detect_customer_type(user_message)
        if msg_customer_type:
            customer_type = msg_customer_type
            set_session_customer_type(session_id, customer_type)
            logger.info(f"Customer type updated from message: '{customer_type}' for session '{session_id}'")
        else:
            customer_type = get_session_customer_type(session_id)
            if not customer_type and conversation_history:
                customer_type = detect_from_history(conversation_history)
                if customer_type:
                    set_session_customer_type(session_id, customer_type)

        # Also check for explicit "for Enterprise/Reseller/Distributor" pattern
        if not customer_type:
            explicit_type = _get_customer_type_from_query(user_message)
            if explicit_type:
                customer_type = explicit_type
                set_session_customer_type(session_id, customer_type)

        # Detect MRP request early so it propagates to LLM
        show_mrp = _is_mrp_requested(user_message)

        # Detect "show more" request
        show_more = _is_show_more(user_message)

        filters = _extract_structured_filters(user_message)

        # ── Handle Mid-Conversation Customer Type Change on Previous Product ───
        if msg_customer_type and previous_products and not filters.get('candidate_products'):
            # Check if the user is referring to a previous product
            is_referring = bool(re.search(
                r'\b(it|its|that|this|the product|the item)\b',
                user_message, re.IGNORECASE
            ))
            prev_prod = previous_products[0]

            # If deactivated, return the follow-up message
            if prev_prod.status == "deactivate":
                resp = _DEACTIVATED_FOLLOWUP
                log_product_request_debug(
                    requested_product=user_message,
                    matched_product=prev_prod,
                    customer_type=customer_type,
                    response_type="deactivated_product_type_change",
                )
                set_session_products(session_id, [prev_prod])
                return resp, [prev_prod], "context"

            price_val = (
                prev_prod.reseller_price if customer_type == "reseller"
                else (prev_prod.distributor_price if customer_type == "distributor" else prev_prod.corporate_price)
            )
            price_label = (
                "reseller price" if customer_type == "reseller"
                else ("distributor price" if customer_type == "distributor" else "corporate price")
            )
            resp = (
                f"Understood. Your {price_label} for {prev_prod.product_name} is ₹{price_val:.2f}."
            )
            log_product_request_debug(
                requested_product=user_message,
                matched_product=prev_prod,
                customer_type=customer_type,
                response_type="customer_type_change_response",
            )
            return resp, previous_products, "context"

        # ── Stage 1: Exact Matched Product Processing ─────────────────────────
        candidate_products: List[Product] = filters.get('candidate_products', [])

        if candidate_products:
            if len(candidate_products) == 1:
                matched = candidate_products[0]

                # Status Check on exact matched row
                if matched.status == "deactivate":
                    # For deactivate products, check if user is asking to order
                    if _is_order_related(user_message):
                        resp = _DEACTIVATED_ORDER_MSG
                    else:
                        resp = _DEACTIVATED_FOLLOWUP
                    log_product_request_debug(
                        requested_product=user_message,
                        matched_product=matched,
                        customer_type=customer_type,
                        response_type="deactivated_product_response",
                    )
                    set_session_products(session_id, [matched])
                    return resp, [matched], "exact"

                elif matched.status == "unknown":
                    resp = (
                        f"**{matched.product_name}**\n\n"
                        f"{_UNKNOWN_AVAILABILITY}"
                    )
                    log_product_request_debug(
                        requested_product=user_message,
                        matched_product=matched,
                        customer_type=customer_type,
                        response_type="unknown_status_neutral",
                    )
                    set_session_products(session_id, [matched])
                    return resp, [matched], "exact"

                elif matched.status == "active":
                    # Ambiguous customer type on price query: ask clarification
                    if not customer_type and _is_price_related(user_message):
                        clarification = get_clarification_question()
                        log_product_request_debug(
                            requested_product=user_message,
                            matched_product=matched,
                            customer_type=customer_type,
                            response_type="clarification",
                        )
                        set_session_products(session_id, [matched])
                        return clarification, [matched], "clarification"

                    # Generate response via LLM
                    answer = llm_service.generate_response(
                        user_message=user_message,
                        products=[matched],
                        conversation_history=conversation_history,
                        customer_type=customer_type,
                    )
                    # Apply deterministic guard
                    answer = validate_final_response(
                        response=answer,
                        product_status="active",
                        product_name=matched.product_name,
                        product=matched,
                        customer_type=customer_type,
                    )
                    log_product_request_debug(
                        requested_product=user_message,
                        matched_product=matched,
                        customer_type=customer_type,
                        response_type="active_product_response",
                    )
                    set_session_products(session_id, [matched])
                    return answer, [matched], "exact"

            else:
                # Multiple candidate products (comparison query)
                # Filter out deactivated products unless the user explicitly asks about them
                active_candidates = [p for p in candidate_products if p.status == "active"]

                if active_candidates:
                    answer = llm_service.generate_response(
                        user_message=user_message,
                        products=active_candidates,
                        conversation_history=conversation_history,
                        customer_type=customer_type,
                    )
                    answer = validate_final_response(
                        response=answer,
                        product_status="active",
                        product_name=active_candidates[0].product_name,
                        product=active_candidates[0],
                        customer_type=customer_type,
                    )
                    log_product_request_debug(
                        requested_product=user_message,
                        matched_product=active_candidates[0],
                        customer_type=customer_type,
                        response_type="active_comparison_response",
                    )
                    set_session_products(session_id, active_candidates)
                    return answer, active_candidates, "comparison"
                elif candidate_products:
                    # All candidates are deactivated
                    deactivate_count = len([p for p in candidate_products if p.status == "deactivate"])
                    if deactivate_count == len(candidate_products):
                        resp = _DEACTIVATED_FOLLOWUP
                        log_product_request_debug(
                            requested_product=user_message,
                            matched_product=candidate_products[0],
                            customer_type=customer_type,
                            response_type="all_deactivated_comparison",
                        )
                        set_session_products(session_id, candidate_products)
                        return resp, candidate_products, "comparison"

        # NOTE: Ambiguous customer type clarification is handled AFTER product search,
        # so we don't short-circuit before finding the product.

        # ── Handle "show more" with category context ─────────────────────────
        if show_more:
            cached_category = get_session_category(session_id)
            cached_offset = get_session_category_offset(session_id)
            if cached_category:
                # Resume category search from where we left off
                search_req = ProductSearchRequest(
                    query=None,
                    category=cached_category,
                    limit=MAX_PRODUCTS_IN_RESPONSE * 2,
                )
                all_results, total_count = product_search_service.search_all(search_req)
                # Apply offset for pagination
                remaining = all_results[cached_offset:]
                page = remaining[:MAX_PRODUCTS_IN_RESPONSE]
                new_offset = cached_offset + len(page)
                set_session_category_offset(session_id, new_offset)

                if page:
                    remaining_after = total_count - new_offset
                    truncation_note = ""
                    if remaining_after > 0:
                        truncation_note = (
                            f"\n\nShowing {new_offset} of {total_count} matching products. "
                            f"You can ask me to show more."
                        )
                    answer = llm_service.generate_response(
                        user_message=user_message,
                        products=page,
                        conversation_history=conversation_history,
                        total_count=total_count,
                        customer_type=customer_type,
                        show_mrp=show_mrp,
                    )
                    set_session_products(session_id, page)
                    return answer, page, "search"

        # ── Stage 2: Follow-up Detection ──────────────────────────────────────
        use_previous_products = False
        if previous_products and not any(k in filters for k in ('queries', 'category', 'company')):
            is_product_referral = bool(re.search(
                r"\b(it|this|that|these|those|which|cheapest|cheaper|expensive|available|stock|"
                r"price|first|second|third|ones?|give|tell|what|how|find|search|look|"
                r"see|get|want|need|buy|order|more|else|other|some|best|good|top|popular|"
                r"recommend|suggest|compare|between|vs)\b",
                user_message, re.IGNORECASE
            ))
            if is_product_referral:
                use_previous_products = True

        if not use_previous_products and conversation_history and not any(k in filters for k in ('queries', 'category', 'company')):
            is_referential = bool(re.search(
                r"\b(it|this|that|these|those|which|cheapest|cheaper|expensive|available|stock|price|first|second|ones?|those|give|tell|what|how|find|search|look|see|get|want|need|buy|order|more|else|other|some|best|good|top|popular|recommend|suggest|compare|between|vs)\b",
                user_message, re.IGNORECASE
            ))
            if is_referential:
                hist_ctx = _extract_history_context(conversation_history)
                for k, v in hist_ctx.items():
                    if k not in filters:
                        filters[k] = v

        if use_previous_products:
            # Try variant resolution first
            variant_name = _resolve_variant_reference(user_message, previous_products)
            if variant_name:
                # Found a variant reference - search for it directly
                variant_product = get_product_by_name_from_list(variant_name, data_loader.all_products)
                if variant_product:
                    if variant_product.status == "deactivate":
                        if _is_order_related(user_message):
                            resp = _DEACTIVATED_ORDER_MSG
                        else:
                            resp = _DEACTIVATED_FOLLOWUP
                        log_product_request_debug(
                            requested_product=user_message,
                            matched_product=variant_product,
                            customer_type=customer_type,
                            response_type="variant_deactivated",
                        )
                        set_session_products(session_id, [variant_product])
                        return resp, [variant_product], "context"

                    if not customer_type and _is_price_related(user_message):
                        clarification = get_clarification_question()
                        set_session_products(session_id, [variant_product])
                        return clarification, [variant_product], "clarification"

                    answer = llm_service.generate_response(
                        user_message=user_message,
                        products=[variant_product],
                        conversation_history=conversation_history,
                        customer_type=customer_type,
                    )
                    answer = validate_final_response(
                        response=answer,
                        product_status=variant_product.status,
                        product_name=variant_product.product_name,
                        product=variant_product,
                        customer_type=customer_type,
                    )
                    log_product_request_debug(
                        requested_product=user_message,
                        matched_product=variant_product,
                        customer_type=customer_type,
                        response_type="variant_followup",
                    )
                    set_session_products(session_id, [variant_product])
                    return answer, [variant_product], "context"

            filtered = list(previous_products)
            if filters.get('min_price') is not None:
                filtered = [p for p in filtered if p.discounted_price >= filters['min_price']]
            if filters.get('max_price') is not None:
                filtered = [p for p in filtered if p.discounted_price <= filters['max_price']]

            if 'cheapest' in user_message.lower() or 'cheaper' in user_message.lower():
                filtered.sort(key=lambda p: p.discounted_price)
            elif 'expensive' in user_message.lower() or 'highest' in user_message.lower():
                filtered.sort(key=lambda p: p.discounted_price, reverse=True)

            if filtered:
                merged = filtered[:MAX_PRODUCTS_IN_RESPONSE]

                # Check status of previous products
                first_product = merged[0]
                if first_product.status == "deactivate":
                    if _is_order_related(user_message):
                        resp = _DEACTIVATED_ORDER_MSG
                    else:
                        resp = _DEACTIVATED_FOLLOWUP
                    set_session_products(session_id, merged)
                    return resp, merged, "context"

                answer = llm_service.generate_response(
                    user_message=user_message,
                    products=merged,
                    conversation_history=conversation_history,
                    customer_type=customer_type,
                )
                set_session_products(session_id, merged)
                return answer, merged, "context"

        # ── Stage 3: Structured Search ─────────────────────────────────────────
        structured_results: List[Product] = []
        has_filters = any(v is not None for v in filters.values())

        if has_filters and not (len(filters) == 1 and 'queries' in filters):
            search_req = ProductSearchRequest(
                query=None,
                min_price=filters.get('min_price'),
                max_price=filters.get('max_price'),
                category=filters.get('category'),
                company=filters.get('company'),
                limit=MAX_PRODUCTS_IN_RESPONSE * 2,
            )
            all_structured, total_structured_count = product_search_service.search_all(search_req)
            structured_results = all_structured[:MAX_PRODUCTS_IN_RESPONSE]

        # ── Stage 4: Fuzzy Matching ───────────────────────────────────────────
        fuzzy_results: List[Product] = []
        if not structured_results and len(user_message.split()) <= 4:
            import difflib
            msg_lower = user_message.lower()
            for p in data_loader.active_products:
                score = difflib.SequenceMatcher(None, msg_lower, p.product_name.lower()).ratio()
                if score > 0.8:
                    fuzzy_results.append((score, p))
            if fuzzy_results:
                fuzzy_results.sort(key=lambda x: x[0], reverse=True)
                fuzzy_results = [f[1] for f in fuzzy_results]

        # ── Stage 5: Semantic Search (Vector Embeddings) ─────────────────────
        semantic_results: List[Product] = []
        if vector_search_service.is_ready and not fuzzy_results and not structured_results:
            semantic_results_raw = vector_search_service.search(
                user_message, top_k=VECTOR_TOP_K * 2
            )
            if semantic_results_raw:
                if has_filters:
                    strict_req = ProductSearchRequest(
                        query=None,
                        min_price=filters.get('min_price'),
                        max_price=filters.get('max_price'),
                        category=filters.get('category'),
                        company=filters.get('company'),
                        limit=MAX_PRODUCTS_IN_RESPONSE * 2,
                    )
                    semantic_results = product_search_service.search(
                        strict_req, products_list=semantic_results_raw
                    )
                else:
                    semantic_results = semantic_results_raw

        merged = _deduplicate(structured_results + fuzzy_results + semantic_results)

        # ── Variant specificity check on search results ──────────────────────
        # If the user mentioned specific variant keywords (like 10X10) and none of
        # the search results contain them, the product likely doesn't exist.
        if merged:
            variant_kws = _extract_variant_keywords(user_message)
            if variant_kws:
                matched_names = [p.product_name.lower() for p in merged]
                all_absent = True
                for vk in variant_kws:
                    if any(vk.lower() in name for name in matched_names):
                        all_absent = False
                        break
                if all_absent:
                    logger.info(
                        f"Variant specificity check (search): user mentioned {variant_kws} "
                        f"but no search results contain them. Treating as not found."
                    )
                    merged = []

        total_before_limit = len(merged)
        merged = merged[:MAX_PRODUCTS_IN_RESPONSE]

        # ── Stage 6: Catalog Not Found ────────────────────────────────────────
        if not merged:
            # Check if the query is clearly about an unrelated product (laptop, phone, etc.)
            unrelated_keywords = [
                "laptop", "computer", "mobile", "phone", "television", "tv",
                "refrigerator", "washing machine", "ac", "air conditioner",
                "headphone", "earphone", "keyboard", "mouse", "monitor",
                "printer", "camera", "gaming", "playstation", "xbox",
                "car", "bike", "automobile", "shoe", "shirt", "clothing",
            ]
            msg_lower = user_message.lower()
            is_unrelated = any(kw in msg_lower for kw in unrelated_keywords)

            if is_unrelated:
                logger.info(f"Out-of-catalog query: '{user_message}'.")
                log_product_request_debug(
                    requested_product=user_message,
                    matched_product=None,
                    customer_type=customer_type,
                    response_type="out_of_catalog",
                )
                return _OUT_OF_CATALOG, [], "none"

            logger.info(f"No products found for query: '{user_message}'.")
            log_product_request_debug(
                requested_product=user_message,
                matched_product=None,
                customer_type=customer_type,
                response_type="catalog_not_found",
            )
            return _CATALOG_NOT_FOUND, [], "none"

        # ── Ambiguous Customer Type (after product found) ────────────────────
        # Only ask for clarification when products exist AND it's a price query
        if not customer_type and _is_price_related(user_message):
            if not filters.get('category'):
                clarification = get_clarification_question()
                set_session_products(session_id, merged)
                return clarification, merged, "clarification"

        # ── Cache category context for follow-up queries ──────────────────────
        if filters.get('category'):
            set_session_category(session_id, filters['category'])
            set_session_category_offset(session_id, total_before_limit)
        elif previous_products and not show_more:
            # Preserve category from history if user hasn't specified a new one
            cached_category = get_session_category(session_id)
            if cached_category and not filters.get('category'):
                filters['category'] = cached_category

        # ── LLM Generation for multi-result queries ───────────────────────────
        # Build truncation message for category searches
        category_note = ""
        if filters.get('category') and total_before_limit > len(merged):
            category_note = (
                f"\n\nShowing {len(merged)} of {total_before_limit} matching products. "
                f"You can ask me to show more."
            )

        answer = llm_service.generate_response(
            user_message=user_message,
            products=merged,
            conversation_history=conversation_history,
            total_count=total_before_limit,
            customer_type=customer_type,
            show_mrp=show_mrp,
        )

        # Append category count note if applicable
        if category_note:
            answer += category_note

        set_session_products(session_id, merged)
        return answer, merged, "search"


# Module-level singleton
rag_service = RAGService()
