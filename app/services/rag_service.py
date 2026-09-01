"""
RAG (Retrieval-Augmented Generation) Service.

Orchestrates the full chatbot pipeline:

1. Detect user intent (price query, category query, product name query, or general).
2. Run structured search if explicit filters are detected.
3. Run semantic search for free-form / descriptive queries.
4. Merge and deduplicate results.
5. Pass retrieved products + user question to the LLM.
6. Return AI-generated answer along with the product list.

This keeps all retrieval logic isolated from the API layer and the LLM layer.
"""

import logging
import re
from typing import List, Tuple, Dict

from app.models.schemas import Product, ProductSearchRequest
from app.services.data_loader import data_loader
from app.services.product_search import product_search_service
from app.services.vector_search import vector_search_service
from app.services.llm_service import llm_service
from app.core.config import MAX_PRODUCTS_IN_RESPONSE, VECTOR_TOP_K

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Session Product Context Cache
# ──────────────────────────────────────────────
_session_product_cache: Dict[str, List[Product]] = {}
_SESSION_CACHE_MAX = 100  # Max sessions to remember


def get_session_products(session_id: str) -> List[Product]:
    """Get the last-shown products for a session."""
    return _session_product_cache.get(session_id, [])


def set_session_products(session_id: str, products: List[Product]) -> None:
    """Store the products shown for a session."""
    if len(_session_product_cache) >= _SESSION_CACHE_MAX:
        oldest_key = next(iter(_session_product_cache))
        del _session_product_cache[oldest_key]
    _session_product_cache[session_id] = products

# Price patterns like "under ₹500", "below 1000", "less than 200"
PRICE_UNDER_PATTERN = re.compile(
    r"(?:under|below|less\s+than|cheaper\s+than|within)\s*[₹rs.]?\s*(\d+[\d,]*)",
    re.IGNORECASE,
)
PRICE_ABOVE_PATTERN = re.compile(
    r"(?:above|over|more\s+than|greater\s+than|at\s+least)\s*[₹rs.]?\s*(\d+[\d,]*)",
    re.IGNORECASE,
)
# Pattern for "between X and Y" or "between ₹X and ₹Y"
PRICE_BETWEEN_PATTERN = re.compile(
    r"between\s*[₹rs.]?\s*(\d+[\d,]*)\s+and\s*[₹rs.]?\s*(\d+[\d,]*)",
    re.IGNORECASE,
)


def _extract_price_filters(message: str) -> Tuple[float | None, float | None]:
    """Extract min/max price from message. Returns (min_price, max_price)."""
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
    """Remove duplicate products by product_id, preserving order."""
    seen = set()
    unique = []
    for p in products:
        if p.product_id not in seen:
            seen.add(p.product_id)
            unique.append(p)
    return unique


def _extract_structured_filters(message: str) -> dict:
    filters = {}
    message_lower = message.lower()

    # 1. Price
    min_price, max_price = _extract_price_filters(message)
    if min_price is not None: filters['min_price'] = min_price
    if max_price is not None: filters['max_price'] = max_price
    
    # 2. Category
    categories = sorted(data_loader.categories, key=len, reverse=True)
    for cat in categories:
        if cat.lower() in message_lower:
            filters['category'] = cat
            break

    # 3. Brand / Company
    brands = sorted(data_loader.companies, key=len, reverse=True)
    for brand in brands:
        if brand.lower() in message_lower:
            filters['brand'] = brand
            break
            
    # 4. Semantic keyword matching for common use cases
    if 'category' not in filters and 'brand' not in filters:
        _KEYWORD_CATEGORY_MAP = {
            'grease': ['CHEMICALS', 'GENERAL'],
            'degreas': ['CHEMICALS'],
            'mop': ['MOP'],
            'sweep': ['BRUSH&WIPPER', 'DUSTER'],
            'dust': ['Dustbin', 'DUSTER', 'STEEL DUSTBIN'],
            'polish': ['CHEMICALS', 'GENERAL'],
            'disinfect': ['CHEMICALS'],
            'sanitiz': ['CHEMICALS'],
            'odor': ['Dispenser', 'GENERAL'],
            'smell': ['Dispenser', 'GENERAL'],
            'fragrance': ['Dispenser'],
            'laundry': ['CHEMICALS', 'GENERAL'],
            'stain': ['CHEMICALS'],
            'drain': ['CHEMICALS'],
            'clog': ['CHEMICALS'],
            'toilet': ['CHEMICALS', 'BRUSH&WIPPER'],
            'bathroom': ['CHEMICALS', 'BRUSH&WIPPER'],
            'bowl': ['CHEMICALS'],
            'glass': ['CHEMICALS', 'DUSTER', 'GENERAL'],
            'window': ['CHEMICALS', 'DUSTER'],
            'mirror': ['CHEMICALS', 'DUSTER'],
            'tissue': ['TISSUE'],
            'paper': ['TISSUE'],
            'garbage': ['Garbage Bag'],
            'trash': ['Garbage Bag', 'Dustbin'],
            'bin': ['Dustbin', 'STEEL DUSTBIN'],
            'wiper': ['BRUSH&WIPPER'],
            'brush': ['BRUSH&WIPPER'],
            'machine': ['Machines'],
            'freshener': ['Bindu', 'Dispenser'],
            'bag': ['Garbage Bag'],
            'steel': ['STEEL DUSTBIN'],
        }
        for keyword, cats in _KEYWORD_CATEGORY_MAP.items():
            if keyword in message_lower:
                for cat in cats:
                    count = sum(1 for p in data_loader.products if p.category == cat)
                    if count > 0:
                        filters['category'] = cat
                        logger.info(f"Keyword '{keyword}' mapped to category '{cat}' ({count} products)")
                        break
                if 'category' in filters:
                    break

    # 5. Availability
    if "in stock" in message_lower:
        filters['availability'] = "In Stock"
    elif "out of stock" in message_lower:
        filters['availability'] = "Out of Stock"

    # 6. Exact SKU lookup (no SKUs in new data, but keep logic generic if HSN_CODE matches)
    hsn_match = re.search(r'\b(\d{6,8})\b', message)
    if hsn_match:
        hsn_raw = hsn_match.group(1)
        matched_hsn = next((p for p in data_loader.products if p.hsn_code == hsn_raw), None)
        if matched_hsn:
            filters['queries'] = [matched_hsn.product_name]
            return filters

    # 7. Product Name
    products = sorted(data_loader.products, key=lambda p: len(p.product_name), reverse=True)
    exact_queries = []
    for p in products:
        if len(p.product_name) > 5 and p.product_name.lower() in message_lower:
            exact_queries.append(p.product_name)
            message_lower = message_lower.replace(p.product_name.lower(), "")

    if exact_queries:
        filters['queries'] = exact_queries

    return filters


def _extract_history_context(conversation_history: List[dict]) -> dict:
    """Extract recent categories from USER messages only."""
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
        if 'brand' in f and 'brand' not in context:
            context['brand'] = f['brand']

        if 'queries' in context or 'category' in context:
            break

    return context


class RAGService:
    """
    Coordinates structured search + semantic search + LLM generation.
    The search method returns the AI answer and the matched products.
    """

    def answer(self, user_message: str, conversation_history: List[dict] = None,
               session_id: str = "anonymous", previous_products: List[Product] = None) -> Tuple[str, List[Product], str]:
        
        logger.info(f"RAG pipeline | message='{user_message}'")

        filters = _extract_structured_filters(user_message)

        use_previous_products = False
        if previous_products and not any(k in filters for k in ('queries', 'category', 'brand')):
            is_product_referral = bool(re.search(
                r"\b(it|this|that|these|those|which|cheapest|cheaper|expensive|available|stock|"
                r"price|first|second|third|ones?|give|tell|what|how|find|search|look|"
                r"see|get|want|need|buy|order|more|else|other|some|best|good|top|popular|"
                r"recommend|suggest|compare|between|vs)\b",
                user_message, re.IGNORECASE
            ))
            if is_product_referral:
                use_previous_products = True
                logger.info(f"Follow-up detected. Using {len(previous_products)} previously shown products.")

        if not use_previous_products and conversation_history and not any(k in filters for k in ('queries', 'category', 'brand')):
            is_referential = bool(re.search(r"\b(it|this|that|these|those|which|cheapest|cheaper|expensive|available|stock|price|first|second|ones?|those|give|tell|what|how|find|search|look|see|get|want|need|buy|order|more|else|other|some|best|good|top|popular|recommend|suggest|compare|between|vs)\b", user_message, re.IGNORECASE))
            if is_referential:
                hist_ctx = _extract_history_context(conversation_history)
                logger.info(f"Inherited history context for follow-up: {hist_ctx}")
                for k, v in hist_ctx.items():
                    if k not in filters:
                        filters[k] = v

        
        # ── 1. Exact / Comparison Match ───────────────────────────────────
        if 'queries' in filters:
            is_comparison = len(filters['queries']) > 1
            matched_products = []

            for q in filters['queries']:
                matched = next((p for p in data_loader.products if p.product_name == q), None)
                if matched:
                    matched_products.append(matched)

            if matched_products:
                search_method = "comparison" if is_comparison else "exact"
                merged = matched_products
                logger.info(f"Exact product match(es) found: {[p.product_name for p in matched_products]}")

                if is_comparison:
                    has_price_filters = any(
                        filters.get(k) is not None for k in ('min_price', 'max_price', 'availability')
                    )
                    if has_price_filters:
                        strict_req = ProductSearchRequest(
                            query=None,
                            min_price=filters.get('min_price'),
                            max_price=filters.get('max_price'),
                            category=None,
                            brand=None,
                            availability=filters.get('availability'),
                            limit=MAX_PRODUCTS_IN_RESPONSE * 2,
                        )
                        merged = product_search_service.search(strict_req, products_list=merged)
                else:
                    has_other_filters = any(k != 'queries' and v is not None for k, v in filters.items())
                    if has_other_filters:
                        strict_req = ProductSearchRequest(
                            query=None,
                            min_price=filters.get('min_price'),
                            max_price=filters.get('max_price'),
                            category=filters.get('category'),
                            brand=filters.get('brand'),
                            availability=filters.get('availability'),
                            limit=MAX_PRODUCTS_IN_RESPONSE * 2,
                        )
                        merged = product_search_service.search(strict_req, products_list=merged)

                if merged:
                    answer = llm_service.generate_response(
                        user_message=user_message,
                        products=merged,
                        conversation_history=conversation_history,
                    )
                    set_session_products(session_id, merged)
                    return answer, merged, search_method

        structured_results: List[Product] = []
        semantic_results: List[Product] = []
        search_method = "none"

        # ── 2. Follow-Up: Filter from previous products ──────────────────
        if use_previous_products:
            filtered = list(previous_products)

            is_asking_about_product = bool(re.search(
                r'\b(it|this|that|its|their)\b', user_message, re.IGNORECASE
            ))

            if filters.get('min_price') is not None:
                filtered = [p for p in filtered if p.discounted_price >= filters['min_price']]
            if filters.get('max_price') is not None:
                filtered = [p for p in filtered if p.discounted_price <= filters['max_price']]
            if filters.get('availability') and not is_asking_about_product:
                avail = filters['availability'].lower()
                filtered = [p for p in filtered if avail in p.availability.lower()]

            if 'cheapest' in user_message.lower() or 'cheaper' in user_message.lower():
                filtered.sort(key=lambda p: p.discounted_price)
            elif 'expensive' in user_message.lower() or 'highest' in user_message.lower():
                filtered.sort(key=lambda p: p.discounted_price, reverse=True)
            elif 'available' in user_message.lower() or 'stock' in user_message.lower():
                avail_order = {"In Stock": 2, "Out of Stock": 1}
                filtered.sort(key=lambda p: (-avail_order.get(p.availability, 0), p.discounted_price))

            if filtered:
                merged = filtered[:MAX_PRODUCTS_IN_RESPONSE]
                search_method = "context"
                logger.info(f"Follow-up filter: {len(filtered)} products from previous {len(previous_products)} shown.")
                answer = llm_service.generate_response(
                    user_message=user_message,
                    products=merged,
                    conversation_history=conversation_history,
                )
                set_session_products(session_id, merged)
                return answer, merged, search_method
            else:
                logger.info("Follow-up filter returned 0 results. Falling through to full search.")

        # ── 3. Structured Search ──────────────────────────────────────────
        has_filters = any(v is not None for v in filters.values())
        
        search_req = ProductSearchRequest(
            query=None,
            min_price=filters.get('min_price'),
            max_price=filters.get('max_price'),
            category=filters.get('category'),
            brand=filters.get('brand'),
            availability=filters.get('availability'),
            limit=MAX_PRODUCTS_IN_RESPONSE * 2,
        )
        
        if has_filters and not (len(filters) == 1 and 'queries' in filters):
            structured_results = product_search_service.search(search_req)
            if structured_results:
                search_method = "structured"
                logger.info(f"Structured search found {len(structured_results)} products using filters {filters}.")

        # ── 3. Fuzzy Matching Fallback ────────────────────────────────────
        fuzzy_results: List[Product] = []
        if not structured_results:
            if len(user_message.split()) <= 4:
                import difflib
                msg_lower = user_message.lower()
                for p in data_loader.products:
                    score = difflib.SequenceMatcher(None, msg_lower, p.product_name.lower()).ratio()
                    if score > 0.8:
                        fuzzy_results.append((score, p))
                
                if fuzzy_results:
                    fuzzy_results.sort(key=lambda x: x[0], reverse=True)
                    fuzzy_results = [f[1] for f in fuzzy_results]
                    search_method = "fuzzy"
                    logger.info(f"Fuzzy match found {len(fuzzy_results)} highly similar products.")

        # ── 4. Semantic Search Fallback ───────────────────────────────────
        if vector_search_service.is_ready and not fuzzy_results:
            semantic_results_raw = vector_search_service.search(
                user_message, top_k=VECTOR_TOP_K * 2
            )
            
            if search_method == "none":
                search_method = "semantic"
                
            if semantic_results_raw:
                if has_filters:
                    strict_req = ProductSearchRequest(
                        query=None,
                        min_price=filters.get('min_price'),
                        max_price=filters.get('max_price'),
                        category=filters.get('category'),
                        brand=filters.get('brand'),
                        availability=filters.get('availability'),
                        limit=MAX_PRODUCTS_IN_RESPONSE * 2,
                    )
                    semantic_results = product_search_service.search(strict_req, products_list=semantic_results_raw)
                else:
                    semantic_results = semantic_results_raw

                if semantic_results:
                    if search_method == "structured":
                        search_method = "hybrid"
                    logger.info(f"Semantic search (filtered) found {len(semantic_results)} products.")

        # ── 5. Fallback: no filters + no results → decide what to show ──
        if not structured_results and not fuzzy_results and not semantic_results:
            user_had_explicit_filters = has_filters and not (len(filters) == 1 and 'query' in filters)
            
            is_ambiguous_followup = bool(re.search(
                r'^\s*(which|what|how|tell|give|show|compare|cheapest|cheaper|expensive|'
                r'best|worst|top|highest|lowest|recommend|suggest)\b',
                user_message, re.IGNORECASE
            )) and not previous_products
            
            if is_ambiguous_followup:
                logger.info(f"Ambiguous follow-up with no context. LLM will ask for clarification.")
                search_method = "clarification"
            elif user_had_explicit_filters:
                logger.info(f"Filters returned 0 results. Not showing popular products as fallback.")
            else:
                all_products = data_loader.products
                popular = sorted(
                    [p for p in all_products if p.availability == "In Stock"],
                    key=lambda p: p.discounted_price
                )[:MAX_PRODUCTS_IN_RESPONSE]
                if popular:
                    semantic_results = popular
                    search_method = "popular"
                    logger.info(f"Fallback: showing {len(popular)} popular in-stock products.")

        # ── 6. Merge and Deduplicate ──────────────────────────────────────
        merged = _deduplicate(structured_results + fuzzy_results + semantic_results)
        merged = merged[:MAX_PRODUCTS_IN_RESPONSE]

        logger.info(
            f"Merged result set: {len(merged)} products | method={search_method}"
        )

        # ── 7. LLM Generation ─────────────────────────────────────────
        answer = llm_service.generate_response(
            user_message=user_message,
            products=merged,
            conversation_history=conversation_history,
        )

        set_session_products(session_id, merged)

        return answer, merged, search_method

# Module-level singleton
rag_service = RAGService()
