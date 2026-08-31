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
# Stores the last-shown product list per session_id so follow-up queries
# like "Which one is cheapest?" filter from the shown products, not the full catalog.
# ──────────────────────────────────────────────
_session_product_cache: Dict[str, List[Product]] = {}
_SESSION_CACHE_MAX = 100  # Max sessions to remember


def get_session_products(session_id: str) -> List[Product]:
    """Get the last-shown products for a session."""
    return _session_product_cache.get(session_id, [])


def set_session_products(session_id: str, products: List[Product]) -> None:
    """Store the products shown for a session."""
    # Evict oldest entries if cache is too large
    if len(_session_product_cache) >= _SESSION_CACHE_MAX:
        # Remove first (oldest) entry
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

    # Check "between X and Y" first (it defines both bounds)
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
    
    # 2. Category / Subcategory
    # IMPORTANT: Check subcategories FIRST for better relevance.
    # e.g. 'floor cleaning' matches both category 'Floor Cleaning' AND
    # subcategory 'Floor Cleaner'. The subcategory is more specific and
    # gives better results (avoids showing bathroom/glass/toilet cleaners).
    subcategories = sorted(data_loader.subcategories, key=len, reverse=True)
    for subcat in subcategories:
        if subcat.lower() in message_lower:
            filters['subcategory'] = subcat
            break
    
    if 'subcategory' not in filters:
        categories = sorted(data_loader.categories, key=len, reverse=True)
        for cat in categories:
            if cat.lower() in message_lower:
                filters['category'] = cat
                # Smart refinement: if category matched, check if user's message
                # contains a word that narrows to a specific subcategory.
                # e.g. category='Floor Cleaning', user says 'floor' → subcategory='Floor Cleaner'
                cat_root = cat.lower().replace(' cleaning', '').replace(' cleaner', '').strip()
                if cat_root and len(cat_root) > 2:
                    # Find all matching subcategories
                    candidates = []
                    for subcat in subcategories:
                        sub_lower = subcat.lower()
                        if cat_root in sub_lower and sub_lower != cat.lower():
                            count = sum(1 for p in data_loader.products if p.subcategory.lower() == sub_lower)
                            if count > 0:
                                candidates.append((count, subcat))
                    if candidates:
                        # Prefer 'cleaner' over 'degreaser' when user says 'cleaning'
                        if 'clean' in message_lower:
                            cleaner_matches = [c for c in candidates if 'cleaner' in c[1].lower()]
                            if cleaner_matches:
                                candidates = cleaner_matches
                        # Pick the subcategory with the most products
                        candidates.sort(key=lambda x: -x[0])
                        filters['subcategory'] = candidates[0][1]
                        del filters['category']  # Remove category since subcategory is more specific
                        logger.info(f"Refined category '{cat}' to subcategory '{candidates[0][1]}' ({candidates[0][0]} products)")
                break

    # 3. Brand
    brands = sorted(data_loader.brands, key=len, reverse=True)
    for brand in brands:
        if brand.lower() in message_lower:
            filters['brand'] = brand
            break
            
    # 4. Semantic keyword matching for common use cases
    # When no category/subcategory/brand is found, check for action-oriented keywords
    # that map to specific product types (e.g. 'grease' → degreasers, 'mop' → mops)
    if 'subcategory' not in filters and 'category' not in filters and 'brand' not in filters:
        _KEYWORD_SUBCATEGORY_MAP = {
            'grease': ['Kitchen Degreaser', 'Floor Degreaser', 'Dishwash Liquid'],
            'degreas': ['Kitchen Degreaser', 'Floor Degreaser', 'Dishwash Liquid'],
            'mop': ['Mop', 'Mop Handle'],
            'sweep': ['Duster', 'Broom'],
            'dust': ['Duster', 'Microfiber Cloth'],
            'polish': ['Floor Polish', 'Floor Cleaner'],
            'disinfect': ['Disinfectant Cleaner'],
            'sanitiz': ['Hand Sanitizer', 'Disinfectant Cleaner'],
            'odor': ['Air Freshener', 'Room Freshener'],
            'smell': ['Air Freshener', 'Room Freshener'],
            'fragrance': ['Air Freshener', 'Room Freshener'],
            'laundry': ['Laundry Detergent'],
            'stain': ['Laundry Detergent', 'Dishwash Liquid'],
            'drain': ['Drain Cleaner'],
            'clog': ['Drain Cleaner'],
            'toilet': ['Toilet Cleaner'],
            'bathroom': ['Bathroom Cleaner', 'Toilet Cleaner', 'Disinfectant Cleaner'],
            'bowl': ['Toilet Cleaner'],
            'glass': ['Glass Cleaner'],
            'window': ['Glass Cleaner'],
            'mirror': ['Glass Cleaner'],
        }
        for keyword, subcats in _KEYWORD_SUBCATEGORY_MAP.items():
            if keyword in message_lower:
                # Find the first matching subcategory that has products
                for subcat in subcats:
                    count = sum(1 for p in data_loader.products if p.subcategory == subcat)
                    if count > 0:
                        filters['subcategory'] = subcat
                        logger.info(f"Keyword '{keyword}' mapped to subcategory '{subcat}' ({count} products)")
                        break
                if 'subcategory' in filters:
                    break

    # 5. Availability
    if "in stock" in message_lower:
        filters['availability'] = "In Stock"
    elif "out of stock" in message_lower:
        filters['availability'] = "Out of Stock"
    elif "low stock" in message_lower:
        filters['availability'] = "Low Stock"
        
    # 5. Rating (handles: "5 star", "5 stars", "5 star rating", "rating 4.5", "at least 4 stars")
    rating_match = re.search(
        r"(?:at least|above|over|more than|rating)\s*(?:\D{0,10})?([0-5](?:\.\d)?)\s*(?:stars?)?"
        r"|([0-5](?:\.\d)?)\s+stars?",
        message_lower
    )
    if rating_match:
        # group(1) = pattern1 match (keyword before number)
        # group(2) = pattern2 match (number before "stars")
        raw = rating_match.group(1) or rating_match.group(2)
        if raw:
            try:
                filters['min_rating'] = float(raw)
            except ValueError:
                pass

    # 6. SKU lookup (e.g. "SKU-KIT-0001" or "JKD0001")
    sku_match = re.search(r'\b(SKU[-]?[A-Z0-9][-A-Z0-9]{2,}|[A-Z]{2,}[0-9]{3,})\b', message, re.IGNORECASE)
    if sku_match:
        sku_raw = sku_match.group(1).replace(" ", "").upper()
        matched_sku = next((p for p in data_loader.products if p.sku.upper() == sku_raw), None)
        if matched_sku:
            filters['queries'] = [matched_sku.product_name]
            return filters

    # 7. Product Name
    products = sorted(data_loader.products, key=lambda p: len(p.product_name), reverse=True)
    exact_queries = []
    for p in products:
        # Require word boundary for product name matching to avoid partial matches
        # or just simple in-string match for now
        if len(p.product_name) > 5 and p.product_name.lower() in message_lower:
            exact_queries.append(p.product_name)
            message_lower = message_lower.replace(p.product_name.lower(), "")

    if exact_queries:
        filters['queries'] = exact_queries

    return filters




def _extract_history_context(conversation_history: List[dict]) -> dict:
    """Extract recent products, categories, or subcategories from USER messages only.
    
    IMPORTANT: We only look at user messages (role='user') because assistant responses
    contain product names from the catalog that would poison the context. For example,
    if the assistant says "Here are Sparkle Lemon Bathroom Cleaner..." the product name
    would be extracted as a query, overriding the original category context.
    """
    context = {}
    if not conversation_history:
        return context

    # Only scan user messages (skip assistant messages to avoid context poisoning)
    user_turns = [turn for turn in conversation_history if turn.get("role") == "user"]

    for turn in reversed(user_turns):
        content = turn.get("content", "")
        f = _extract_structured_filters(content)
        if 'queries' in f and 'queries' not in context:
            context['queries'] = f['queries']
        # Prefer subcategory over category for better relevance
        if 'subcategory' in f and 'subcategory' not in context:
            context['subcategory'] = f['subcategory']
        if 'category' in f and 'category' not in context and 'subcategory' not in context:
            context['category'] = f['category']
        if 'brand' in f and 'brand' not in context:
            context['brand'] = f['brand']

        if 'queries' in context or 'category' in context or 'subcategory' in context:
            break

    return context


class RAGService:
    """
    Coordinates structured search + semantic search + LLM generation.
    The search method returns the AI answer and the matched products.
    """

    def answer(self, user_message: str, conversation_history: List[dict] = None,
               session_id: str = "anonymous", previous_products: List[Product] = None) -> Tuple[str, List[Product], str]:
        """
        Main RAG pipeline entry point.

        Args:
            user_message:          The current customer question.
            conversation_history:  Previous turns from PostgreSQL (injected into LLM context).
            session_id:            Session identifier for product context caching.
            previous_products:     Products shown in the last response for this session.
                                  Used to filter follow-up queries (e.g. "cheapest?" → filter from shown).

        Returns:
            (answer: str, products: List[Product], search_method: str)
        """
        logger.info(f"RAG pipeline | message='{user_message}'")

        filters = _extract_structured_filters(user_message)

        # ── Follow-up product context: if user references previous products
        # (e.g. "Which one is cheapest?" / "Is that in stock?"), filter from
        # the previously shown products instead of re-searching the full catalog.
        use_previous_products = False
        if previous_products and not any(k in filters for k in ('queries', 'category', 'subcategory', 'brand')):
            # Detect follow-up referencing specific products from previous turn
            is_product_referral = bool(re.search(
                r"\b(it|this|that|these|those|which|cheapest|cheaper|expensive|available|stock|"
                r"price|rating|first|second|third|ones?|give|tell|what|how|find|search|look|"
                r"see|get|want|need|buy|order|more|else|other|some|best|good|top|popular|"
                r"recommend|suggest|compare|between|vs)\b",
                user_message, re.IGNORECASE
            ))
            if is_product_referral:
                use_previous_products = True
                logger.info(f"Follow-up detected. Using {len(previous_products)} previously shown products.")

        # If current message does not specify a category/subcategory/brand, check if it's
        # a follow-up referencing previous context. Note: we allow price filters (min_price,
        # max_price) to coexist with inherited context — e.g. "under 400" after "floor cleaners".
        if not use_previous_products and conversation_history and not any(k in filters for k in ('queries', 'category', 'subcategory', 'brand')):
            is_referential = bool(re.search(r"\b(it|this|that|these|those|which|cheapest|cheaper|expensive|available|stock|price|rating|first|second|ones?|those|give|tell|what|how|find|search|look|see|get|want|need|buy|order|more|else|other|some|best|good|top|popular|recommend|suggest|compare|between|vs)\b", user_message, re.IGNORECASE))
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

            logger.info(f"[INTENT] {'comparison' if is_comparison else 'single-product exact search'}")
            logger.info(f"[EXTRACTED PRODUCTS] {filters['queries']}")

            for q in filters['queries']:
                matched = next((p for p in data_loader.products if p.product_name == q), None)
                logger.info(f"[EXACT SEARCH] {q!r} -> {'FOUND' if matched else 'NOT FOUND'}")
                if matched:
                    matched_products.append(matched)

            logger.info(f"[MATCH COUNT] {len(matched_products)} of {len(filters['queries'])} products found")

            if matched_products:
                search_method = "comparison" if is_comparison else "exact"
                merged = matched_products
                logger.info(f"Exact product match(es) found: {[p.product_name for p in matched_products]}")

                # For comparison queries (multiple products), ONLY filter by price/availability/rating.
                # Do NOT filter by brand/category/subcategory — those terms were extracted from the
                # product names themselves and would incorrectly eliminate cross-brand comparison results.
                if is_comparison:
                    has_price_filters = any(
                        filters.get(k) is not None for k in ('min_price', 'max_price', 'availability', 'min_rating')
                    )
                    if has_price_filters:
                        strict_req = ProductSearchRequest(
                            query=None,
                            min_price=filters.get('min_price'),
                            max_price=filters.get('max_price'),
                            category=None,
                            subcategory=None,
                            brand=None,
                            availability=filters.get('availability'),
                            min_rating=filters.get('min_rating'),
                            limit=MAX_PRODUCTS_IN_RESPONSE * 2,
                        )
                        merged = product_search_service.search(strict_req, products_list=merged)
                        if not merged:
                            logger.info("Comparison products were filtered out by price/availability constraints.")
                else:
                    # Single-product exact search: apply all filters as before
                    has_other_filters = any(k != 'queries' and v is not None for k, v in filters.items())
                    if has_other_filters:
                        strict_req = ProductSearchRequest(
                            query=None,
                            min_price=filters.get('min_price'),
                            max_price=filters.get('max_price'),
                            category=filters.get('category'),
                            subcategory=filters.get('subcategory'),
                            brand=filters.get('brand'),
                            availability=filters.get('availability'),
                            min_rating=filters.get('min_rating'),
                            limit=MAX_PRODUCTS_IN_RESPONSE * 2,
                        )
                        merged = product_search_service.search(strict_req, products_list=merged)
                        if not merged:
                            logger.info("Exact match found, but it was filtered out by other constraints (e.g., price).")

                if merged:
                    answer = llm_service.generate_response(
                        user_message=user_message,
                        products=merged,
                        conversation_history=conversation_history,
                    )
                    # Cache shown products for follow-up queries
                    set_session_products(session_id, merged)
                    return answer, merged, search_method

        structured_results: List[Product] = []
        semantic_results: List[Product] = []
        search_method = "none"

        # ── 2. Follow-Up: Filter from previous products ──────────────────
        if use_previous_products:
            filtered = list(previous_products)

            # Detect if user is asking ABOUT a product's property (e.g. "Is it in stock?")
            # vs asking to FILTER by that property (e.g. "Show me in-stock products").
            # When referencing a specific product (it/this/that), don't filter by availability —
            # the LLM should answer about the product's actual stock status.
            is_asking_about_product = bool(re.search(
                r'\b(it|this|that|its|their)\b', user_message, re.IGNORECASE
            ))

            # Apply extracted filters (price, rating) to previous products
            if filters.get('min_price') is not None:
                filtered = [p for p in filtered if p.discounted_price >= filters['min_price']]
            if filters.get('max_price') is not None:
                filtered = [p for p in filtered if p.discounted_price <= filters['max_price']]
            # Only apply availability filter when user is NOT asking about a specific product
            if filters.get('availability') and not is_asking_about_product:
                avail = filters['availability'].lower()
                filtered = [p for p in filtered if avail in p.availability.lower()]
            if filters.get('min_rating') is not None:
                filtered = [p for p in filtered if p.rating >= filters['min_rating']]

            # Sort by relevance to the user's question
            if 'cheapest' in user_message.lower() or 'cheaper' in user_message.lower():
                filtered.sort(key=lambda p: p.discounted_price)
            elif 'expensive' in user_message.lower() or 'highest' in user_message.lower():
                filtered.sort(key=lambda p: p.discounted_price, reverse=True)
            elif 'best' in user_message.lower() or 'top' in user_message.lower() or 'rated' in user_message.lower():
                filtered.sort(key=lambda p: p.rating, reverse=True)
            elif 'available' in user_message.lower() or 'stock' in user_message.lower():
                # Prefer in-stock first
                avail_order = {"In Stock": 3, "Low Stock": 2, "Out of Stock": 1}
                filtered.sort(key=lambda p: (-avail_order.get(p.availability, 0), -p.rating))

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
        # Apply strict filters. Do not pass raw user_message to query because it contains noise.
        has_filters = any(v is not None for v in filters.values())
        
        search_req = ProductSearchRequest(
            query=None, # Already handled exact match
            min_price=filters.get('min_price'),
            max_price=filters.get('max_price'),
            category=filters.get('category'),
            subcategory=filters.get('subcategory'),
            brand=filters.get('brand'),
            availability=filters.get('availability'),
            min_rating=filters.get('min_rating'),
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
            
            # Explicitly set search method to semantic since we attempted it
            if search_method == "none":
                search_method = "semantic"
                
            if semantic_results_raw:
                # Apply the extracted structured filters to semantic results to ensure no constraint violations
                if has_filters:
                    strict_req = ProductSearchRequest(
                        query=None,
                        min_price=filters.get('min_price'),
                        max_price=filters.get('max_price'),
                        category=filters.get('category'),
                        subcategory=filters.get('subcategory'),
                        brand=filters.get('brand'),
                        availability=filters.get('availability'),
                        min_rating=filters.get('min_rating'),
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
            
            # Check if this is an ambiguous follow-up question with no context
            # e.g. "Which one is cheapest?" in a new session with no previous products
            is_ambiguous_followup = bool(re.search(
                r'^\s*(which|what|how|tell|give|show|compare|cheapest|cheaper|expensive|'
                r'best|worst|top|highest|lowest|recommend|suggest)\b',
                user_message, re.IGNORECASE
            )) and not previous_products
            
            if is_ambiguous_followup:
                # Ambiguous follow-up with no context — pass empty products so LLM asks for clarification
                logger.info(f"Ambiguous follow-up with no context. LLM will ask for clarification.")
                search_method = "clarification"
            elif user_had_explicit_filters:
                # User asked for specific criteria that matched nothing — do NOT show popular products.
                logger.info(f"Filters returned 0 results. Not showing popular products as fallback.")
            else:
                # No explicit filters and no results — show top-rated in-stock as a helpful fallback.
                all_products = data_loader.products
                popular = sorted(
                    [p for p in all_products if p.availability == "In Stock"],
                    key=lambda p: (-p.rating, p.discounted_price)
                )[:MAX_PRODUCTS_IN_RESPONSE]
                if popular:
                    semantic_results = popular
                    search_method = "popular"
                    logger.info(f"Fallback: showing {len(popular)} popular in-stock products.")

        # ── 6. Merge and Deduplicate ──────────────────────────────────────
        # Structured results take priority; fuzzy and semantic fill gaps.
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

        # Cache the shown products for follow-up queries in this session
        set_session_products(session_id, merged)

        return answer, merged, search_method

# Module-level singleton
rag_service = RAGService()
