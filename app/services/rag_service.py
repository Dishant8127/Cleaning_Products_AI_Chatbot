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
from typing import List, Tuple

from app.models.schemas import Product, ProductSearchRequest
from app.services.data_loader import data_loader
from app.services.product_search import product_search_service
from app.services.vector_search import vector_search_service
from app.services.llm_service import llm_service
from app.core.config import MAX_PRODUCTS_IN_RESPONSE, VECTOR_TOP_K

logger = logging.getLogger(__name__)

# Price patterns like "under ₹500", "below 1000", "less than 200"
PRICE_UNDER_PATTERN = re.compile(
    r"(?:under|below|less\s+than|cheaper\s+than|within)\s*[₹rs.]?\s*(\d+[\d,]*)",
    re.IGNORECASE,
)
PRICE_ABOVE_PATTERN = re.compile(
    r"(?:above|over|more\s+than|greater\s+than|at\s+least)\s*[₹rs.]?\s*(\d+[\d,]*)",
    re.IGNORECASE,
)


def _extract_price_filters(message: str) -> Tuple[float | None, float | None]:
    """Extract min/max price from message. Returns (min_price, max_price)."""
    max_price = None
    min_price = None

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
    categories = sorted(data_loader.categories, key=len, reverse=True)
    for cat in categories:
        if cat.lower() in message_lower:
            filters['category'] = cat
            break
            
    if 'category' not in filters:
        subcategories = sorted(data_loader.subcategories, key=len, reverse=True)
        for subcat in subcategories:
            if subcat.lower() in message_lower:
                filters['subcategory'] = subcat
                break

    # 3. Brand
    brands = sorted(data_loader.brands, key=len, reverse=True)
    for brand in brands:
        if brand.lower() in message_lower:
            filters['brand'] = brand
            break
            
    # 4. Availability
    if "in stock" in message_lower:
        filters['availability'] = "In Stock"
    elif "out of stock" in message_lower:
        filters['availability'] = "Out of Stock"
    elif "low stock" in message_lower:
        filters['availability'] = "Low Stock"
        
    # 5. Rating
    rating_match = re.search(r"(?:at least|above|over|more than|rating|stars?).*?([0-5](?:\.\d)?)\s*stars?", message_lower)
    if rating_match:
        try:
            filters['min_rating'] = float(rating_match.group(1))
        except ValueError:
            pass

    # 6. Product Name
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
    """Extract recent products, categories, or subcategories from conversation history."""
    context = {}
    if not conversation_history:
        return context

    for turn in reversed(conversation_history):
        content = turn.get("content", "")
        f = _extract_structured_filters(content)
        if 'queries' in f and 'queries' not in context:
            context['queries'] = f['queries']
        if 'category' in f and 'category' not in context:
            context['category'] = f['category']
        if 'subcategory' in f and 'subcategory' not in context:
            context['subcategory'] = f['subcategory']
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

    def answer(self, user_message: str, conversation_history: List[dict] = None) -> Tuple[str, List[Product], str]:
        """
        Main RAG pipeline entry point.

        Args:
            user_message:         The current customer question.
            conversation_history: Previous turns from PostgreSQL (injected into LLM context).

        Returns:
            (answer: str, products: List[Product], search_method: str)
        """
        logger.info(f"RAG pipeline | message='{user_message}'")

        filters = _extract_structured_filters(user_message)

        # If current message does not specify a product or category, check if it's a follow-up referencing previous context
        if conversation_history and not any(k in filters for k in ('queries', 'category', 'subcategory', 'brand')):
            is_referential = bool(re.search(r"\b(it|this|that|these|those|which|cheapest|cheaper|expensive|available|stock|price|rating|first|second)\b", user_message, re.IGNORECASE))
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
                    return answer, merged, search_method

        structured_results: List[Product] = []
        semantic_results: List[Product] = []
        search_method = "none"

        # ── 2. Structured Search ──────────────────────────────────────────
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
        
        if has_filters and not (len(filters) == 1 and 'query' in filters):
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

        # ── 5. Merge and Deduplicate ──────────────────────────────────────
        # Structured results take priority; fuzzy and semantic fill gaps.
        merged = _deduplicate(structured_results + fuzzy_results + semantic_results)
        merged = merged[:MAX_PRODUCTS_IN_RESPONSE]

        logger.info(
            f"Merged result set: {len(merged)} products | method={search_method}"
        )

        # ── 6. LLM Generation ─────────────────────────────────────────
        answer = llm_service.generate_response(
            user_message=user_message,
            products=merged,
            conversation_history=conversation_history,
        )

        return answer, merged, search_method

# Module-level singleton
rag_service = RAGService()
