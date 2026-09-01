"""
Structured Product Search Service.

Uses exact/partial matching and range filtering on the loaded product data.
No external API calls — operates entirely on the in-memory product list.

Supported filters:
- Free-text query  (matches name, description, category, company)
- Category
- Brand (Company)
- Price range (min / max, applied to sales rate)
- Availability
"""

import logging
import re
from typing import List, Optional

from app.models.schemas import Product, ProductSearchRequest
from app.services.data_loader import data_loader

logger = logging.getLogger(__name__)


def _normalise(text: str) -> str:
    """Lowercase and strip a string for comparison."""
    return text.strip().lower()


def _text_matches(product: Product, query: str) -> bool:
    """Return True if the query term appears in any searchable product field."""
    q = _normalise(query)
    searchable = " ".join([
        product.product_name,
        product.category,
        product.company,
        product.description,
        product.hsn_code,
    ])
    return q in _normalise(searchable)


def _keyword_matches(product: Product, keywords: List[str]) -> bool:
    """Return True if ALL keywords match the product's searchable text."""
    for kw in keywords:
        if not _text_matches(product, kw):
            return False
    return True


class ProductSearchService:
    """
    Provides structured (filter-based) product search.
    Designed to be fast and cost-free — no LLM or API calls involved.
    """

    def search(self, request: ProductSearchRequest, products_list: Optional[List[Product]] = None) -> List[Product]:
        """
        Apply all provided filters and return matching products.
        Filters are ANDed together.
        """
        products = products_list if products_list is not None else data_loader.products
        logger.info(
            f"Structured search | query='{request.query}' category='{request.category}' "
            f"brand='{request.brand}' min=Rs.{request.min_price} max=Rs.{request.max_price}"
        )

        results = products

        # ── Free-text query ──────────────────────
        if request.query:
            keywords = re.split(r"\s+", request.query.strip())
            results = [p for p in results if _keyword_matches(p, keywords)]

        # ── Category filter ──────────────────────
        if request.category:
            cat = _normalise(request.category)
            results = [p for p in results if cat in _normalise(p.category)]

        # ── Brand filter ─────────────────────────
        if request.brand:
            brand = _normalise(request.brand)
            results = [p for p in results if brand in _normalise(p.company)]

        # ── Price range filter (on effective price) ──
        if request.min_price is not None:
            results = [p for p in results if p.discounted_price >= request.min_price]
        if request.max_price is not None:
            results = [p for p in results if p.discounted_price <= request.max_price]

        # ── Availability filter ───────────────────
        if request.availability:
            avail = _normalise(request.availability)
            results = [p for p in results if avail in _normalise(p.availability)]

        def _sort_key(p: Product):
            availability_score = {"In Stock": 2, "Out of Stock": 1}.get(p.availability, 0)
            # Put zero-price items last so users see priced products first
            price = p.discounted_price
            price_score = price if price > 0 else float('inf')
            return (-availability_score, price_score)

        # Sort by availability descending, then price ascending
        results.sort(key=_sort_key)

        # Honour the limit
        limited = results[:request.limit]
        logger.info(f"Structured search returned {len(limited)} / {len(results)} results.")
        return limited

    def search_by_name(self, name: str, top_k: int = 5) -> List[Product]:
        """Find products whose name closely matches the given string."""
        name_lower = _normalise(name)
        candidates = [
            p for p in data_loader.products
            if name_lower in _normalise(p.product_name)
        ]
        def _sort_key(p: Product):
            availability_score = {"In Stock": 2, "Out of Stock": 1}.get(p.availability, 0)
            # Put zero-price items last so users see priced products first
            price = p.discounted_price
            price_score = price if price > 0 else float('inf')
            return (-availability_score, price_score)
            
        candidates.sort(key=_sort_key)
        return candidates[:top_k]

    def get_categories(self) -> List[str]:
        return data_loader.categories

    def get_brands(self) -> List[str]:
        return data_loader.companies


# Module-level singleton
product_search_service = ProductSearchService()
