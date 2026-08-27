"""
Products API Router.

Endpoints:
  GET  /api/products/search    — Filter products with query params
  GET  /api/products/categories — List all categories
  GET  /api/products/brands    — List all brands
  GET  /api/products/{sku}     — Get a single product by SKU
"""

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Query, status

from app.models.schemas import (
    ProductSearchRequest,
    ProductSearchResponse,
    ProductSummary,
)
from app.services.product_search import product_search_service
from app.services.data_loader import data_loader

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/products", tags=["Products"])


def _to_summary(product) -> ProductSummary:
    return ProductSummary(
        product_id=product.product_id,
        product_name=product.product_name,
        category=product.category,
        subcategory=product.subcategory,
        brand=product.brand,
        price_inr=product.price_inr,
        discount_percent=product.discount_percent,
        discounted_price=product.discounted_price,
        size_variant=product.size_variant,
        unit_type=product.unit_type,
        availability=product.availability,
        rating=product.rating,
        sku=product.sku,
        description=product.description,
    )


@router.get(
    "/search",
    response_model=ProductSearchResponse,
    summary="Search and filter products",
    description=(
        "Search products using one or more filters. "
        "All filters are optional and are ANDed together. "
        "Price filtering uses the effective discounted price."
    ),
)
async def search_products(
    query: Optional[str] = Query(None, description="Free-text search"),
    category: Optional[str] = Query(None, description="Category name"),
    subcategory: Optional[str] = Query(None, description="Subcategory name"),
    brand: Optional[str] = Query(None, description="Brand name"),
    min_price: Optional[float] = Query(None, ge=0, description="Minimum price (INR)"),
    max_price: Optional[float] = Query(None, ge=0, description="Maximum price (INR)"),
    availability: Optional[str] = Query(None, description="In Stock / Low Stock / Out of Stock"),
    min_rating: Optional[float] = Query(None, ge=0, le=5, description="Minimum rating (0-5)"),
    limit: int = Query(10, ge=1, le=50, description="Maximum results to return"),
):
    """Search and filter the product catalog."""
    request = ProductSearchRequest(
        query=query,
        category=category,
        subcategory=subcategory,
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        availability=availability,
        min_rating=min_rating,
        limit=limit,
    )

    results = product_search_service.search(request)

    return ProductSearchResponse(
        results=[_to_summary(p) for p in results],
        total_found=len(results),
        query_info={
            "query": query,
            "category": category,
            "subcategory": subcategory,
            "brand": brand,
            "min_price": min_price,
            "max_price": max_price,
            "availability": availability,
            "min_rating": min_rating,
            "limit": limit,
        },
    )


@router.get(
    "/categories",
    summary="List all categories",
    description="Returns all unique product categories and subcategories.",
)
async def get_categories():
    """Return available product categories and subcategories."""
    return {
        "categories": data_loader.categories,
        "subcategories": data_loader.subcategories,
    }


@router.get(
    "/brands",
    summary="List all brands",
    description="Returns all unique brand names in the product catalog.",
)
async def get_brands():
    """Return available brands."""
    return {"brands": data_loader.brands}


@router.get(
    "/{sku}",
    response_model=ProductSummary,
    summary="Get product by SKU",
    description="Retrieve a single product using its SKU identifier.",
)
async def get_product_by_sku(sku: str):
    """Fetch a product by its SKU."""
    for product in data_loader.products:
        if product.sku.lower() == sku.lower():
            return _to_summary(product)

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Product with SKU '{sku}' not found.",
    )
