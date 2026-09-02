"""
Products API Router.

Endpoints:
  GET  /api/products/search    — Filter products with query params
  GET  /api/products/categories — List all categories
  GET  /api/products/companies — List all companies
  GET  /api/products/{product_id}     — Get a single product by ID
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
    company: Optional[str] = Query(None, description="Company name"),
    min_price: Optional[float] = Query(None, ge=0, description="Minimum price (INR)"),
    max_price: Optional[float] = Query(None, ge=0, description="Maximum price (INR)"),
    limit: int = Query(10, ge=1, le=50, description="Maximum results to return"),
):
    """Search and filter the product catalog."""
    request = ProductSearchRequest(
        query=query,
        category=category,
        company=company,
        min_price=min_price,
        max_price=max_price,
        limit=limit,
    )

    results = product_search_service.search(request)

    return ProductSearchResponse(
        results=[ProductSummary.from_product(p) for p in results],
        total_found=len(results),
        query_info={
            "query": query,
            "category": category,
            "company": company,
            "min_price": min_price,
            "max_price": max_price,
            "limit": limit,
        },
    )


@router.get(
    "/categories",
    summary="List all categories",
    description="Returns all unique product categories.",
)
async def get_categories():
    """Return available product categories."""
    return {
        "categories": data_loader.categories,
    }


@router.get(
    "/companies",
    summary="List all companies",
    description="Returns all unique company names in the product catalog.",
)
async def get_companies():
    """Return available companies."""
    return {"companies": data_loader.companies}


@router.get(
    "/{product_id}",
    response_model=ProductSummary,
    summary="Get product by ID",
    description="Retrieve a single product using its identifier.",
)
async def get_product_by_id(product_id: str):
    """Fetch a product by its ID."""
    for product in data_loader.products:
        if product.product_id.lower() == product_id.lower():
            return ProductSummary.from_product(product)

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Product with ID '{product_id}' not found.",
    )
