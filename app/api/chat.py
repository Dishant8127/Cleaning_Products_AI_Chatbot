"""
Chat API Router.

Endpoints:
  POST /api/chat          — Main chatbot endpoint (Zoho SalesIQ ready)
  GET  /api/chat/reload   — Hot-reload Excel data without restarting
"""

import logging
from fastapi import APIRouter, HTTPException, status

from app.models.schemas import ChatRequest, ChatResponse, ProductSummary
from app.services.rag_service import rag_service
from app.services.data_loader import data_loader

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["Chat"])


def _to_summary(product) -> ProductSummary:
    """Convert a Product model to the API-safe ProductSummary."""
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


@router.post(
    "",
    response_model=ChatResponse,
    summary="Chat with the AI assistant",
    description=(
        "Send a customer message and receive an AI-generated answer backed by real product data. "
        "Designed to be called by Zoho SalesIQ or any external webhook."
    ),
)
async def chat(request: ChatRequest):
    """
    Main chatbot endpoint.

    - Accepts a customer message and optional session_id.
    - Runs the RAG pipeline (structured + semantic search + LLM).
    - Returns the AI answer and relevant product data as JSON.
    """
    logger.info(f"Chat request | session={request.session_id} message='{request.message}'")

    try:
        answer, products, search_method = rag_service.answer(request.message)
    except Exception as e:
        logger.error(f"RAG pipeline error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing your request. Please try again.",
        )

    return ChatResponse(
        answer=answer,
        products=[_to_summary(p) for p in products],
        session_id=request.session_id,
        search_method=search_method,
    )


@router.get(
    "/reload",
    summary="Reload product data",
    description="Reload the Excel product data without restarting the server.",
)
async def reload_data():
    """Hot-reload product data and rebuild the vector index."""
    try:
        data_loader.reload()
        from app.services.vector_search import vector_search_service
        vector_search_service.build()
        return {
            "status": "success",
            "message": f"Reloaded {data_loader.total_products} products successfully.",
        }
    except Exception as e:
        logger.error(f"Data reload failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Data reload failed: {str(e)}",
        )
