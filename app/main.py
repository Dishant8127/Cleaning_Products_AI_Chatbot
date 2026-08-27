"""
FastAPI Application Entry Point.

Startup sequence:
1. Configure logging.
2. Load product data from Excel.
3. Build vector index (ChromaDB + local embeddings).
4. Register API routers.
5. Expose health check endpoint.
"""

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import (
    APP_TITLE,
    APP_VERSION,
    APP_DESCRIPTION,
    EXCEL_FILE,
)
from app.api import chat, products
from app.api import history as history_router
from app.services.data_loader import data_loader
from app.services.vector_search import vector_search_service
from app.models.schemas import HealthResponse
from app.db.database import init_db

# ──────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Lifespan: Startup & Shutdown
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown logic."""
    logger.info("=" * 60)
    logger.info(f"  {APP_TITLE} v{APP_VERSION}")
    logger.info("=" * 60)

    # Step 1: Load Excel product data
    try:
        logger.info("Loading product data from Excel...")
        data_loader.load()
        logger.info(f"Products loaded: {data_loader.total_products}")
        logger.info(f"Categories: {data_loader.categories}")
        logger.info(f"Brands: {data_loader.brands}")
    except FileNotFoundError as e:
        logger.error(f"CRITICAL: {e}")
        logger.error("Server will start but product data will not be available.")
    except Exception as e:
        logger.error(f"CRITICAL: Failed to load product data: {e}")

    # Step 2: Build vector index
    try:
        logger.info("Building semantic search index...")
        vector_search_service.build()
        logger.info("Semantic search index ready.")
    except Exception as e:
        logger.error(f"Vector index build failed: {e}. Semantic search will be unavailable.")

    # Step 3: Initialise PostgreSQL (create tables if needed)
    try:
        logger.info("Initialising PostgreSQL database...")
        await init_db()
    except Exception as e:
        logger.warning(
            f"Database initialisation skipped or failed: {e}. "
            "Conversation memory will be disabled."
        )

    logger.info("Server ready. Visit /docs for API documentation.")
    logger.info("=" * 60)

    yield  # Application runs here

    # Shutdown
    logger.info("Shutting down Cleaning Products AI Chatbot...")


# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────
app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS — open during development; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Health Check
# ──────────────────────────────────────────────
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
    description="Confirms the backend is running and shows data load status.",
)
async def health_check():
    """Quick health check used by monitoring and Zoho SalesIQ integration testing."""
    return HealthResponse(
        status="ok",
        version=APP_VERSION,
        products_loaded=data_loader.total_products,
        vector_db_ready=vector_search_service.is_ready,
        excel_file=str(EXCEL_FILE),
    )


# ──────────────────────────────────────────────
# Register Routers
# ──────────────────────────────────────────────
app.include_router(chat.router)
app.include_router(products.router)
app.include_router(history_router.router)
