"""
Async SQLAlchemy engine, session factory, and FastAPI dependency.

Usage:
  - Call init_db() once on application startup to create tables.
  - Use get_db() as a FastAPI dependency to inject an AsyncSession.
"""

import logging

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from app.core.config import DATABASE_URL
from app.db.models import Base

logger = logging.getLogger(__name__)

# Engine is None when DATABASE_URL is not configured (graceful degradation)
_engine = None
_async_session_factory = None


def _build_engine():
    """Build the async engine lazily (only if DATABASE_URL is set)."""
    global _engine, _async_session_factory

    if not DATABASE_URL:
        logger.warning(
            "DATABASE_URL is not set. Conversation memory is DISABLED. "
            "Set DATABASE_URL in your .env file to enable PostgreSQL history."
        )
        return

    # Normalize url to asyncpg
    url = DATABASE_URL
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgresql+psycopg://"):
        url = url.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgresql+psycopg2://"):
        url = url.replace("postgresql+psycopg2://", "postgresql+asyncpg://", 1)

    try:
        _engine = create_async_engine(
            url,
            echo=False,          # Set True to log all SQL statements
            pool_pre_ping=True,  # Test connections before use
            pool_size=5,
            max_overflow=10,
        )
        _async_session_factory = async_sessionmaker(
            bind=_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        logger.info("PostgreSQL async engine created successfully.")
    except Exception as e:
        logger.error(f"Failed to create database engine: {e}")
        _engine = None
        _async_session_factory = None


# Build engine at import time
_build_engine()


async def init_db() -> None:
    """
    Create all database tables if they do not exist.
    Called once during application startup.
    """
    if _engine is None:
        logger.info("Skipping DB init — DATABASE_URL not configured.")
        return

    try:
        async with _engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables verified/created successfully.")
    except Exception as e:
        logger.error(f"Database init failed: {e}")


async def get_db():
    """
    FastAPI dependency that yields an AsyncSession.
    If the database is not configured, yields None (graceful degradation).
    """
    if _async_session_factory is None:
        yield None
        return

    async with _async_session_factory() as session:
        try:
            yield session
            if session.is_active:
                await session.commit()
        except Exception as e:
            logger.debug(f"DB session rollback on error: {e}")
            await session.rollback()
            raise
        finally:
            await session.close()

