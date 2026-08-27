"""
Session and message CRUD operations for conversation memory.

All functions accept an AsyncSession and operate purely on the DB layer.
They are designed to be called from the API layer (chat.py).
"""

import logging
from typing import List, Optional
from datetime import datetime, timezone

from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Session as DBSession, Message as DBMessage

logger = logging.getLogger(__name__)


async def get_or_create_session(db: Optional[AsyncSession], session_id: str) -> bool:
    """
    Ensure a session row exists for the given session_id.

    Returns:
        True if session was found or created, False if db is unavailable.
    """
    if db is None:
        return False

    try:
        result = await db.execute(
            select(DBSession).where(DBSession.session_id == session_id)
        )
        existing = result.scalar_one_or_none()

        if existing is None:
            new_session = DBSession(session_id=session_id)
            db.add(new_session)
            await db.flush()
            logger.info(f"New session created: {session_id}")
        else:
            # Update the updated_at timestamp
            existing.updated_at = datetime.now(timezone.utc)
            await db.flush()
            logger.debug(f"Existing session loaded: {session_id}")

        return True
    except Exception as e:
        logger.error(f"get_or_create_session failed for {session_id!r}: {e}")
        try:
            await db.rollback()
        except Exception:
            pass
        return False


async def save_message(
    db: Optional[AsyncSession],
    session_id: str,
    role: str,
    content: str,
) -> bool:
    """
    Save a single message (user or assistant) for the given session.

    Args:
        db:         Database session (None = graceful skip).
        session_id: The session identifier.
        role:       "user" or "assistant".
        content:    The message text.

    Returns:
        True if saved successfully, False otherwise.
    """
    if db is None:
        return False

    try:
        msg = DBMessage(session_id=session_id, role=role, content=content)
        db.add(msg)
        await db.flush()
        logger.debug(f"Message saved | session={session_id} role={role} len={len(content)}")
        return True
    except Exception as e:
        logger.error(f"save_message failed for {session_id!r}: {e}")
        try:
            await db.rollback()
        except Exception:
            pass
        return False


async def get_history(
    db: Optional[AsyncSession],
    session_id: str,
    limit: int = 20,
) -> List[dict]:
    """
    Load the most recent `limit` messages for a session in chronological order.

    Returns:
        List of dicts with keys: role, content, created_at
        Empty list if db is unavailable or session has no history.
    """
    if db is None:
        return []

    try:
        # Subquery: get the most recent `limit` messages (newest first), then reverse
        result = await db.execute(
            select(DBMessage)
            .where(DBMessage.session_id == session_id)
            .order_by(DBMessage.created_at.desc())
            .limit(limit)
        )
        rows = result.scalars().all()

        # Reverse to get chronological order (oldest first)
        rows = list(reversed(rows))

        history = [
            {
                "role": msg.role,
                "content": msg.content,
                "created_at": msg.created_at,
            }
            for msg in rows
        ]
        logger.debug(f"History loaded | session={session_id} messages={len(history)}")
        return history
    except Exception as e:
        logger.error(f"get_history failed for {session_id!r}: {e}")
        try:
            await db.rollback()
        except Exception:
            pass
        return []


async def get_session_messages(
    db: Optional[AsyncSession],
    session_id: str,
) -> List[dict]:
    """
    Load ALL messages for a session (used by the history endpoint).

    Returns:
        List of dicts with keys: role, content, created_at
    """
    if db is None:
        return []

    try:
        result = await db.execute(
            select(DBMessage)
            .where(DBMessage.session_id == session_id)
            .order_by(DBMessage.created_at.asc())
        )
        rows = result.scalars().all()
        return [
            {
                "role": msg.role,
                "content": msg.content,
                "created_at": msg.created_at,
            }
            for msg in rows
        ]
    except Exception as e:
        logger.error(f"get_session_messages failed for {session_id!r}: {e}")
        try:
            await db.rollback()
        except Exception:
            pass
        return []


async def delete_session(
    db: Optional[AsyncSession],
    session_id: str,
) -> bool:
    """
    Delete a session and all its messages (cascade).

    Returns:
        True if deleted, False if not found or db unavailable.
    """
    if db is None:
        return False

    try:
        result = await db.execute(
            select(DBSession).where(DBSession.session_id == session_id)
        )
        session = result.scalar_one_or_none()

        if session is None:
            logger.info(f"Delete requested for non-existent session: {session_id}")
            return False

        await db.execute(
            delete(DBMessage).where(DBMessage.session_id == session_id)
        )
        await db.execute(
            delete(DBSession).where(DBSession.session_id == session_id)
        )
        await db.flush()
        logger.info(f"Session deleted: {session_id}")
        return True
    except Exception as e:
        logger.error(f"delete_session failed for {session_id!r}: {e}")
        try:
            await db.rollback()
        except Exception:
            pass
        return False

