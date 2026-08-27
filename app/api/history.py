"""
Conversation History API Router.

Endpoints:
  GET    /api/history/{session_id}  — Retrieve full conversation history for a session
  DELETE /api/history/{session_id}  — Delete/reset a session and all its messages
"""

import logging
from fastapi import APIRouter, HTTPException, status, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.schemas import HistoryResponse, MessageRecord
from app.db.database import get_db
from app.db.session_service import get_session_messages, delete_session

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/history", tags=["History"])


@router.get(
    "/{session_id}",
    response_model=HistoryResponse,
    summary="Get conversation history",
    description="Return the full conversation history for a given session_id.",
)
async def get_history(session_id: str, db: AsyncSession = Depends(get_db)):
    """
    Retrieve all messages for a session in chronological order.

    - Returns user and assistant turns with timestamps.
    - Returns an empty list if the session does not exist or DB is unavailable.
    """
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation history is unavailable — DATABASE_URL is not configured.",
        )

    messages = await get_session_messages(db, session_id)

    return HistoryResponse(
        session_id=session_id,
        messages=[
            MessageRecord(
                role=m["role"],
                content=m["content"],
                created_at=m["created_at"],
            )
            for m in messages
        ],
        total_messages=len(messages),
    )


@router.delete(
    "/{session_id}",
    summary="Delete conversation history",
    description="Delete all messages and the session record for a given session_id.",
)
async def clear_history(session_id: str, db: AsyncSession = Depends(get_db)):
    """
    Reset a session — useful for testing or when a user requests a fresh start.

    - Deletes all messages and the session row.
    - Subsequent messages with the same session_id will start a new session.
    """
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation history is unavailable — DATABASE_URL is not configured.",
        )

    deleted = await delete_session(db, session_id)

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )

    return {
        "status": "success",
        "message": f"Session '{session_id}' and all its messages have been deleted.",
    }
