"""The health endpoints. Kubernetes calls /live and /ready (see the probes in k8s/deployment.yaml)."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.engine import get_session

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health", tags=["health"])

SERVICE_NAME = "Road-Network-Information-Completion API"


@router.get("/live", status_code=status.HTTP_200_OK)
async def liveness_probe():
    """Kubernetes restarts the API if this stops answering.
    It does not touch the database on purpose: if the database is down, restarting the API would not help."""
    return {"status": "alive"}


@router.get("/ready", status_code=status.HTTP_200_OK)
async def readiness_probe(db: AsyncSession = Depends(get_session)):
    """Kubernetes only sends traffic to the API while this answers 200.
    It runs a tiny query, so it answers 503 when the database can not be reached."""
    try:
        logger.debug("Readiness probe: checking database connectivity")
        await db.execute(text("SELECT 1"))
        logger.debug("Readiness probe: database connection successful")
        return {
            "status": "ready",
            "service": SERVICE_NAME,
            "database": "connected"
        }
    except Exception as e:
        logger.error(f"Readiness probe: database connection failed - {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "not ready",
                "service": SERVICE_NAME,
                "database": "disconnected",
                "error": str(e)
            }
        )
