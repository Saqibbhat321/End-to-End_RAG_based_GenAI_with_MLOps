"""SQLAlchemy async engine, session factory, and declarative base."""

from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


# Async engine
engine = create_async_engine(
    settings.database_url,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_timeout=settings.db_pool_timeout,
    pool_pre_ping=True,
    echo=settings.debug,
)

# Session factory
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields an async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Create all tables and seed system user."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables initialised")
    await seed_system_user()


async def seed_system_user() -> None:
    """Ensure the system user (id=000...001) exists for anonymous uploads."""
    import uuid
    from sqlalchemy import text

    system_user_id = uuid.UUID("00000000-0000-0000-0000-000000000001")
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("SELECT id FROM users WHERE id = :id"),
            {"id": str(system_user_id)},
        )
        if result.fetchone() is None:
            await session.execute(
                text(
                    "INSERT INTO users (id, email, username, hashed_password, full_name, is_active, is_superuser, role) "
                    "VALUES (:id, :email, :username, :pwd, :name, true, true, 'admin')"
                ),
                {
                    "id": str(system_user_id),
                    "email": "system@rag.local",
                    "username": "system",
                    "pwd": "$2b$12$placeholder_hashed_password_value",
                    "name": "System User",
                },
            )
            await session.commit()
            logger.info("System user seeded")


async def drop_db() -> None:
    """Drop all tables (testing only)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    logger.warning("All database tables dropped")
