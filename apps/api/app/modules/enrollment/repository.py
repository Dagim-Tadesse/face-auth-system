"""Database repository for encrypted face templates."""

from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import FaceTemplate


class EnrollmentRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get_templates_for_user(
        self, user_id: str, model_version: str | None = None
    ) -> list[FaceTemplate]:
        stmt = select(FaceTemplate).where(FaceTemplate.user_id == user_id)
        if model_version is not None:
            stmt = stmt.where(FaceTemplate.model_version == model_version)
        return list((await self.db.execute(stmt)).scalars().all())

    async def delete_templates_for_user(self, user_id: str) -> int:
        stmt = delete(FaceTemplate).where(FaceTemplate.user_id == user_id)
        result = await self.db.execute(stmt)
        await self.db.flush()
        rowcount = getattr(result, "rowcount", 0)
        return int(rowcount or 0)

    async def add_template(
        self,
        *,
        user_id: str,
        encrypted_embedding: bytes,
        model_version: str,
        pose: str,
    ) -> FaceTemplate:
        tpl = FaceTemplate(
            user_id=user_id,
            encrypted_embedding=encrypted_embedding,
            model_version=model_version,
            pose=pose,
        )
        self.db.add(tpl)
        await self.db.flush()
        return tpl
