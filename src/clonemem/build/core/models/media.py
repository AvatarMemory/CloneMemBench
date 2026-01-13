from typing import List
from pydantic import Field
import uuid
from datetime import datetime
from .base import Neo4jCompatibleModel


class Media(Neo4jCompatibleModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    person_id: str = Field(...)
    detail_event_id: str = Field(...)
    event_date: datetime = Field(...)
    evidence_ids: List[str] = Field(...)

    reason: str = Field(...)
    audience: str = Field(...)

    medium: str = Field(...)  # Form of the digital trace
    content: str = Field(...)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "person_id": self.person_id,
            "detail_event_id": self.detail_event_id,
            "event_date": self.event_date.isoformat(),
            "evidence_ids": self.evidence_ids,
            "reason": self.reason,
            "audience": self.audience,
            "medium": self.medium,
            "content": self.content
        }

    def to_prompt(self) -> str:
        return (
            f"date: {self.event_date.isoformat()}\n"
            f"medium: {self.medium}\n"
            f"reason: {self.reason}\n"
            f"audience: {self.audience}\n"
            f"content: {self.content}"
        )

    @classmethod
    def from_dict(cls, data: dict) -> "Media":
        return cls.model_validate(data)
