from datetime import datetime
from pydantic import Field
from .base import Neo4jCompatibleModel
import uuid


class DetailEvent(Neo4jCompatibleModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    phase_id: str = Field(...)
    major_event_id: str = Field(...)
    event_date: datetime = Field(...)
    event_type: str = Field(...)
    description: str = Field(...)

    def to_prompt(self) -> str:
        return (
            f"DetailEvent:\n"
            f"发生时间: {self.event_date.isoformat()}\n"
            f"事件描述: {self.description}\n"
            f"事件类型: {self.event_type}\n"
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "phase_id": self.phase_id,
            "major_event_id": self.major_event_id,
            "event_date": self.event_date.isoformat(),
            "description": self.description,
            "event_type": self.event_type,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DetailEvent":
        return cls.model_validate(data)
