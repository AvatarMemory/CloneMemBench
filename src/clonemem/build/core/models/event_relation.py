from typing import Literal
from pydantic import BaseModel, Field
import uuid


class MajorEventRelation(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    from_event_id: str = Field(...)
    to_event_id: str = Field(...)
    relation_type: Literal["TRIGGERED", "INFLUENCED"] = Field(...)
    description: str = Field(...)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "from_event_id": self.from_event_id,
            "to_event_id": self.to_event_id,
            "relation_type": self.relation_type,
            "description": self.description
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MajorEventRelation":
        return cls.model_validate(data)
