from datetime import datetime, UTC
from typing import Literal, List
from pydantic import BaseModel, Field
import uuid


class SocialRelation(BaseModel):
    relation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    person_id: str = Field(...)  # Protagonist ID
    name: str = Field(..., max_length=100)
    relationship_type: str = Field(...)
    status: Literal["active", "distant", "deceased"] = Field(default="active")
    closeness_score: int = Field(..., ge=0, le=10)
    description: str = Field(...)
    past_interactions: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict:
        return {
            "id": self.relation_id,
            "person_id": self.person_id,
            "name": self.name,
            "relationship_type": self.relationship_type,
            "status": self.status,
            "closeness_score": self.closeness_score,
            "description": self.description,
            "past_interactions": self.past_interactions,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SocialRelation":
        pis = data.get("past_interactions", [])
        if pis is None:
            pis = []
        return cls.model_validate({
            **data,
            "past_interactions": pis,
        })
