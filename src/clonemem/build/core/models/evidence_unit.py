from datetime import datetime
from pydantic import Field
import uuid
from .base import Neo4jCompatibleModel


class EvidenceUnit(Neo4jCompatibleModel):
    """
    A minimal grounding unit extracted from a single detail event.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique ID for this evidence unit.")
    detail_event_id: str = Field(..., description="ID of the source detail event this evidence is grounded in.")
    related_arc_id: str = Field(..., description="ID of the related arc this evidence is grounded in.")
    event_date: datetime = Field(..., description="Date of the underlying event, YYYY-MM-DD.")
    statement: str = Field(..., description="A single, self-contained grounding statement in natural language, ")
    category: str = Field(..., description="The category of the evidence unit.")
    importance: int = Field(..., description="The importance of the evidence unit.")
    significance: str = Field(..., description="TRIGGER|MANIFESTATION|RESISTANCE|ROUTINE|")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "detail_event_id": self.detail_event_id,
            "related_arc_id": self.related_arc_id,
            "event_date": self.event_date.isoformat(),
            "statement": self.statement,
            "category": self.category,
            "importance": self.importance,
            "significance": self.significance,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'EvidenceUnit':
        return cls.model_validate(data)
