import json
from datetime import datetime
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from .base import Neo4jCompatibleModel
from .life_arc import ArcAnchor
import uuid


class EventConcept(BaseModel):
    event_name: str
    expected_time: str
    event_type: str
    event_desc: str
    is_fixed: bool = False


class ActiveArcSnapshot(BaseModel):
    arc_id: str = Field(...)
    subject: str = Field(...)
    current_anchor: Optional[ArcAnchor] = None
    specific_manifestation: str = Field(...)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arc_id": self.arc_id,
            "subject": self.subject,
            "current_anchor": self.current_anchor.to_dict(),
            "specific_manifestation": self.specific_manifestation,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActiveArcSnapshot":
        cleaned = dict(data)
        anchor_data = cleaned.pop("current_anchor", None)
        if isinstance(anchor_data, str):
            anchor_data = json.loads(anchor_data)
        current_anchor = ArcAnchor.from_dict(anchor_data) if anchor_data else None

        instance = cls.model_validate(cleaned)
        if current_anchor:
            instance.current_anchor = current_anchor
        return instance


class MajorEvent(Neo4jCompatibleModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    person_id: str = Field(...)
    event_name: str = Field(...)
    event_label: str = Field(...)
    start_date: datetime = Field(...)
    end_date: datetime = Field(...)
    summary: str = Field(...)
    psychological_state_summary: str = Field(...)
    active_arcs: List[ActiveArcSnapshot] = Field(default_factory=list)

    relation_impact: str = Field(...)

    # New social relationships involved in this event
    new_relation_ids: List[str] = Field(default_factory=list)

    def to_prompt(self) -> str:
        return (
            "Major Event Summary\n"
            f"Name: {self.event_name}\n"
            f"Time Range: {self.start_date.isoformat()} to {self.end_date.isoformat()}\n"
            "High-Level Description:\n"
            f"{self.summary}\n"
            "Impact on Relationships:\n"
            f"{self.relation_impact}\n\n"
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "person_id": self.person_id,
            "event_name": self.event_name,
            "event_label": self.event_label,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "summary": self.summary,
            "psychological_state_summary": self.psychological_state_summary,
            "active_arcs": json.dumps(
                [arc.to_dict() for arc in self.active_arcs],
                ensure_ascii=False
            ),
            "relation_impact": self.relation_impact,
            "new_relation_ids": self.new_relation_ids,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MajorEvent":
        cleaned = dict(data)

        active_arcs_data = cleaned.pop("active_arcs", "[]")
        if isinstance(active_arcs_data, str):
            active_arcs_data = json.loads(active_arcs_data)
        active_arcs = [ActiveArcSnapshot.from_dict(a) for a in active_arcs_data]

        new_relation_ids = cleaned.get("new_relation_ids", [])
        if isinstance(new_relation_ids, str):
            cleaned["new_relation_ids"] = json.loads(new_relation_ids)

        instance = cls.model_validate(cleaned)
        instance.active_arcs = active_arcs
        return instance
