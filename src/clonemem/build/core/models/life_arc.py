from pydantic import BaseModel, Field
from typing import Literal, List, Dict, Any
from uuid import uuid4
import json


class ArcAnchor(BaseModel):
    progress: int = Field(...)
    state_label: str = Field(...)
    internal_mindset: str = Field(...)
    trigger_logic: str = Field(...)
    evidence_guide: str = Field(...)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "progress": self.progress,
            "state_label": self.state_label,
            "internal_mindset": self.internal_mindset,
            "trigger_logic": self.trigger_logic,
            "evidence_guide": self.evidence_guide,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArcAnchor":
        if isinstance(data["progress"], str):
            data = data.copy()
            data["progress"] = int(data["progress"].rstrip("%"))
        return cls.model_validate(data)


class LifeArc(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    person_id: str = Field(...)
    dimension_type: Literal["opinion", "experience", "emotion"] = Field(...)
    subject: str = Field(...)
    trajectory_summary: str = Field(...)
    anchors: List[ArcAnchor] = Field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "person_id": self.person_id,
            "dimension_type": self.dimension_type,
            "subject": self.subject,
            "trajectory_summary": self.trajectory_summary,
            "anchors": json.dumps([a.to_dict() for a in self.anchors], ensure_ascii=False),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LifeArc":
        cleaned = dict(data)
        anchors_data = cleaned.pop("anchors", "[]")
        if isinstance(anchors_data, str):
            anchors_data = json.loads(anchors_data)
        anchors = [ArcAnchor.from_dict(a) for a in anchors_data]

        instance = cls.model_validate(cleaned)
        instance.anchors = anchors
        return instance
