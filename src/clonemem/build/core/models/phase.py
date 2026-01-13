import json
from datetime import datetime
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import uuid


class ArcProgressSnapshot(BaseModel):
    arc_id: str
    current_stance: str = Field(...)
    expression_style: str = Field(...)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arc_id": self.arc_id,
            "current_stance": self.current_stance,
            "expression_style": self.expression_style,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArcProgressSnapshot":
        return cls.model_validate(data)


class StateSnapshot(BaseModel):
    energy_level: int = Field(..., ge=1, le=10)
    stress_level: int = Field(..., ge=1, le=10)

    dominant_emotion: str = Field(...)
    emotional_logic: str = Field(...)  # What leads to current emotion

    current_focus: List[str] = Field(default_factory=list)  # What protagonist concerns about at current stage?
    active_arcs_status: List[ArcProgressSnapshot] = Field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "energy_level": self.energy_level,
            "stress_level": self.stress_level,
            "dominant_emotion": self.dominant_emotion,
            "emotional_logic": self.emotional_logic,
            "current_focus": self.current_focus,
            "active_arcs_status": [a.to_dict() for a in self.active_arcs_status],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StateSnapshot":
        cleaned = dict(data)
        # 解析 active_arcs_status
        arcs_data = cleaned.pop("active_arcs_status", [])
        if isinstance(arcs_data, str):
            arcs_data = json.loads(arcs_data)
        active_arcs = [ArcProgressSnapshot.from_dict(a) for a in arcs_data]

        focus = cleaned.get("current_focus", [])
        if isinstance(focus, str):
            cleaned["current_focus"] = json.loads(focus)

        instance = cls.model_validate(cleaned)
        instance.active_arcs_status = active_arcs
        return instance


class Phase(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    major_event_id: str = Field(...)
    phase_name: str = Field(...)
    description: str = Field(...)
    start_date: datetime = Field(...)
    end_date: datetime = Field(...)
    order: int = Field(..., ge=1)
    daily_routine_adjustment: str = ""
    interaction_strategy: str = ""
    init_snapshot: Optional[StateSnapshot] = None
    end_snapshot: Optional[StateSnapshot] = None

    def to_dict(self) -> dict:
        data = {
            "id": self.id,
            "major_event_id": self.major_event_id,
            "phase_name": self.phase_name,
            "description": self.description,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "order": self.order,
            "daily_routine_adjustment": self.daily_routine_adjustment,
            "interaction_strategy": self.interaction_strategy,
            "init_snapshot": json.dumps(
                self.init_snapshot.to_dict() if self.init_snapshot else None,
                ensure_ascii=False
            ),
            "end_snapshot": json.dumps(
                self.end_snapshot.to_dict() if self.end_snapshot else None,
                ensure_ascii=False
            ),
        }

        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Phase":
        cleaned = dict(data)

        init_data = cleaned.pop("init_snapshot", None)
        if isinstance(init_data, str):
            init_data = json.loads(init_data) if init_data else None
        init_snapshot = StateSnapshot.from_dict(init_data) if init_data else None

        end_data = cleaned.pop("end_snapshot", None)
        if isinstance(end_data, str):
            end_data = json.loads(end_data) if end_data else None
        end_snapshot = StateSnapshot.from_dict(end_data) if end_data else None

        instance = cls.model_validate(cleaned)
        instance.init_snapshot = init_snapshot
        instance.end_snapshot = end_snapshot
        return instance
