import uuid
from typing import List, Dict
from .life_arc import LifeArc
from .detail_event import DetailEvent
from .phase import StateSnapshot
from .evidence_unit import EvidenceUnit
from .media import Media
from pydantic import BaseModel, Field


class BucketItem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    detail_event: DetailEvent = Field(...)
    state_context: StateSnapshot = Field(...)  # Current energy, pressures, life concerns
    arc_state_label: str = Field(...)
    arc_anchor_mindset: str = Field(...)  # Current internal mindset of character
    arc_trigger_logic: str = Field(...)
    arc_anchor_progress: int = Field(le=100, ge=0)
    evidence: EvidenceUnit = Field(...)
    medias: List[Media] = Field(default_factory=list)


class ArcTrajectoryBucket(BaseModel):
    bucket_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    arc_definition: LifeArc = Field(...)
    dynamic_running_summary: str = Field(default="")
    items: List[BucketItem] = Field(default_factory=list)
    new_items: List[BucketItem] = Field(default_factory=list)
    anchor_item_map: Dict[str, List[BucketItem]] = Field(default_factory=dict)

    def add_new_item(self, item: BucketItem) -> None:
        self.new_items.append(item)
        self.new_items.sort(key=lambda x: x.evidence.event_date)

    def merge_new_items(self) -> None:
        self.items.extend(self.new_items)
        self.items.sort(key=lambda x: x.evidence.event_date)

    def restore(self) -> None:
        self.new_items.clear()
