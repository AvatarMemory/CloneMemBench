import json
import logging
from typing import Optional, List

from .base import BaseRepository
from clonemem.build.core.models import DetailEvent
from clonemem.build.core.services.neo4j_connection import Neo4jConnection
from datetime import datetime


logger = logging.getLogger(__name__)


def _parse_detail_event_node(node_dict: dict) -> DetailEvent:
    """Fix Neo4j stored JSON strings and parse to DetailEvent."""
    data = node_dict.copy()

    # details is stored as JSON string in Neo4j → convert it back to dict
    if isinstance(data.get("details"), str):
        try:
            data["details"] = json.loads(data["details"])
        except json.JSONDecodeError:
            data["details"] = {}

    return DetailEvent.from_dict(data)


class DetailEventRepository(BaseRepository):
    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)
        self.label = "DetailEvent"
        self.id_field = "id"

    def create(self, detail_event: DetailEvent) -> str:
        properties = detail_event.to_dict()
        detail_event_id = self.create_node(self.label, properties, "id")

        self.create_relationship(
            from_label=self.label,
            from_id_field=self.id_field,
            from_id=detail_event.id,
            to_label="Phase",
            to_id_field="id",
            to_id=detail_event.phase_id,
            rel_type="BELONGS_TO"
        )

        return detail_event_id

    def get(self, detail_event_id: str) -> Optional[DetailEvent]:
        node = self.get_node_by_id(self.label, self.id_field, detail_event_id)
        if not node:
            return None
        details = node.get("details")
        if isinstance(details, str):
            try:
                node["details"] = json.loads(details)
            except json.JSONDecodeError:
                raise
        return DetailEvent.from_dict(node)

    def update(self, detail_event: DetailEvent) -> bool:
        properties = detail_event.to_dict()
        return self.update_node(self.label, self.id_field, detail_event.id, properties)

    def delete(self, detail_event_id: str) -> bool:
        return self.delete_node(self.label, self.id_field, detail_event_id)

    def get_detail_events_for_phase(self, phase_id: str) -> List[DetailEvent]:
        query = """
        MATCH (d:DetailEvent)-[:BELONGS_TO]->(p:Phase {id: $id})
        RETURN d
        ORDER BY d.event_date ASC
        """
        results = self.connection.execute_query(query, {"id": phase_id})
        events = []
        for record in results:
            node = dict(record["d"])
            details_val = node.get("details")
            if isinstance(details_val, str):
                try:
                    node["details"] = json.loads(details_val)
                except json.JSONDecodeError:
                    node["details"] = {}
            events.append(DetailEvent.from_dict(node))

        return events

    def get_detail_events_for_major_event(self, major_event_id: str) -> List[DetailEvent]:
        query = """
        MATCH (d:DetailEvent {major_event_id: $major_event_id})
        RETURN d
        ORDER BY d.event_date ASC
        """
        results = self.connection.execute_query(query, {"major_event_id": major_event_id})
        return [_parse_detail_event_node(dict(record["d"])) for record in results]

    def get_detail_events_in_timerange(
            self,
            phase_id: str,
            start_date: datetime,
            end_date: datetime
    ) -> List[DetailEvent]:
        query = """
        MATCH (d:DetailEvent {id: $id})
        WHERE datetime(d.event_date) >= datetime($start_date)
          AND datetime(d.event_date) <= datetime($end_date)
        RETURN d
        ORDER BY d.event_date ASC
        """
        results = self.connection.execute_query(
            query,
            {
                "id": phase_id,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat()
            }
        )
        return [DetailEvent.from_dict(dict(record["d"])) for record in results]

