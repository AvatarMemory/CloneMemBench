import json
from typing import Optional, List
from .base import BaseRepository
from clonemem.build.core.models import MajorEvent
from clonemem.build.core.services.neo4j_connection import Neo4jConnection
from datetime import datetime, UTC
import logging

logger = logging.getLogger(__name__)


class MajorEventRepository(BaseRepository):
    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)
        self.label = "MajorEvent"
        self.id_field = "id"

    def create(self, event: MajorEvent) -> str:
        properties = event.to_dict()
        event_id = self.create_node(self.label, properties, "id")

        self.create_relationship(
            from_label="Person",
            from_id_field="id",
            from_id=event.person_id,
            to_label=self.label,
            to_id_field=self.id_field,
            to_id=event.id,
            rel_type="PARTICIPATED_IN"
        )

        return event_id

    def get(self, event_id: str) -> Optional[MajorEvent]:
        node = self.get_node_by_id(self.label, self.id_field, event_id)
        if not node:
            return None
        details = node.get("details")
        if isinstance(details, str):
            try:
                node["details"] = json.loads(details)
            except json.JSONDecodeError:
                raise
        return MajorEvent.from_dict(node)

    def update(self, event: MajorEvent) -> bool:
        event.updated_at = datetime.now(UTC)
        properties = event.to_dict()
        return self.update_node(self.label, self.id_field, event.id, properties)

    def delete(self, event_id: str) -> bool:
        return self.delete_node(self.label, self.id_field, event_id)

    def get_events_for_person(self, person_id: str) -> List[MajorEvent]:
        query = """
        MATCH (p:Person {id: $person_id})-[:PARTICIPATED_IN]->(e:MajorEvent)
        RETURN e
        ORDER BY e.timestamp ASC
        """
        results = self.connection.execute_query(query, {"person_id": person_id})
        return [MajorEvent.from_dict(dict(record["e"])) for record in results]

    def get_events_by_label(self, person_id: str, event_label: str) -> List[MajorEvent]:
        query = """
        MATCH (p:Person {id: $person_id})-[:PARTICIPATED_IN]->(e:MajorEvent {event_label: $event_label})
        RETURN e
        ORDER BY e.timestamp ASC
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "event_label": event_label}
        )
        return [MajorEvent.from_dict(dict(record["e"])) for record in results]

    def get_events_in_timerange(
            self,
            person_id: str,
            start_date: datetime,
            end_date: datetime
    ) -> List[MajorEvent]:
        query = """
        MATCH (p:Person {id: $person_id})-[:PARTICIPATED_IN]->(e:MajorEvent)
        WHERE datetime(e.timestamp) >= datetime($start_date)
          AND datetime(e.timestamp) <= datetime($end_date)
        RETURN e
        ORDER BY e.timestamp ASC
        """
        results = self.connection.execute_query(
            query,
            {
                "person_id": person_id,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat()
            }
        )
        return [MajorEvent.from_dict(dict(record["e"])) for record in results]
