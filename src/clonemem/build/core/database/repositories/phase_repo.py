import logging
from typing import Optional, List

from .base import BaseRepository
from clonemem.build.core.models import Phase
from clonemem.build.core.services.neo4j_connection import Neo4jConnection


logger = logging.getLogger(__name__)


class PhaseRepository(BaseRepository):
    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)
        self.label = "Phase"
        self.id_field = "id"

    def create(self, phase: Phase) -> str:
        properties = phase.to_dict()
        phase_id = self.create_node(self.label, properties, "id")

        self.create_relationship(
            from_label=self.label,
            from_id_field=self.id_field,
            from_id=phase.id,
            to_label="MajorEvent",
            to_id_field="id",
            to_id=phase.major_event_id,
            rel_type="BELONGS_TO"
        )

        return phase_id

    def get(self, phase_id: str) -> Optional[Phase]:
        node = self.get_node_by_id(self.label, self.id_field, phase_id)
        if not node:
            return None
        return Phase.from_dict(node)

    def update(self, phase: Phase) -> bool:
        properties = phase.to_dict()
        return self.update_node(self.label, self.id_field, phase.id, properties)

    def delete(self, phase_id: str) -> bool:
        return self.delete_node(self.label, self.id_field, phase_id)

    def get_phases_for_event(self, major_event_id: str) -> List[Phase]:
        query = """
        MATCH (p:Phase)-[:BELONGS_TO]->(e:MajorEvent {id: $id})
        RETURN p
        ORDER BY p.order ASC
        """
        results = self.connection.execute_query(query, {"id": major_event_id})
        return [Phase.from_dict(dict(record["p"])) for record in results]

    def get_phase_by_order(self, major_event_id: str, order: int) -> Optional[Phase]:
        query = """
        MATCH (p:Phase {major_event_id: $id, order: $order})
        RETURN p
        """
        results = self.connection.execute_query(
            query,
            {"id": major_event_id, "order": order}
        )
        if results:
            return Phase.from_dict(dict(results[0]["p"]))
        return None
