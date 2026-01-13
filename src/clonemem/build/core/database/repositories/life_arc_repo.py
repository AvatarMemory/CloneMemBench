import logging
from typing import Optional, List
from .base import BaseRepository
from clonemem.build.core.models import LifeArc
from clonemem.build.core.services.neo4j_connection import Neo4jConnection


logger = logging.getLogger(__name__)


class LifeArcRepository(BaseRepository):
    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)
        self.label = "LifeArc"
        self.id_field = "id"

    def create(self, arc: LifeArc) -> str:
        properties = arc.to_dict()
        arc_id = self.create_node(self.label, properties, "id")

        self.create_relationship(
            from_label="Person",
            from_id_field="id",
            from_id=arc.person_id,
            to_label=self.label,
            to_id_field=self.id_field,
            to_id=arc.id,
            rel_type="HAS_ARC"
        )

        return arc_id

    def get(self, arc_id: str) -> Optional[LifeArc]:
        node = self.get_node_by_id(self.label, self.id_field, arc_id)
        if not node:
            return None
        return LifeArc.from_dict(node)

    def update(self, arc: LifeArc) -> bool:
        properties = arc.to_dict()
        return self.update_node(self.label, self.id_field, arc.id, properties)

    def delete(self, arc_id: str) -> bool:
        return self.delete_node(self.label, self.id_field, arc_id)

    def get_arcs_for_person(self, person_id: str) -> List[LifeArc]:
        query = """
        MATCH (p:Person {id: $person_id})-[:HAS_ARC]->(a:LifeArc)
        RETURN a
        """
        results = self.connection.execute_query(query, {"person_id": person_id})
        return [LifeArc.from_dict(dict(record["a"])) for record in results]

    def get_arcs_by_dimension(
            self,
            person_id: str,
            dimension_type: str
    ) -> List[LifeArc]:
        query = """
        MATCH (p:Person {id: $person_id})-[:HAS_ARC]->(a:LifeArc {dimension_type: $dimension_type})
        RETURN a
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "dimension_type": dimension_type}
        )
        return [LifeArc.from_dict(dict(record["a"])) for record in results]

    def get_arc_by_subject(
            self,
            person_id: str,
            subject: str
    ) -> Optional[LifeArc]:
        query = """
        MATCH (p:Person {id: $person_id})-[:HAS_ARC]->(a:LifeArc {subject: $subject})
        RETURN a
        LIMIT 1
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "subject": subject}
        )
        if results:
            return LifeArc.from_dict(dict(results[0]["a"]))
        return None

    def search_arcs_by_subject(
            self,
            person_id: str,
            keyword: str
    ) -> List[LifeArc]:
        query = """
        MATCH (p:Person {id: $person_id})-[:HAS_ARC]->(a:LifeArc)
        WHERE a.subject CONTAINS $keyword
        RETURN a
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "keyword": keyword}
        )
        return [LifeArc.from_dict(dict(record["a"])) for record in results]

    def link_arc_to_event(
            self,
            arc_id: str,
            event_id: str,
            anchor_index: int
    ) -> bool:
        query = """
        MATCH (a:LifeArc {id: $arc_id})
        MATCH (e:MajorEvent {id: $event_id})
        MERGE (a)-[r:MANIFESTS_IN]->(e)
        SET r.anchor_index = $anchor_index
        RETURN r
        """
        results = self.connection.execute_query(
            query,
            {
                "arc_id": arc_id,
                "event_id": event_id,
                "anchor_index": anchor_index
            }
        )
        return len(results) > 0

    def get_arcs_for_event(self, event_id: str) -> List[dict]:
        query = """
        MATCH (a:LifeArc)-[r:MANIFESTS_IN]->(e:MajorEvent {id: $event_id})
        RETURN a, r.anchor_index as anchor_index
        """
        results = self.connection.execute_query(query, {"event_id": event_id})
        return [
            {
                "arc": LifeArc.from_dict(dict(record["a"])),
                "anchor_index": record["anchor_index"]
            }
            for record in results
        ]
