import logging
from typing import Optional, List

from .base import BaseRepository
from clonemem.build.core.models import EvidenceUnit
from clonemem.build.core.services.neo4j_connection import Neo4jConnection


logger = logging.getLogger(__name__)


class EvidenceUnitRepository(BaseRepository):
    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)
        self.label = "EvidenceUnit"
        self.id_field = "id"

    def create(self, evidence: EvidenceUnit) -> str:
        properties = evidence.model_dump()
        evidence_id = self.create_node(self.label, properties, self.id_field)

        # Link to source DetailEvent
        self.create_relationship(
            from_label=self.label,
            from_id_field=self.id_field,
            from_id=evidence.id,
            to_label="DetailEvent",
            to_id_field="id",
            to_id=evidence.detail_event_id,
            rel_type="GROUNDED_IN"
        )

        return evidence_id

    def get(self, evidence_id: str) -> Optional[EvidenceUnit]:
        node = self.get_node_by_id(self.label, self.id_field, evidence_id)
        if not node:
            return None
        return EvidenceUnit.model_validate(node)

    def update(self, evidence: EvidenceUnit) -> bool:
        properties = evidence.model_dump()
        return self.update_node(self.label, self.id_field, evidence.id, properties)

    def delete(self, evidence_id: str) -> bool:
        return self.delete_node(self.label, self.id_field, evidence_id)

    def get_by_detail_event(self, detail_event_id: str) -> List[EvidenceUnit]:
        """Get all evidence units grounded in a specific detail event."""
        query = """
        MATCH (e:EvidenceUnit {detail_event_id: $detail_event_id})
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(query, {"detail_event_id": detail_event_id})
        return [
            EvidenceUnit.model_validate(dict(record["e"]))
            for record in results
        ]

    def get_by_domain(self, domain: str) -> List[EvidenceUnit]:
        """Get all evidence units in a specific life domain."""
        query = """
        MATCH (e:EvidenceUnit {domain: $domain})
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(query, {"domain": domain})
        return [EvidenceUnit.model_validate(dict(record["e"])) for record in results]

    def get_by_kind(self, kind: str) -> List[EvidenceUnit]:
        """Get all evidence units of a specific kind (fact, emotion, opinion, etc.)."""
        query = """
        MATCH (e:EvidenceUnit {kind: $kind})
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(query, {"kind": kind})
        return [EvidenceUnit.model_validate(dict(record["e"])) for record in results]

    def get_by_subject(self, subject: str) -> List[EvidenceUnit]:
        """Get all evidence units about a specific subject (self, mother, partner, etc.)."""
        query = """
        MATCH (e:EvidenceUnit {subject: $subject})
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(query, {"subject": subject})
        return [EvidenceUnit.model_validate(dict(record["e"])) for record in results]

    def get_in_date_range(
            self,
            start_date: str,
            end_date: str
    ) -> List[EvidenceUnit]:
        """Get evidence units within a date range (YYYY-MM-DD format)."""
        query = """
        MATCH (e:EvidenceUnit)
        WHERE e.event_date >= $start_date AND e.event_date <= $end_date
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(
            query,
            {"start_date": start_date, "end_date": end_date}
        )
        return [EvidenceUnit.model_validate(dict(record["e"])) for record in results]

    def get_by_topic(self, topic: str) -> List[EvidenceUnit]:
        """Get evidence units containing a specific topic in view_topics."""
        query = """
        MATCH (e:EvidenceUnit)
        WHERE $topic IN e.view_topics
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(query, {"topic": topic})
        return [EvidenceUnit.model_validate(dict(record["e"])) for record in results]

    def get_for_person(self, person_id: str) -> List[EvidenceUnit]:
        """Get all evidence units linked to a person through their detail events."""
        query = """
        MATCH (p:Person {id: $person_id})-[:HAS_DETAIL_EVENT]->(d:DetailEvent)<-[:GROUNDED_IN]-(e:EvidenceUnit)
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(query, {"person_id": person_id})
        return [EvidenceUnit.model_validate(dict(record["e"])) for record in results]

    def get_for_person_by_domain(self, person_id: str, domain: str) -> List[EvidenceUnit]:
        """Get evidence units for a person filtered by domain."""
        query = """
        MATCH (p:Person {id: $person_id})-[:HAS_DETAIL_EVENT]->(d:DetailEvent)<-[:GROUNDED_IN]-(e:EvidenceUnit)
        WHERE e.domain = $domain
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "domain": domain}
        )
        return [EvidenceUnit.model_validate(dict(record["e"])) for record in results]

    def search_by_statement(self, keyword: str) -> List[EvidenceUnit]:
        """Full-text search on statement field."""
        query = """
        MATCH (e:EvidenceUnit)
        WHERE toLower(e.statement) CONTAINS toLower($keyword)
        RETURN e
        ORDER BY e.event_date ASC
        """
        results = self.connection.execute_query(query, {"keyword": keyword})
        return [EvidenceUnit.model_validate(dict(record["e"])) for record in results]

    def bulk_create(self, evidences: List[EvidenceUnit]) -> List[str]:
        """Batch insert multiple evidence units."""
        created_ids = []
        for evidence in evidences:
            evidence_id = self.create(evidence)
            created_ids.append(evidence_id)
        return created_ids

    def delete_by_detail_event(self, detail_event_id: str) -> int:
        """Delete all evidence units grounded in a specific detail event."""
        query = """
        MATCH (e:EvidenceUnit {detail_event_id: $detail_event_id})
        DETACH DELETE e
        RETURN count(e) as deleted_count
        """
        result = self.connection.execute_write(query, {"detail_event_id": detail_event_id})
        deleted_count = result[0]["deleted_count"] if result else 0
        if deleted_count > 0:
            logger.info(f"Deleted {deleted_count} EvidenceUnit nodes for detail_event: {detail_event_id}")
        return deleted_count
