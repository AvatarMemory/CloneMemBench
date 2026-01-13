import logging
from typing import Optional, List
from datetime import datetime, UTC

from .base import BaseRepository
from clonemem.build.core.models import SocialRelation
from clonemem.build.core.services.neo4j_connection import Neo4jConnection


logger = logging.getLogger(__name__)


class SocialRelationRepository(BaseRepository):
    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)
        self.label = "SocialRelation"
        self.id_field = "id"

    def create(self, relation: SocialRelation) -> str:
        properties = relation.to_dict()
        relation_id = self.create_node(self.label, properties, "id")

        self.create_relationship(
            from_label="Person",
            from_id_field="id",
            from_id=relation.person_id,
            to_label=self.label,
            to_id_field=self.id_field,
            to_id=relation.relation_id,
            rel_type="HAS_RELATIONSHIP"
        )

        return relation_id

    def get(self, relation_id: str) -> Optional[SocialRelation]:
        node = self.get_node_by_id(self.label, self.id_field, relation_id)
        if not node:
            return None
        return SocialRelation.from_dict(node)

    def update(self, relation: SocialRelation) -> bool:
        relation.updated_at = datetime.now(UTC)
        properties = relation.to_dict()
        return self.update_node(self.label, self.id_field, relation.relation_id, properties)

    def delete(self, relation_id: str) -> bool:
        return self.delete_node(self.label, self.id_field, relation_id)

    def get_relations_for_person(self, person_id: str) -> List[SocialRelation]:
        query = """
        MATCH (p:Person {id: $person_id})-[:HAS_RELATIONSHIP]->(r:SocialRelation)
        RETURN r
        ORDER BY r.closeness_score DESC
        """
        results = self.connection.execute_query(query, {"person_id": person_id})
        return [SocialRelation.from_dict(dict(record["r"])) for record in results]

    def update_relation_status(self, relation_id: str, new_status: str, description: str = None) -> bool:
        properties = {
            "status": new_status,
            "updated_at": datetime.now(UTC).isoformat()
        }
        if description:
            properties["description"] = description

        return self.update_node(self.label, self.id_field, relation_id, properties)

    def update_closeness_score(self, relation_id: str, new_score: int) -> bool:
        if not 1 <= new_score <= 10:
            raise ValueError("Closeness score must be between 1 and 10")

        properties = {
            "closeness_score": new_score,
            "updated_at": datetime.now(UTC).isoformat()
        }
        return self.update_node(self.label, self.id_field, relation_id, properties)
