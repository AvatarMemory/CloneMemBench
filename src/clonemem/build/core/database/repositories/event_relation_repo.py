import logging
from typing import List

from .base import BaseRepository
from clonemem.build.core.models import MajorEventRelation
from clonemem.build.core.services.neo4j_connection import Neo4jConnection


logger = logging.getLogger(__name__)


class EventRelationRepository(BaseRepository):
    """大事件关系数据访问层"""

    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)

    def create(self, relation: MajorEventRelation) -> str:
        properties = {
            "id": relation.id,
            "description": relation.description,
            "created_at": relation.created_at.isoformat()
        }

        self.create_relationship(
            from_label="MajorEvent",
            from_id_field="id",
            from_id=relation.from_event_id,
            to_label="MajorEvent",
            to_id_field="id",
            to_id=relation.to_event_id,
            rel_type=relation.relation_type,
            properties=properties
        )

        return relation.id

    def get_outgoing_relations(self, event_id: str) -> List[MajorEventRelation]:
        query = """
        MATCH (e1:MajorEvent {id: $id})-[r]->(e2:MajorEvent)
        RETURN r, e2.id as to_event_id, type(r) as rel_type
        """
        results = self.connection.execute_query(query, {"id": event_id})

        relations = []
        for record in results:
            rel_data = dict(record["r"])
            relations.append(MajorEventRelation(
                relation_id=rel_data.get("id", ""),
                from_event_id=event_id,
                to_event_id=record["to_event_id"],
                relation_type=record["rel_type"],
                description=rel_data.get("description", "")
            ))

        return relations

    def get_incoming_relations(self, event_id: str) -> List[MajorEventRelation]:
        query = """
        MATCH (e1:MajorEvent)-[r]->(e2:MajorEvent {id: $id})
        RETURN r, e1.id as from_event_id, type(r) as rel_type
        """
        results = self.connection.execute_query(query, {"id": event_id})

        relations = []
        for record in results:
            rel_data = dict(record["r"])
            relations.append(MajorEventRelation(
                relation_id=rel_data.get("id", ""),
                from_event_id=record["from_event_id"],
                to_event_id=event_id,
                relation_type=record["rel_type"],
                description=rel_data.get("description", "")
            ))

        return relations

    def get_all_relations_for_event(self, event_id: str) -> List[MajorEventRelation]:
        outgoing = self.get_outgoing_relations(event_id)
        incoming = self.get_incoming_relations(event_id)
        return outgoing + incoming

    def get_all_relations_for_person(self, person_id: str) -> List[MajorEventRelation]:
        query = """
        MATCH (p:Person {id: $person_id})-[:PARTICIPATED_IN]->(e1:MajorEvent)
        MATCH (e1)-[r]->(e2:MajorEvent)
        RETURN r, e1.id as from_event_id, e2.id as to_event_id, type(r) as rel_type
        """
        results = self.connection.execute_query(query, {"person_id": person_id})

        relations = []
        for record in results:
            rel_data = dict(record["r"])
            relations.append(MajorEventRelation(
                relation_id=rel_data.get("id", ""),
                from_event_id=record["from_event_id"],
                to_event_id=record["to_event_id"],
                relation_type=record["rel_type"],
                description=rel_data.get("description", "")
            ))

        return relations

    def delete(self, from_event_id: str, to_event_id: str, relation_type: str) -> bool:
        query = f"""
        MATCH (e1:MajorEvent {{id: $from_event_id}})-[r:{relation_type}]->(e2:MajorEvent {{id: $to_event_id}})
        DELETE r
        RETURN count(r) as deleted_count
        """
        result = self.connection.execute_write(
            query,
            {"from_event_id": from_event_id, "to_event_id": to_event_id}
        )
        deleted_count = result[0]["deleted_count"] if result else 0
        return deleted_count > 0
