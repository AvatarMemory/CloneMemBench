from typing import Optional, List
from .base import BaseRepository
from clonemem.build.core.models import Media
from clonemem.build.core.services.neo4j_connection import Neo4jConnection
import logging

logger = logging.getLogger(__name__)


class MediaRepository(BaseRepository):
    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)
        self.label = "Media"
        self.id_field = "id"

    def create(self, media: Media) -> str:
        properties = media.to_dict()
        media_id = self.create_node(self.label, properties, self.id_field)

        # Link to Person
        self.create_relationship(
            from_label="Person",
            from_id_field="id",
            from_id=media.person_id,
            to_label=self.label,
            to_id_field=self.id_field,
            to_id=media.id,
            rel_type="CREATED"
        )

        # Link to DetailEvent
        self.create_relationship(
            from_label=self.label,
            from_id_field=self.id_field,
            from_id=media.id,
            to_label="DetailEvent",
            to_id_field="id",
            to_id=media.detail_event_id,
            rel_type="BELONGS_TO"
        )

        # Link to all source EvidenceUnits
        for evidence_id in media.evidence_ids:
            self.create_relationship(
                from_label=self.label,
                from_id_field=self.id_field,
                from_id=media.id,
                to_label="EvidenceUnit",
                to_id_field="id",
                to_id=evidence_id,
                rel_type="DERIVED_FROM"
            )

        return media_id

    def get(self, media_id: str) -> Optional[Media]:
        node = self.get_node_by_id(self.label, self.id_field, media_id)
        if not node:
            return None
        return Media.from_dict(dict(node))

    def update(self, media: Media) -> bool:
        properties = media.to_dict()
        return self.update_node(self.label, self.id_field, media.id, properties)

    def delete(self, media_id: str) -> bool:
        return self.delete_node(self.label, self.id_field, media_id)

    # ============ Query by Relationships ============

    def get_by_person(self, person_id: str) -> List[Media]:
        """Get all media created by a person."""
        query = """
        MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media)
        RETURN m
        ORDER BY m.event_date ASC
        """
        results = self.connection.execute_query(query, {"person_id": person_id})
        return [Media.from_dict(dict(record["m"])) for record in results]

    def get_by_detail_event(self, detail_event_id: str) -> List[Media]:
        """Get all media belonging to a detail event."""
        query = """
        MATCH (m:Media)-[:BELONGS_TO]->(d:DetailEvent {id: $detail_event_id})
        RETURN m
        ORDER BY m.event_date ASC
        """
        results = self.connection.execute_query(query, {"detail_event_id": detail_event_id})
        return [Media.from_dict(dict(record["m"])) for record in results]

    def get_by_evidence(self, evidence_id: str) -> List[Media]:
        """Get all media derived from a specific evidence unit."""
        query = """
        MATCH (m:Media)-[:DERIVED_FROM]->(e:EvidenceUnit {id: $evidence_id})
        RETURN m
        ORDER BY m.event_date ASC
        """
        results = self.connection.execute_query(query, {"evidence_id": evidence_id})
        return [Media.from_dict(dict(record["m"])) for record in results]

    # ============ Query by Fields ============

    def get_by_medium(self, medium: str) -> List[Media]:
        """Get all media of a specific medium type."""
        query = """
        MATCH (m:Media {medium: $medium})
        RETURN m
        ORDER BY m.event_date ASC
        """
        results = self.connection.execute_query(query, {"medium": medium})
        return [Media.from_dict(dict(record["m"])) for record in results]

    def get_by_visibility(self, visibility: str) -> List[Media]:
        """Get all media with a specific visibility."""
        query = """
        MATCH (m:Media {visibility: $visibility})
        RETURN m
        ORDER BY m.event_date ASC
        """
        results = self.connection.execute_query(query, {"visibility": visibility})
        return [Media.from_dict(dict(record["m"])) for record in results]

    def get_by_person_and_medium(self, person_id: str, medium: str) -> List[Media]:
        """Get media for a person filtered by medium."""
        query = """
        MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media {medium: $medium})
        RETURN m
        ORDER BY m.event_date ASC
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "medium": medium}
        )
        return [Media.from_dict(dict(record["m"])) for record in results]

    def get_by_person_and_visibility(self, person_id: str, visibility: str) -> List[Media]:
        """Get media for a person filtered by visibility."""
        query = """
        MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media {visibility: $visibility})
        RETURN m
        ORDER BY m.event_date ASC
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "visibility": visibility}
        )
        return [Media.from_dict(dict(record["m"])) for record in results]

    def get_in_date_range(
            self,
            person_id: str,
            start_date: str,
            end_date: str
    ) -> List[Media]:
        """Get media within a date range (YYYY-MM-DD format)."""
        query = """
        MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media)
        WHERE m.event_date >= $start_date AND m.event_date <= $end_date
        RETURN m
        ORDER BY m.event_date ASC
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "start_date": start_date, "end_date": end_date}
        )
        return [Media.from_dict(dict(record["m"])) for record in results]

    # ============ Search ============

    def search_content(self, keyword: str, person_id: Optional[str] = None) -> List[Media]:
        """Full-text search on media content."""
        if person_id:
            query = """
            MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media)
            WHERE toLower(m.content) CONTAINS toLower($keyword)
            RETURN m
            ORDER BY m.event_date DESC
            """
            params = {"person_id": person_id, "keyword": keyword}
        else:
            query = """
            MATCH (m:Media)
            WHERE toLower(m.content) CONTAINS toLower($keyword)
            RETURN m
            ORDER BY m.event_date DESC
            """
            params = {"keyword": keyword}

        results = self.connection.execute_query(query, params)
        return [Media.from_dict(dict(record["m"])) for record in results]

    # ============ Bulk Operations ============

    def bulk_create(self, media_list: List[Media]) -> List[str]:
        """Batch insert multiple media items."""
        created_ids = []
        for media in media_list:
            media_id = self.create(media)
            created_ids.append(media_id)
        return created_ids

    def delete_by_person(self, person_id: str) -> int:
        """Delete all media for a person."""
        query = """
        MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media)
        DETACH DELETE m
        RETURN count(m) as deleted_count
        """
        result = self.connection.execute_write(query, {"person_id": person_id})
        deleted_count = result[0]["deleted_count"] if result else 0
        if deleted_count > 0:
            logger.info(f"Deleted {deleted_count} Media nodes for person: {person_id}")
        return deleted_count

    def delete_by_detail_event(self, detail_event_id: str) -> int:
        """Delete all media for a detail event."""
        query = """
        MATCH (m:Media)-[:BELONGS_TO]->(d:DetailEvent {id: $detail_event_id})
        DETACH DELETE m
        RETURN count(m) as deleted_count
        """
        result = self.connection.execute_write(query, {"detail_event_id": detail_event_id})
        deleted_count = result[0]["deleted_count"] if result else 0
        if deleted_count > 0:
            logger.info(f"Deleted {deleted_count} Media nodes for detail_event: {detail_event_id}")
        return deleted_count

    # ============ Aggregation ============

    def count_by_medium(self, person_id: str) -> dict:
        """Get count of media by medium for a person."""
        query = """
        MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media)
        RETURN m.medium as medium, count(m) as count
        """
        results = self.connection.execute_query(query, {"person_id": person_id})
        return {record["medium"]: record["count"] for record in results}

    def count_by_visibility(self, person_id: str) -> dict:
        """Get count of media by visibility for a person."""
        query = """
        MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media)
        RETURN m.visibility as visibility, count(m) as count
        """
        results = self.connection.execute_query(query, {"person_id": person_id})
        return {record["visibility"]: record["count"] for record in results}

    def get_timeline(self, person_id: str, limit: int = 100) -> List[Media]:
        """Get media timeline for a person, most recent first."""
        query = """
        MATCH (p:Person {id: $person_id})-[:CREATED]->(m:Media)
        RETURN m
        ORDER BY m.event_date DESC
        LIMIT $limit
        """
        results = self.connection.execute_query(
            query,
            {"person_id": person_id, "limit": limit}
        )
        return [Media.from_dict(dict(record["m"])) for record in results]
