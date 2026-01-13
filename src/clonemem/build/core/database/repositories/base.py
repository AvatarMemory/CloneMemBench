from typing import Dict, Any, List, Optional
from clonemem.build.core.services.neo4j_connection import Neo4jConnection
import logging
import json

logger = logging.getLogger(__name__)


class BaseRepository:
    def __init__(self, neo4j_connection: Neo4jConnection):
        self.connection = neo4j_connection

    def _make_safe_properties(self, properties: Dict[str, Any]) -> Dict[str, Any]:
        safe_properties = {}
        for k, v in properties.items():
            if isinstance(v, dict):
                safe_properties[k] = json.dumps(v, ensure_ascii=False)
            else:
                safe_properties[k] = v
        return safe_properties

    @staticmethod
    def convert_neo4j_types(data: dict) -> dict:
        """Convert Neo4j specific types to Python native types."""
        if data is None:
            return None

        converted = {}
        for key, value in data.items():
            if hasattr(value, 'to_native'):  # neo4j.time.DateTime, Date, Time, Duration
                converted[key] = value.to_native()
            elif isinstance(value, list):
                converted[key] = [
                    item.to_native() if hasattr(item, 'to_native') else item
                    for item in value
                ]
            elif isinstance(value, dict):
                converted[key] = BaseRepository.convert_neo4j_types(value)
            else:
                converted[key] = value
        return converted

    def create_node(self, label: str, properties: Dict[str, Any], id_field: str) -> str:
        safe_properties = {}
        for k, v in properties.items():
            if isinstance(v, dict):
                safe_properties[k] = json.dumps(v, ensure_ascii=False)
            else:
                safe_properties[k] = v

        query = f"""
        CREATE (n:{label} $properties)
        RETURN n
        """
        self.connection.execute_write(query, {"properties": safe_properties})

        node_id = properties.get(id_field)
        logger.info(f"Created {label} node with {id_field}: {node_id}")
        return node_id

    def get_node_by_id(self, label: str, id_field: str, node_id: str) -> Optional[Dict[str, Any]]:
        query = f"""
        MATCH (n:{label} {{{id_field}: $node_id}})
        RETURN n
        """
        result = self.connection.execute_query(query, {"node_id": node_id})
        if result:
            return dict(result[0]["n"])
        return None

    def update_node(self, label: str, id_field: str, node_id: str, properties: Dict[str, Any]) -> bool:
        safe_properties = self._make_safe_properties(properties)
        query = f"""
        MATCH (n:{label} {{{id_field}: $node_id}})
        SET n += $properties
        RETURN n
        """
        result = self.connection.execute_write(
            query,
            {"node_id": node_id, "properties": safe_properties}
        )
        return len(result) > 0

    def delete_node(self, label: str, id_field: str, node_id: str) -> bool:
        query = f"""
        MATCH (n:{label} {{{id_field}: $node_id}})
        DETACH DELETE n
        RETURN count(n) as deleted_count
        """
        result = self.connection.execute_write(query, {"node_id": node_id})
        deleted_count = result[0]["deleted_count"] if result else 0
        if deleted_count > 0:
            logger.info(f"Deleted {label} node: {node_id}")
        return deleted_count > 0

    def create_relationship(
            self,
            from_label: str,
            from_id_field: str,
            from_id: str,
            to_label: str,
            to_id_field: str,
            to_id: str,
            rel_type: str,
            properties: Optional[Dict[str, Any]] = None
    ) -> bool:
        props_clause = ""
        if properties:
            props_clause = "SET r += $properties"

        query = f"""
        MATCH (from:{from_label} {{{from_id_field}: $from_id}})
        MATCH (to:{to_label} {{{to_id_field}: $to_id}})
        CREATE (from)-[r:{rel_type}]->(to)
        {props_clause}
        RETURN r
        """
        result = self.connection.execute_write(
            query,
            {"from_id": from_id, "to_id": to_id, "properties": properties or {}}
        )
        success = len(result) > 0
        if success:
            logger.info(f"Created {rel_type} relationship: {from_id} -> {to_id}")
        return success

    def get_relationships(
            self,
            node_label: str,
            node_id_field: str,
            node_id: str,
            rel_type: Optional[str] = None,
            direction: str = "outgoing"
    ) -> List[Dict[str, Any]]:
        rel_pattern = f":{rel_type}" if rel_type else ""

        if direction == "outgoing":
            pattern = f"(n)-[r{rel_pattern}]->(m)"
        elif direction == "incoming":
            pattern = f"(n)<-[r{rel_pattern}]-(m)"
        else:
            pattern = f"(n)-[r{rel_pattern}]-(m)"

        query = f"""
        MATCH (n:{node_label} {{{node_id_field}: $node_id}})
        MATCH {pattern}
        RETURN r, m
        """
        return self.connection.execute_query(query, {"node_id": node_id})