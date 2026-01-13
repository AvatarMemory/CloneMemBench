from neo4j import GraphDatabase, Session
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class Neo4jConnection:
    def __init__(self, uri: str, user: str, password: str, database: str = None):
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self.driver = None
        self._connect()

    def _connect(self):
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            with self.driver.session(database=self.database) as session:
                session.run("RETURN 1")
            logger.info(f"Successfully connected to Neo4j at {self.uri}, database: {self.database}")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise

    def close(self):
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")

    def get_session(self) -> Session:
        if not self.driver:
            raise RuntimeError("Database connection not established")
        return self.driver.session(database=self.database)

    def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        with self.get_session() as session:
            result = session.run(query, parameters or {})
            return [dict(record) for record in result]

    def execute_write(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        with self.get_session() as session:
            result = session.run(query, parameters or {})
            return [dict(record) for record in result]

    def create_constraints(self):
        constraints = [
            "CREATE CONSTRAINT person_id_unique IF NOT EXISTS FOR (p:Person) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT social_relation_id_unique IF NOT EXISTS FOR (s:SocialRelation) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT major_event_id_unique IF NOT EXISTS FOR (e:MajorEvent) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT phase_id_unique IF NOT EXISTS FOR (p:Phase) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT detail_event_id_unique IF NOT EXISTS FOR (d:DetailEvent) REQUIRE d.id IS UNIQUE",
        ]

        for constraint in constraints:
            try:
                self.execute_write(constraint)
                logger.info(f"Created constraint: {constraint}")
            except Exception as e:
                logger.warning(f"Constraint already exists or failed to create: {e}")

    def clear_database(self):
        logger.warning("Clearing all data from Neo4j database")
        self.execute_write("MATCH (n) DETACH DELETE n")
        logger.info("Database cleared")
