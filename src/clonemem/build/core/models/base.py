from datetime import datetime
from pydantic import BaseModel, model_validator


class Neo4jCompatibleModel(BaseModel):
    """
    A base model that automatically converts Neo4j temporal types
    (neo4j.time.DateTime, neo4j.time.Date) to Python datetime objects.
    """
    @model_validator(mode="before")
    @classmethod
    def convert_neo4j_temporal(cls, data):
        """
        Recursively normalize all Neo4j temporal objects in dict/list structure.
        """

        try:
            from neo4j.time import DateTime as Neo4jDateTime, Date as Neo4jDate
        except ImportError:
            Neo4jDateTime = None
            Neo4jDate = None

        def normalize(value):
            # Case 1: Neo4j DateTime
            if Neo4jDateTime is not None and isinstance(value, Neo4jDateTime):
                return value.to_native()

            # Case 2: Neo4j Date
            if Neo4jDate is not None and isinstance(value, Neo4jDate):
                return datetime(value.year, value.month, value.day)

            # Case 3: dict → deep convert
            if isinstance(value, dict):
                return {k: normalize(v) for k, v in value.items()}

            # Case 4: list → deep convert
            if isinstance(value, list):
                return [normalize(v) for v in value]

            return value

        return normalize(data)
