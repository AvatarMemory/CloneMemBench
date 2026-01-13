from typing import Optional, List
from .base import BaseRepository
from clonemem.build.core.models import Person
from clonemem.build.core.services.neo4j_connection import Neo4jConnection
import logging

logger = logging.getLogger(__name__)


class PersonRepository(BaseRepository):
    def __init__(self, neo4j_connection: Neo4jConnection):
        super().__init__(neo4j_connection)
        self.label = "Person"
        self.id_field = "id"

    def create(self, person: Person) -> str:
        properties = {
            "id": person.id,
            "name": person.name,
            "age": person.age,
            "gender": person.gender,
            "occupation": person.occupation,
            "education": person.education,
            "family_background": person.family_background,
            "personality_description": person.personality_description,
            "background": person.background,
            "concerns": person.concerns,
            "interests": person.interests,
            "big_five_openness": person.big_five_traits.openness,
            "big_five_conscientiousness": person.big_five_traits.conscientiousness,
            "big_five_extroversion": person.big_five_traits.extroversion,
            "big_five_agreeableness": person.big_five_traits.agreeableness,
            "big_five_neuroticism": person.big_five_traits.neuroticism,
            "updated_at": person.updated_at.isoformat()
        }
        return self.create_node(self.label, properties, "id")

    def get(self, person_id: str) -> Optional[Person]:
        node = self.get_node_by_id(self.label, self.id_field, person_id)
        if not node:
            return None

        from clonemem.build.core.models import BigFiveTraits
        from datetime import datetime

        big_five = BigFiveTraits(
            openness=node["big_five_openness"],
            conscientiousness=node["big_five_conscientiousness"],
            extroversion=node["big_five_extroversion"],
            agreeableness=node["big_five_agreeableness"],
            neuroticism=node["big_five_neuroticism"]
        )

        return Person(
            id=node["id"],
            name=node["name"],
            age=node["age"],
            gender=node["gender"],
            occupation=node["occupation"],
            education=node["education"],
            family_background=node["family_background"],
            personality_description=node["personality_description"],
            background=node["background"],
            concerns=node.get("concerns", []),
            interests=node.get("interests", []),
            big_five_traits=big_five,
            updated_at=datetime.fromisoformat(node["updated_at"])
        )

    def update(self, person: Person) -> bool:
        from datetime import datetime, UTC
        properties = {
            "name": person.name,
            "age": person.age,
            "gender": person.gender,
            "occupation": person.occupation,
            "education": person.education,
            "family_background": person.family_background,
            "personality_description": person.personality_description,
            "background": person.background,
            "concerns": person.concerns,
            "interests": person.interests,
            "big_five_openness": person.big_five_traits.openness,
            "big_five_conscientiousness": person.big_five_traits.conscientiousness,
            "big_five_extroversion": person.big_five_traits.extroversion,
            "big_five_agreeableness": person.big_five_traits.agreeableness,
            "big_five_neuroticism": person.big_five_traits.neuroticism,
            "updated_at": datetime.now(UTC).isoformat()
        }
        return self.update_node(self.label, self.id_field, person.id, properties)

    def delete(self, person_id: str) -> bool:
        return self.delete_node(self.label, self.id_field, person_id)

    def get_all(self) -> List[Person]:
        query = f"MATCH (n:{self.label}) RETURN n"
        results = self.connection.execute_query(query)
        persons = []
        for record in results:
            node = dict(record["n"])
            from src.clonemem.build.core.models import BigFiveTraits
            from datetime import datetime

            big_five = BigFiveTraits(
                openness=node["big_five_openness"],
                conscientiousness=node["big_five_conscientiousness"],
                extroversion=node["big_five_extroversion"],
                agreeableness=node["big_five_agreeableness"],
                neuroticism=node["big_five_neuroticism"]
            )

            person = Person(
                id=node["id"],
                name=node["name"],
                age=node["age"],
                gender=node["gender"],
                occupation=node["occupation"],
                education=node["education"],
                family_background=node["family_background"],
                personality_description=node["personality_description"],
                background=node["background"],
                concerns=node.get("concerns", []),
                interests=node.get("interests", []),
                big_five_traits=big_five,
                updated_at=datetime.fromisoformat(node["updated_at"])
            )
            persons.append(person)

        return persons
