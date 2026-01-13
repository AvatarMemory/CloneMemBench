import logging
from typing import List, Dict, Any

from clonemem.build.core.models import Person, SocialRelation
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


logger = logging.getLogger(__name__)


def build_data_models(data: Dict[str, Any], person_id: str) -> List[SocialRelation]:
    social_relation_datas = data.get("social_relations", [])
    social_relations: List[SocialRelation] = []
    for data in social_relation_datas:
        social_relation = SocialRelation(
            person_id=person_id,
            name=data["name"],
            relationship_type=data["relationship_type"],
            status=data["status"],
            closeness_score=data["closeness_score"],
            past_interactions=data["past_interactions"],
            description=data["description"]
        )
        social_relations.append(social_relation)

    return social_relations


class SocialRelationExtractor:
    def __init__(self, llm_service: LLM, ctx: GenContext):
        self.llm_service = llm_service
        self.ctx = ctx

    async def extract(self, person: Person) -> List[SocialRelation]:
        prompt = self._build_prompt(person)
        response, token_usage = await self.llm_service.ask([Message.system_message(prompt).to_dict()], response_format={"type": "json_object"}, temperature=0.3)
        await self.ctx.tracker.add(
            model=self.llm_service.model,
            generator="SocialRelationExtractor",
            prompt_name="social_rel_extractor",
            usage=token_usage,
        )
        relation_result = parse_llm_response(response)
        relations = build_data_models(relation_result, person.id)

        return relations

    def _build_prompt(self, person: Person) -> str:
        concerns_text = "\n".join([f"  - {c}" for c in person.concerns])
        interests_text = "\n".join([f"  - {i}" for i in person.interests])

        prompt = render_instruction(
            filename="social_rel_extractor.jinja",
            lang=self.ctx.lang,
            person=person,
            concerns_text=concerns_text,
            interests_text=interests_text,
        )

        return prompt
