import logging
from typing import List, Dict

from clonemem.build.core.models import Person
from clonemem.build.core.models import EventConcept
from clonemem.build.core.models.social_relation import SocialRelation
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


logger = logging.getLogger(__name__)


def _build_event_desc(predefined_events: List[EventConcept]) -> str:
    if not predefined_events:
        return "(暂无)"

    lines = []
    for event in predefined_events:
        lines.append(f"{event.event_name}\n- 发生时间: {event.expected_time}\n- 事件类型: {event.event_type}\n- 事件描述: {event.event_desc}\n")
    return "\n".join(lines)


def _build_event_concepts(event_datas: List[Dict]) -> List[EventConcept]:
    event_concepts: List[EventConcept] = []
    for event in event_datas:
        event_concepts.append(
            EventConcept(
                event_name=event["event_name"],
                expected_time=str(event["approx_year"]) + "-" + str(event["approx_month"]),
                event_type=event["event_type"],
                event_desc=event["concept_desc"],
                is_fixed=False
            )
        )

    return event_concepts


class FreeEventGenerator:
    """
    Generate the seed of the free event, create gaps for future expansion of the story.
    """
    def __init__(self, llm: LLM, ctx: GenContext):
        self.llm = llm
        self.ctx = ctx
        self.start_year: int = ctx.config["start_year"]
        self.duration_years: int = ctx.config["duration_years"]
        self.num_free_events: int = ctx.config["num_free_events"]

    async def generate(
            self,
            person: Person,
            relations: List[SocialRelation],
            predefined_events: List[EventConcept],
    ) -> List[EventConcept]:
        person_profile = render_person_profile(person, relations, self.ctx.lang)
        predefined_desc = _build_event_desc(predefined_events)

        prompt = render_instruction(
            filename="free_event_gen.jinja",
            lang=self.ctx.lang,
            person_profile=person_profile,
            predefined_desc=predefined_desc,
            start_year=self.start_year,
            duration_years=self.duration_years,
            num_events=self.num_free_events
        )

        response, token_usage = await self.llm.ask([Message.system_message(prompt).to_dict()], response_format={"type": "json_object"}, temperature=0.6)
        await self.ctx.tracker.add(
            model=self.llm.model,
            generator="FreeEventGenerator",
            prompt_name="free_event_gen",
            usage=token_usage,
        )
        event_data = parse_llm_response(response).get("free_events", [])
        free_events = _build_event_concepts(event_data)

        logger.info(f"Generated {len(free_events)} free events for {person.name}")
        return free_events
