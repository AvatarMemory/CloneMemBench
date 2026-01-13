import logging
import json
from typing import List, Dict, Any
from pathlib import Path

from clonemem.build.core.models import Person
from clonemem.build.core.models.social_relation import SocialRelation
from clonemem.build.core.models import EventConcept
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


logger = logging.getLogger(__name__)


def _load_events_library(config_path: str) -> List[Dict[str, Any]]:
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            logger.info(f"Loaded {len(data['events'])} predefined events")
            return data['events']
    except Exception as e:
        logger.error(f"Failed to load events library: {e}")
        raise


def _build_event_concepts(event_datas: List[Dict]) -> List[EventConcept]:
    event_concepts: List[EventConcept] = []
    for event in event_datas:
        event_concepts.append(
            EventConcept(
                event_name=event["event_name"],
                expected_time=str(event["approx_year"]) + "-" + str(event["approx_month"]),
                event_type=event["event_type"],
                event_desc=event["concept_desc"],
                is_fixed=True
            )
        )

    return event_concepts


class PredefinedEventSelector:
    def __init__(self, llm_service: LLM, ctx: GenContext):
        self.llm_service = llm_service
        self.ctx = ctx

        self.start_year: int = ctx.config["start_year"]
        self.duration_years: int = ctx.config["duration_years"]
        self.num_predefined_events: int = ctx.config["num_predefined_events"]

        events_config_path = str(Path(__file__).resolve().parent.parent / "config" / "predefined_events.json")
        self.events_library = _load_events_library(events_config_path)

    async def generate(
            self,
            person: Person,
            relations: List[SocialRelation],
    ) -> List[EventConcept]:
        person_profile = render_person_profile(person, relations, self.ctx.lang)
        events_desc = self._build_events_description()

        prompt = render_instruction(
            filename="predefined_event_gen.jinja",
            lang=self.ctx.lang,
            num_events=self.num_predefined_events,
            person_profile=person_profile,
            start_year=self.start_year,
            duration_years=self.duration_years,
            length_of_library=len(self.events_library),
            events_desc=events_desc
        )

        response, token_usage = await self.llm_service.ask([Message.system_message(prompt).to_dict()], response_format={"type": "json_object"}, temperature=0.6)
        await self.ctx.tracker.add(
            model=self.llm_service.model,
            generator="PredefinedEventSelector",
            prompt_name="predefined_event_gen",
            usage=token_usage,
        )
        event_data = parse_llm_response(response).get("selected_events", [])

        selected_events = _build_event_concepts(event_data)

        logger.info(f"Selected {len(selected_events)} predefined events for {person.name}")
        return selected_events

    def _build_events_description(self) -> str:
        lines = []
        for i, event in enumerate(self.events_library, 1):
            age_range = f"{event['typical_age_range'][0]}-{event['typical_age_range'][1]}岁"
            lines.append(
                f"{i}. {event['event_name']}: "
                f"{event['description']} (典型年龄: {age_range}, 标签: {event['haimson_label']})"
            )
        return "\n".join(lines)
