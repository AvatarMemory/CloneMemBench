from typing import List, Dict

from clonemem.build.core.models import EventConcept, ArcAnchor, LifeArc
from clonemem.build.core.models import Person, SocialRelation
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


def _build_event_desc(events: List[EventConcept]) -> str:
    if not events:
        return "(暂无)"

    lines = []
    for event in events:
        lines.append(f"{event.event_name}\n- 发生时间: {event.expected_time}\n- 事件类型: {event.event_type}\n- 事件描述: {event.event_desc}\n")
    return "\n".join(lines)


def _build_life_arc_data(arc_data: List[Dict], person_id: str) -> List[LifeArc]:
    life_arcs = []
    for arc in arc_data:
        life_arc = LifeArc(
            id=arc["life_arc_id"],
            person_id=person_id,
            dimension_type=arc["dimension_type"],
            subject=arc["subject"],
            trajectory_summary=arc["trajectory_summary"]
        )
        for anchor in arc["anchors"]:
            life_arc.anchors.append(ArcAnchor(
                progress=int(anchor["progress"].strip().rstrip('%')),
                state_label=anchor["state_label"],
                internal_mindset=anchor.get("internal_mindset", ""),
                trigger_logic=anchor["trigger_logic"],
                evidence_guide=anchor.get("evidence_guide"),
            ))

        life_arcs.append(life_arc)

    return life_arcs


class LifeArcGenerator:
    def __init__(self, llm: LLM, ctx: GenContext):
        self.llm = llm
        self.ctx = ctx
        self.duration_years = ctx.config["duration_years"]

    async def generate(self, person: Person, relations: List[SocialRelation], event_concepts: List[EventConcept]) -> List[LifeArc]:
        person_profile = render_person_profile(person, relations, self.ctx.lang, True)
        event_desc = _build_event_desc(event_concepts) #TODO: Prompt里面管理

        prompt = render_instruction(
            "life_arc.jinja",
            lang=self.ctx.lang,
            person_profile=person_profile,
            event_concepts=event_desc,
            duration_years=self.duration_years
        )

        response, token_usage = await self.llm.ask([Message.system_message(prompt).to_dict()], response_format={"type": "json_object"}, temperature=0.6)
        await self.ctx.tracker.add(
            model=self.llm.model,
            generator="LifeArcGenerator",
            prompt_name="life_arc",
            usage=token_usage,
        )
        print(f"Life Arcs: {response}")

        arc_data = parse_llm_response(response).get("life_arcs", [])
        return _build_life_arc_data(arc_data, person.id)
