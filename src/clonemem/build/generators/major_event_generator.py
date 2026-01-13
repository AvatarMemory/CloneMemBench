from datetime import datetime
from typing import List, Dict, Tuple

from clonemem.build.core.models import Person
from clonemem.build.core.models.social_relation import SocialRelation
from clonemem.build.core.models import MajorEvent, EventConcept, LifeArc, ActiveArcSnapshot
from clonemem.build.core.models import MajorEventRelation
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile, render_life_arcs, render_event_concepts
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


class MajorEventGenerator:
    def __init__(self, llm: LLM, ctx: GenContext):
        self.llm: LLM = llm
        self.ctx = ctx

        self.start_year: int = ctx.config['start_year']
        self.duration_years: int = ctx.config['duration_years']
        self.end_year: int = self.start_year + self.duration_years

    async def generate(
            self,
            person: Person,
            relations: List[SocialRelation],
            event_concepts: List[EventConcept],
            life_arcs: List[LifeArc],
    ) -> Tuple[List[MajorEvent], List[SocialRelation], List[MajorEventRelation]]:
        person_profile = render_person_profile(person, relations, self.ctx.lang, True)
        life_arcs_profile = render_life_arcs(life_arcs, self.ctx.lang)
        event_concept_profile = render_event_concepts(event_concepts, self.ctx.lang)

        prompt = render_instruction(
            "major_event.jinja",
            lang=self.ctx.lang,
            person_profile=person_profile,
            life_arcs=life_arcs_profile,
            event_concepts=event_concept_profile,
            start_year=self.start_year,
            end_year=self.end_year,
        )

        response, token_usage = await self.llm.ask([Message.system_message(prompt).to_dict()], response_format={"type": "json_object"}, temperature=0.6)
        await self.ctx.tracker.add(
            model=self.llm.model,
            generator="MajorEventGenerator",
            prompt_name="major_event",
            usage=token_usage,
        )

        events_data = parse_llm_response(response).get("major_events", [])
        return MajorEventGenerator._build_events_data(events_data, person.id, relations, life_arcs)

    @staticmethod
    def _build_events_data(
            events_data: List[Dict],
            person_id: str,
            relations: List[SocialRelation],
            life_arcs: List[LifeArc]
    ) -> Tuple[List[MajorEvent], List[SocialRelation], List[MajorEventRelation]]:
        major_events: List[MajorEvent] = []
        event_relations: List[MajorEventRelation] = []

        for event_data in events_data:
            major_event = MajorEvent(
                person_id=person_id,
                id=event_data["event_id"],
                event_name=event_data["event_name"],
                event_label=event_data["event_label"],
                start_date=datetime.fromisoformat(event_data["start_date"]),
                end_date=datetime.fromisoformat(event_data["end_date"]),
                summary=event_data["summary"],
                psychological_state_summary=event_data["psychological_state_summary"],
                relation_impact=event_data["relation_impact"],
            )
            # Create Active Arcs for this major event
            for active_arc_data in event_data.get("active_arcs", []):
                arc_id = active_arc_data["arc_id"]
                current_anchor = None
                for life_arc in life_arcs:
                    if life_arc.id == arc_id:
                        for anchor in life_arc.anchors:
                            if anchor.state_label == active_arc_data["current_anchor_state"]:
                                major_event.active_arcs.append(ActiveArcSnapshot(
                                    arc_id=arc_id,
                                    subject=active_arc_data["subject"],
                                    current_anchor=anchor,
                                    specific_manifestation=active_arc_data["specific_manifestation"]
                                ))

            # Create new relations for this major event
            new_relations: List[SocialRelation] = []
            for new_relation_data in (event_data.get("new_relations", []) or []):
                new_relation = SocialRelation(
                    person_id=person_id,
                    name=new_relation_data["name"],
                    relationship_type=new_relation_data["relationship_type"],
                    status="active",
                    description=new_relation_data["description"],
                    closeness_score=new_relation_data["closeness_initial"]
                )
                new_relations.append(new_relation)
                major_event.new_relation_ids.append(new_relation.relation_id)

            # Create event relations
            for event_rel_data in (event_data.get("connections", []) or []):
                event_relation = MajorEventRelation(
                    relation_type=event_rel_data["relation_type"],
                    description=event_rel_data["description"],
                    to_event_id=major_event.id,
                    from_event_id=event_rel_data["source_event_id"],
                )
                event_relations.append(event_relation)

            relations.extend(new_relations)
            major_events.append(major_event)

        return major_events, relations, event_relations
