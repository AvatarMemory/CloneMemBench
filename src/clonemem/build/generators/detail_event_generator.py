import copy
import logging
from typing import List, Tuple
from datetime import datetime

from clonemem.build.core.models import MajorEvent
from clonemem.build.core.models import Phase
from clonemem.build.core.models import DetailEvent
from clonemem.build.core.models import EvidenceUnit
from clonemem.build.core.models import SocialRelation, Person
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile, render_active_arcs, render_state_snapshot
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


logger = logging.getLogger(__name__)


class DetailEventGenerator:
    def __init__(self, llm: LLM, ctx: GenContext):
        self.llm = llm
        self.ctx = ctx

    async def generate(
            self,
            person: Person,
            relations: List[SocialRelation],
            phase: Phase,
            major_event: MajorEvent
    ) -> Tuple[List[DetailEvent], List[EvidenceUnit], List[SocialRelation]]:
        """
        Generating detail events for a single phase
        """
        retry_cnt = 0

        detail_events: List[DetailEvent] = []
        evidences: List[EvidenceUnit] = []
        relation_updates: List[SocialRelation] = []

        while retry_cnt < 5:
            retry_cnt += 1
            flag = False
            detail_events.clear()
            evidences.clear()
            relation_updates = copy.deepcopy(relations)

            target_date = phase.start_date.isoformat() + " - " + phase.end_date.isoformat()

            prompt = self._build_prompt(
                person,
                relations,
                phase,
                major_event,
                target_date
            )
            response, token_usage = await self.llm.ask([Message.system_message(prompt).to_dict()],
                                                       response_format={"type": "json_object"}, temperature=0.7)
            await self.ctx.tracker.add(
                model=self.llm.model,
                generator="DetailEventGenerator",
                prompt_name="detail_event",
                usage=token_usage,
            )

            parsed = parse_llm_response(response)
            if isinstance(parsed, list):
                detail_events_data = parsed
                relationship_data = []
            elif isinstance(parsed, dict):
                detail_events_data = parsed.get("detail_events", [])
                relationship_data = parsed.get("relationship_snapshot", [])
            else:
                detail_events_data = []
                relationship_data = []

            active_arc_ids = [arc.arc_id for arc in major_event.active_arcs]

            for event_data in detail_events_data:
                detail_event = DetailEvent(
                    phase_id=phase.id,
                    major_event_id=major_event.id,
                    event_date=datetime.fromisoformat(event_data["datetime"]),
                    description=event_data.get("summary", ""),
                    event_type=event_data.get("event_type", "")
                )
                detail_events.append(detail_event)

                evidences_data = event_data.get("generated_evidence", [])
                for evidence_data in evidences_data:
                    if evidence_data.get("related_arc_id") is None:
                        continue

                    if not evidence_data["related_arc_id"] in active_arc_ids:
                        print("Hallucination in related arc_id in detail event gen")
                        flag = True

                    evidences.append(EvidenceUnit(
                        detail_event_id=detail_event.id,
                        related_arc_id=evidence_data["related_arc_id"],
                        importance=evidence_data["importance"],
                        category=evidence_data["category"],
                        statement=evidence_data["statement"],
                        event_date=detail_event.event_date,
                        significance=evidence_data["significance"],
                    ))

            # Update relations
            for relation_snapshot in relationship_data:
                for idx, relation in enumerate(relations):
                    if relation_snapshot["name"] == relation.name:
                        relation_updates[idx].closeness_score = relation_snapshot["final_closeness_score"]
                        for interaction in relation_snapshot["interaction_trajectory"]:
                            relation_updates[idx].past_interactions.append(interaction)

            detail_events.sort(key=lambda e: e.event_date)

            logger.info(
                f"Generated {len(detail_events)} detail events for phase '{phase.phase_name}'"
            )

            if not flag:
                break

        return detail_events, evidences, relation_updates

    def _build_prompt(
            self,
            person: Person,
            relations: List[SocialRelation],
            phase: Phase,
            major_event: MajorEvent,
            target_date: str
    ) -> str:
        print(major_event.active_arcs[0].arc_id)
        person_profile = render_person_profile(person, relations, self.ctx.lang)
        active_arcs = render_active_arcs(major_event.active_arcs, self.ctx.lang)
        active_arc_ids = [arc.arc_id for arc in major_event.active_arcs]
        prompt = render_instruction(
            filename="detail_event.jinja",
            lang=self.ctx.lang,
            person_profile=person_profile,
            target_dates=target_date,
            phase_summary=phase.description,
            daily_routine_adjustment=phase.daily_routine_adjustment,
            interaction_strategy=phase.interaction_strategy,
            phase_start_state=render_state_snapshot(phase.init_snapshot, lang=self.ctx.lang),
            phase_end_state=render_state_snapshot(phase.end_snapshot, lang=self.ctx.lang),
            active_arcs_details_list=active_arcs,
            available_arc_ids_json=", ".join(active_arc_ids)
        )

        return prompt
