from typing import List, Dict, Any
from datetime import datetime

from clonemem.build.core.models import Person
from clonemem.build.core.models.social_relation import SocialRelation
from clonemem.build.core.models import Phase, ArcProgressSnapshot, StateSnapshot
from clonemem.build.core.models import MajorEvent
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile, render_active_arcs, render_state_snapshot
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


def _build_state_snapshot(state_data: Dict[str, Any]) -> StateSnapshot:
    state = StateSnapshot(
        energy_level=state_data["energy_level"],
        stress_level=state_data["stress_level"],
        dominant_emotion=state_data["dominant_emotion"],
        emotional_logic=state_data["emotional_logic"],
        current_focus=list(state_data["current_focus"])
    )
    for arc_status in (state_data.get("active_arcs_status", []) or []):
        state.active_arcs_status.append(ArcProgressSnapshot(
            arc_id=arc_status["arc_id"],
            current_stance=arc_status["current_stance"],
            expression_style=arc_status["expression_style"]
        ))
    return state


class PhaseGenerator:
    def __init__(self, llm: LLM, ctx: GenContext):
        self.llm: LLM = llm
        self.ctx = ctx

        self.start_year: int = ctx.config['start_year']
        self.duration_years: int = ctx.config['duration_years']
        self.end_year: int = self.start_year + self.duration_years

    async def generate_batch(
            self,
            person: Person,
            relations: List[SocialRelation],
            major_events: List[MajorEvent],
    ) -> List[Phase]:
        previous_state: StateSnapshot | None = None
        phases: List[Phase] = []
        for major_event in major_events:
            phase_batch = await self.generate(person, relations, major_event, previous_state)
            phases.extend(phase_batch)
            previous_state = phase_batch[-1].end_snapshot

        return phases

    async def generate(
            self,
            person: Person,
            relations: List[SocialRelation],
            major_event: MajorEvent,
            previous_state: StateSnapshot = None,
    ) -> List[Phase]:
        # Init State
        person_profile = render_person_profile(person, relations, self.ctx.lang, True)
        active_arcs = render_active_arcs(major_event.active_arcs, self.ctx.lang)
        previous_state_profile = render_state_snapshot(previous_state, self.ctx.lang) if previous_state is not None else "初次生成状态信息，上一阶段不存在"

        prompt = render_instruction(
            "phase_state_init.jinja",
            lang=self.ctx.lang,
            person_profile=person_profile,
            event_name=major_event.event_name,
            start_date=major_event.start_date,
            end_date=major_event.end_date,
            major_event_summary=major_event.summary,
            psychological_state_summary=major_event.psychological_state_summary,
            active_arcs=active_arcs,
            previous_state=previous_state_profile
        )

        response, token_usage = await self.llm.ask([Message.system_message(prompt).to_dict()], response_format={"type": "json_object"}, temperature=0.6)
        await self.ctx.tracker.add(
            model=self.llm.model,
            generator="PhaseGenerator",
            prompt_name="phase_state_init",
            usage=token_usage,
        )

        state_data = parse_llm_response(response)
        previous_state: StateSnapshot = _build_state_snapshot(state_data)

        # Create phases
        init_state_profile = render_state_snapshot(previous_state, self.ctx.lang)

        phase_prompt = render_instruction(
            "phase.jinja",
            lang=self.ctx.lang,
            person_profile=person_profile,
            event_name=major_event.event_name,
            start_date=major_event.start_date,
            end_date=major_event.end_date,
            major_event_summary=major_event.summary,
            active_arcs_names=active_arcs,
            initial_state=init_state_profile
        )

        response, token_usage = await self.llm.ask([Message.system_message(phase_prompt).to_dict()], response_format={"type": "json_object"}, temperature=0.6)
        await self.ctx.tracker.add(
            model=self.llm.model,
            generator="PhaseGenerator",
            prompt_name="phase",
            usage=token_usage,
        )

        phases_data = parse_llm_response(response).get("phases", [])
        phases: List[Phase] = []
        for phase_data in phases_data:
            phase = Phase(
                major_event_id=major_event.id,
                order=int(phase_data["phase_order"]),
                phase_name=phase_data["name"],
                start_date=datetime.fromisoformat(phase_data["start_date"]),
                end_date=datetime.fromisoformat(phase_data["end_date"]),
                description=phase_data["summary"],
                daily_routine_adjustment=phase_data["daily_routine_adjustment"],
                interaction_strategy=phase_data["interaction_strategy"],
                init_snapshot=previous_state
            )

            previous_state = _build_state_snapshot(phase_data["end_state_snapshot"])
            phase.end_snapshot = previous_state
            phases.append(phase)

        return phases
