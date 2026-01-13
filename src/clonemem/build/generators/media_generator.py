import asyncio
import logging
from typing import List
from pydantic import BaseModel, Field

from clonemem.build.core.models import Person, DetailEvent, Phase, SocialRelation, Media, EvidenceUnit
from clonemem.build.core.utils import get_media_type_requirements
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile, render_evidences, render_state_snapshot
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


logger = logging.getLogger(__name__)


class MediaDecisionResult(BaseModel):
    media_type: str = Field(...)
    reason: str = Field(...)
    audience: str = Field(...)
    context_note: str = Field(...)
    related_evidence: List[EvidenceUnit] = Field(default_factory=list)


class MediaGenerator:
    def __init__(self, llm_service: LLM, ctx: GenContext):
        self.llm_service = llm_service
        self.ctx = ctx

        self.t_emo: float = 0.75
        self.t_obj: float = 0.5
        self.t_emo_low: float = 0.3

        self.semaphore = asyncio.Semaphore(5)

    async def generate_medias(
            self,
            person: Person,
            relations: List[SocialRelation],
            event: DetailEvent,
            phase: Phase,
            evidence_units: List[EvidenceUnit]
    ) -> List[Media]:
        decision_prompt = self._build_decision_prompt(person, relations, event, evidence_units, phase)
        decision_response, token_usage = await self.llm_service.ask([Message.system_message(decision_prompt).to_dict()],
                                                                    response_format={"type": "json_object"},
                                                                    temperature=0.6)
        await self.ctx.tracker.add(
            model=self.llm_service.model,
            generator="MediaGenerator",
            prompt_name="media_decision",
            usage=token_usage,
        )
        decisions_data = parse_llm_response(decision_response).get("decisions", [])

        decisions = []
        for decision_data in decisions_data:
            context_note_data = decision_data["content_guidance"]
            guidance_str = f"Tone: {context_note_data['tone']}\nCore Message to include: {context_note_data["core_message_to_include"]}\nHidden Context: {context_note_data["hidden_context"]}"
            decisions.append(MediaDecisionResult(
                media_type=decision_data["media_type"],
                reason=decision_data["reasoning"],
                audience=decision_data["audience_scope"],
                context_note=guidance_str,
                related_evidence=[evidence_units[int(idx)] for idx in decision_data["evidence_ids"]]
            ))

        medias: List[Media] = []

        tasks = [
            asyncio.create_task(
                self._generate_one_media(
                    decision=decision,
                    person=person,
                    relations=relations,
                    event=event,
                    phase=phase,
                    evidence_units=decision.related_evidence
                )
            )
            for decision in decisions
        ]
        results = await asyncio.gather(*tasks)
        for r in results:
            if isinstance(r, Media):
                medias.append(r)

        logger.info(f"Finish Generating {len(medias)} Medias")

        return medias

    async def _generate_one_media(
            self,
            decision: MediaDecisionResult,
            person: Person,
            relations: List[SocialRelation],
            event: DetailEvent,
            phase: Phase,
            evidence_units: List[EvidenceUnit]
    ) -> Media:
        async with self.semaphore:
            prompt = self._build_media_gen_prompt(
                event=event,
                person=person,
                relations=relations,
                decision=decision,
                evidence_units=evidence_units,
                phase=phase
            )
            response, token_usage = await self.llm_service.ask([Message.system_message(prompt).to_dict()],
                                                               temperature=0.6)
            await self.ctx.tracker.add(
                model=self.llm_service.model,
                generator="MediaGenerator",
                prompt_name="media_gen",
                usage=token_usage,
            )
            media = Media(
                person_id=person.id,
                detail_event_id=event.id,
                event_date=event.event_date,
                evidence_ids=[evidence.id for evidence in evidence_units],
                reason=decision.reason,
                audience=decision.audience,
                medium=decision.media_type,
                content=response
            )
            return media

    def _build_decision_prompt(
            self,
            person: Person,
            relations: List[SocialRelation],
            target_event: DetailEvent,
            evidence_units: List[EvidenceUnit],
            phase: Phase
    ) -> str:
        evidence_unit_str = render_evidences(evidence_units, self.ctx.lang)
        person_profile = render_person_profile(person, relations, self.ctx.lang)
        state_profile = render_state_snapshot(phase.init_snapshot, self.ctx.lang)
        prompt = render_instruction(
            filename="media_decision.jinja",
            lang=self.ctx.lang,
            person_profile=person_profile,
            detail_event=target_event.to_prompt(),
            evidence_units=evidence_unit_str,
            current_state=state_profile
        )

        return prompt

    def _build_media_gen_prompt(
            self,
            event: DetailEvent,
            person: Person,
            relations: List[SocialRelation],
            decision: MediaDecisionResult,
            evidence_units: List[EvidenceUnit],
            phase: Phase
    ) -> str:
        specific_requirements = get_media_type_requirements(decision.media_type)
        evidence_unit_str = render_evidences(evidence_units, self.ctx.lang)
        person_profile_str = render_person_profile(person, relations, self.ctx.lang)
        state_snapshot = render_state_snapshot(phase.init_snapshot, self.ctx.lang)

        prompt = render_instruction(
            filename="media_gen.jinja",
            lang=self.ctx.lang,
            person_profile_str=person_profile_str,
            person=person,
            snapshot=state_snapshot,
            evidence_units_str=evidence_unit_str,
            decision=decision,
            context_str=event.to_prompt(),
            event_date_str=event.event_date.isoformat(),
            specific_requirements=specific_requirements
        )

        return prompt
