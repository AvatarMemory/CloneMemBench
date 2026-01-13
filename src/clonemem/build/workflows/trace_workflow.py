import asyncio
import logging
from typing import List, Dict, Any, Tuple, cast, Iterable

from clonemem.build.core.models import Person, Media
from clonemem.build.core.models import SocialRelation
from clonemem.build.core.models import MajorEvent
from clonemem.build.core.models import Phase
from clonemem.build.core.models import DetailEvent
from clonemem.build.core.models import EvidenceUnit
from clonemem.build.core.database.repositories import RepoBundle
from clonemem.build.generators import PredefinedEventSelector
from clonemem.build.generators import FreeEventGenerator
from clonemem.build.generators import MajorEventGenerator
from clonemem.build.generators.detail_event_generator import DetailEventGenerator
from clonemem.build.generators import LifeArcGenerator
from clonemem.build.generators import PhaseGenerator
from clonemem.build.generators import MediaGenerator
from clonemem.build.context import GenContext


logger = logging.getLogger(__name__)


class TraceWorkflow:
    """
    Orchestrates the generation of a persona's digital trace.
    This workflow implements the digital traces generation pipeline
    """
    def __init__(
            self,
            llm_service,
            ctx: GenContext,
            repo_bundle: RepoBundle,
    ):
        # Initialize Repository
        self.person_repo = repo_bundle.person
        self.social_relation_repo = repo_bundle.social_relation
        self.major_event_repo = repo_bundle.major_event
        self.event_relation_repo = repo_bundle.event_relation
        self.phase_repo = repo_bundle.phase
        self.detail_event_repo = repo_bundle.detail_event
        self.evidence_unit_repo = repo_bundle.evidence_unit
        self.media_repo = repo_bundle.media
        self.life_arc_repo = repo_bundle.life_arc

        # Initialize Generator
        self.predefined_selector = PredefinedEventSelector(llm_service, ctx)
        self.free_generator = FreeEventGenerator(llm_service, ctx)
        self.major_event_generator = MajorEventGenerator(llm_service, ctx)
        self.detail_generator = DetailEventGenerator(llm_service, ctx)
        self.life_arc_generator = LifeArcGenerator(llm_service, ctx)
        self.phase_generator = PhaseGenerator(llm_service, ctx)
        self.media_generator = MediaGenerator(llm_service, ctx)

        self.semaphore = asyncio.Semaphore(5)

    async def generate_life_events(
            self,
            person: Person,
            relations: List[SocialRelation],
            generate_detail_events: bool = True,
    ) -> Dict[str, Any]:
        logger.info(f"Starting event generation for {person.name}")

        existing_person = self.person_repo.get(person.id)
        if existing_person:
            self.person_repo.update(person)
        else:
            self.person_repo.create(person)

        logger.info("Step 1: Selecting predefined events...")
        predefined_events = await self.predefined_selector.generate(
            person,
            relations=relations
        )

        logger.info("Step 2: Generating free events...")
        free_events = await self.free_generator.generate(
            person=person,
            relations=relations,
            predefined_events=predefined_events
        )
        event_concepts = free_events + predefined_events
        logger.info("Step 3: Generating Life Arcs...")
        life_arcs = await self.life_arc_generator.generate(person=person, relations=relations, event_concepts=event_concepts)

        for life_arc in life_arcs:
            self.life_arc_repo.create(life_arc)

        logger.info("Step 4: Generating major events...")
        major_events, new_rels, event_rels = await self.major_event_generator.generate(person=person, relations=relations, event_concepts=event_concepts, life_arcs=life_arcs)

        for event in major_events:
            self.major_event_repo.create(event)

        relations = relations + new_rels
        for relation in relations:
            existing = self.social_relation_repo.get(relation.relation_id)
            if existing:
                self.social_relation_repo.update(relation)
            else:
                self.social_relation_repo.create(relation)

        logger.info("Step 5: Generating phases...")
        phases = await self.phase_generator.generate_batch(person, relations, major_events)

        for phase in phases:
            self.phase_repo.create(phase)

        all_detail_events = []
        if generate_detail_events:
            logger.info("Step 5: Generating detail events...")
            all_detail_events, all_evidence_units = await self._generate_all_detail_events(person, major_events, phases, relations)

        return {
            "person": person,
            "major_events": major_events,
            "event_relations": event_rels,
            "social_network": relations,
            "phases": phases,
            "detail_events": all_detail_events,
            "life_arcs": life_arcs
        }

    async def _generate_all_detail_events(
            self,
            person: Person,
            major_events: List[MajorEvent],
            phases: List[Phase],
            relations: List[SocialRelation]
    ) -> Tuple[List[DetailEvent], List[EvidenceUnit]]:
        all_detail_events = []
        all_evidence_units = []

        event_map = {event.id: event for event in major_events}

        for phase in phases:
            major_event = event_map.get(phase.major_event_id)
            if not major_event:
                logger.warning(f"Major event not found for phase {phase.id}")
                continue

            # Generate Main Events
            detail_events, evidences, updated_relations = await self.detail_generator.generate(
                person=person,
                relations=relations,
                phase=phase,
                major_event=major_event
            )

            # Update Relations
            for relation in updated_relations:
                self.social_relation_repo.update(relation)

            relations = updated_relations

            # Create detail event in database
            for detail_event in detail_events:
                self.detail_event_repo.create(detail_event)
            for unit in evidences:
                self.evidence_unit_repo.create(unit)

            all_detail_events.extend(detail_events)
            all_evidence_units.extend(evidences)

            # Generating medias for main events
            tasks = [
                asyncio.create_task(
                    self._generate_media_for_event(
                        event=event,
                        person=person,
                        relations=relations,
                        phase=phase
                    )
                )
                for event in detail_events
            ]

            results = await asyncio.gather(*tasks, return_exceptions=True)

            for idx, result in enumerate(results):
                if isinstance(result, Exception):
                    continue

                medias = cast(Iterable[Media], result)
                for m in medias:
                    self.media_repo.create(m)

        return all_detail_events, all_evidence_units

    async def _generate_media_for_event(
            self,
            event,
            person,
            relations,
            phase
    ):
        async with self.semaphore:
            medias = await self.media_generator.generate_medias(
                person=person,
                relations=relations,
                event=event,
                phase=phase,
                evidence_units=self.evidence_unit_repo.get_by_detail_event(event.id)
            )
            return medias
