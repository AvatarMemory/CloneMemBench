import logging
from typing import List, Dict

from clonemem.build.core.database.repositories import RepoBundle
from clonemem.build.core.models import SocialRelation
from clonemem.build.core.models import EvidenceUnit, Media, Person
from clonemem.build.core.models import LifeArc
from clonemem.build.core.models import ArcTrajectoryBucket, BucketItem
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile, render_bucket_items
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM


logger = logging.getLogger(__name__)


class EvidenceAggregator:
    def __init__(
            self,
            llm_service: LLM,
            ctx: GenContext,
            repo_bundle: RepoBundle
    ):
        self.llm_service = llm_service
        self.ctx = ctx
        self.min_bucket_size = ctx.config["min_bucket_size"]

        self.detail_event_repo = repo_bundle.detail_event
        self.phase_repo = repo_bundle.phase
        self.major_event_repo = repo_bundle.major_event

        self.person = None
        self.relations = None
        self.arc_map: Dict[str, LifeArc] = {}
        self.bucket_map: Dict[str, ArcTrajectoryBucket] = {}  # Key: Arc Id  Value: Bucket

    def init_state(
            self,
            person: Person,
            relations: List[SocialRelation],
            arcs: List[LifeArc],
    ):
        self.person = person
        self.relations = relations
        self.arc_map = {arc.id: arc for arc in arcs}

        # Initialize Buckets with corresponding life arcs
        for arc in arcs:
            self.bucket_map[arc.id] = ArcTrajectoryBucket(arc_definition=arc)

    async def process_window(
            self,
            evidence_list: List[EvidenceUnit],
            media_mapping: Dict[str, List[Media]]
    ) -> List[ArcTrajectoryBucket]:
        """
        Input: A list of evidence.
        Output: A list of buckets (grouped by arc_id)
        """
        logger.info("Start Process Windows")

        # Prepare Buckets
        for bucket in self.bucket_map.values():
            bucket.restore()

        # Construct Buckets
        active_buckets: List[ArcTrajectoryBucket] = []
        active_bucket_ids = set()

        for evidence in evidence_list:
            # Add to active buckets
            if self.bucket_map.get(evidence.related_arc_id):
                bucket = self.bucket_map.get(evidence.related_arc_id)
                detail_event = self.detail_event_repo.get(evidence.detail_event_id)
                phase = self.phase_repo.get(detail_event.phase_id)
                major_event = self.major_event_repo.get(phase.major_event_id)
                arc_state_label = ""
                arc_anchor_mindset = ""
                arc_trigger_logic = ""
                arc_anchor_progress = 0
                for arc in major_event.active_arcs:
                    if arc.arc_id == evidence.related_arc_id:
                        arc_state_label = arc.current_anchor.state_label
                        arc_anchor_mindset = arc.current_anchor.internal_mindset
                        arc_trigger_logic = arc.current_anchor.trigger_logic
                        arc_anchor_progress = arc.current_anchor.progress

                bucket_item = BucketItem(
                    detail_event=self.detail_event_repo.get(evidence.detail_event_id),
                    state_context=phase.init_snapshot,
                    evidence=evidence,
                    medias=media_mapping.get(evidence.id, []),
                    arc_state_label=arc_state_label,
                    arc_anchor_mindset=arc_anchor_mindset,
                    arc_trigger_logic=arc_trigger_logic,
                    arc_anchor_progress=arc_anchor_progress
                )
                bucket.add_new_item(bucket_item)
                bucket.anchor_item_map.setdefault(bucket_item.arc_state_label, []).append(bucket_item)

                # Filter buckets of length less than min_bucket_size
                if (len(bucket.items) + len(bucket.new_items)) >= self.min_bucket_size:
                    if bucket.bucket_id not in active_bucket_ids:
                        active_buckets.append(bucket)
                        active_bucket_ids.add(bucket.bucket_id)
            else:
                logger.error(f"InvalidEvidenceUnitError: evidence_unit references non-existent arc_id '{evidence.related_arc_id}'.")
                continue

        # Proceed Summarization for the current trajectory
        person_profile = render_person_profile(self.person, self.relations, self.ctx.lang)

        for bucket in active_buckets:
            # Summarize evidence trajectories
            new_bucket_items = render_bucket_items(bucket_items=bucket.new_items, lang=self.ctx.lang)
            prompt = render_instruction(
                "bucket_summary.jinja",
                lang=self.ctx.lang,
                person_profile=person_profile,
                bucket=bucket,
                new_items=new_bucket_items
            )
            response, token_usage = await self.llm_service.ask([Message.system_message(prompt).to_dict()], temperature=0.6)
            await self.ctx.tracker.add(
                model=self.llm_service.model,
                generator="EvidenceAggregator",
                prompt_name="bucket_summary",
                usage=token_usage,
            )
            bucket.dynamic_running_summary = response
            bucket.merge_new_items()

        return active_buckets
