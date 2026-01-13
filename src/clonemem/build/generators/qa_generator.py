import json
import logging
import random
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime, timedelta

from clonemem.build.core.database.repositories import RepoBundle
from clonemem.build.core.schemas.qa import (
    IntervalQASet,
    QAItem,
    BucketSnapshot,
    QAType,
    AnswerType,
    EvidenceRef,
    MediaRef,
    QADimension,
    MediaContext,
    Benchmark
)
from clonemem.build.core.models import Person, Media, EvidenceUnit, SocialRelation
from clonemem.build.core.models import LifeArc
from clonemem.build.core.models import ArcTrajectoryBucket, BucketItem
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.prompting.renderers import render_person_profile
from clonemem.build.context import GenContext
from .evidence_aggregator import EvidenceAggregator
from clonemem.common.llm import Message
from clonemem.common.llm import LLM
from clonemem.common.path import find_repo_root


logger = logging.getLogger(__name__)


# Minimum time span for trajectory questions (in days) - Decrease the time span will produce more questions
MIN_TRAJECTORY_SPAN_DAYS = 45  # 1.5 months

# Progress threshold for trajectory/counterfactual - Decrease the threshold will produce more questions
PROGRESS_THRESHOLD = 30

# Sampling configuration
OLD_EVIDENCE_SAMPLE_SIZE = 50
NEW_EVIDENCE_MAX_SIZE = 50

# Single point scenarios for realistic digital avatar interactions
SINGLE_POINT_SCENARIOS = [
    {
        "id": "catch_up",
        "description": "好久没聊了，想了解近况",
        "question_template": "好久没聊了，你最近{topic}怎么样了？",
    },
    {
        "id": "weekend_plan",
        "description": "想约出来，询问最近忙不忙",
        "question_template": "这周末想约你出来，你最近{topic}还在忙吗？",
    },
    {
        "id": "recommendation",
        "description": "想推荐相关的东西给朋友",
        "question_template": "我看到一个{related_thing}，想到你之前说的{topic}，现在还需要吗？",
    },
    {
        "id": "concern",
        "description": "关心朋友之前遇到的困难",
        "question_template": "上次你说{topic}挺烦的，后来怎么解决的？",
    },
    {
        "id": "follow_up",
        "description": "跟进之前聊过的话题",
        "question_template": "{time_ref}你提到{topic}，现在进展怎么样？",
    },
    {
        "id": "memory_check",
        "description": "确认之前分享的细节",
        "question_template": "我记得你{time_ref}说过{topic}，是这样吗？",
    },
    {
        "id": "advice_seeking",
        "description": "因为朋友有相关经历想请教",
        "question_template": "你之前{topic}的经验，能给我点建议吗？",
    },
    {
        "id": "shared_interest",
        "description": "聊共同感兴趣的话题",
        "question_template": "最近{topic}有什么新进展吗？上次聊完我也一直在关注",
    },
]


def is_int_string(s: str) -> bool:
    if s is None:
        return False
    s = s.strip()
    try:
        int(s)
        return True
    except ValueError:
        return False


def is_not_number_string(s: str) -> bool:
    return not is_int_string(s)


class MediaWindow(BaseModel):
    """Represents a time window of media items."""
    start_time: datetime
    end_time: datetime
    medias: List[Media]


class Step1Decision(BaseModel):
    """Output from Step 1: Evidence filtering and decision-making."""
    should_generate: bool
    reason: str
    num_questions: int = 0
    questions: List[Dict[str, Any]] = Field(default_factory=list)


class Step1Question(BaseModel):
    """A question draft from Step 1."""
    draft: str
    relevant_evidence_ids: List[str]
    question_time_anchor: str
    time_expression_hint: str
    # For comparison type
    comparison_span: Optional[Dict[str, str]] = None
    # For trajectory type
    trajectory_span: Optional[Dict[str, Any]] = None


class GenerationContext(BaseModel):
    """Context for generating questions."""
    person: Person
    relations: List[SocialRelation]
    bucket: Optional[ArcTrajectoryBucket] = None
    window_start: datetime
    window_end: datetime
    window_index: int
    total_windows: int
    is_last_window: bool = False


class QAGenerator:
    """
    Generates QA pairs for avatar memory benchmark.

    Uses a two-step generation process:
    1. Step 1: Evidence filtering + CoT decision-making
    2. Step 2: Detailed question and answer generation
    """

    def __init__(
            self,
            llm_service: LLM,
            ctx: GenContext,
            repo_bundle: RepoBundle,
    ):
        self.llm_service = llm_service
        self.ctx = ctx

        self.media_repo = repo_bundle.media
        self.detail_event_repo = repo_bundle.detail_event
        self.evidence_repo = repo_bundle.evidence_unit

        self.window_interval = timedelta(days=self.ctx.config["window_interval"])
        self.min_new_medias_per_interval = self.ctx.config["min_new_medias_per_interval"]
        self.max_new_medias_per_interval = self.ctx.config["max_new_medias_per_interval"]

        self.aggregator = EvidenceAggregator(llm_service, ctx, repo_bundle)

    async def generate_benchmark(
            self,
            person: Person,
            relations: List[SocialRelation],
            life_arcs: List[LifeArc]
    ) -> Benchmark:
        logger.info("Starting QA Benchmark Generation")

        # Initialize aggregator state
        self.aggregator.init_state(person, relations, life_arcs)

        # Retrieve and sort all media
        medias: List[Media] = self.media_repo.get_by_person(person.id)
        sorted_medias = sorted(medias, key=lambda m: m.event_date)

        if not sorted_medias:
            logger.warning("No media found for person")
            return Benchmark()

        # Split into windows
        windows: List[MediaWindow] = self._split_medias_by_window(
            sorted_medias,
            sorted_medias[0].event_date,
            sorted_medias[-1].event_date
        )

        total_windows = len(windows)
        logger.info(f"Total windows: {total_windows}")

        benchmark = Benchmark()
        all_single_point_candidates: List[Tuple[EvidenceUnit, Media, datetime]] = []

        media_mapping: Dict[str, List[Media]] = {}

        # Process each window
        for idx, window in enumerate(windows):
            logger.info(f"Start Generating Q&A Set for window {idx}/{total_windows}...")
            is_last_window = (idx == total_windows - 1)

            # Build evidence to media mapping
            for media in window.medias:
                for e_id in media.evidence_ids:
                    media_mapping.setdefault(e_id, []).append(media)

            # Retrieve evidences
            evidences: List[EvidenceUnit] = []
            for e_id in media_mapping.keys():
                evidence = self.evidence_repo.get(e_id)
                if evidence:
                    evidences.append(evidence)

            # Update aggregator and get active buckets
            active_buckets: List[ArcTrajectoryBucket] = await self.aggregator.process_window(
                evidence_list=evidences,
                media_mapping=media_mapping
            )

            # Create generation context
            gen_ctx = GenerationContext(
                person=person,
                relations=relations,
                bucket=None,  # Will be set per bucket
                window_start=window.start_time,
                window_end=window.end_time,
                window_index=idx,
                total_windows=total_windows,
                is_last_window=is_last_window
            )

            # Generate QA for each bucket
            for bucket in active_buckets:
                gen_ctx.bucket = bucket

                interval_qa_set = await self._generate_bucket_qa_set(
                    gen_ctx=gen_ctx,
                    media_mapping=media_mapping
                )

                if interval_qa_set.qa_items:
                    benchmark.add_interval(
                        interval=interval_qa_set,
                        answer_type=AnswerType.FREE_TEXT
                    )

                    # Saved to Json
                    repo_root = find_repo_root()
                    ts_from = window.start_time.strftime("%Y%m%d_%H%M%S")
                    ts_to = window.end_time.strftime("%Y%m%d_%H%M%S")
                    output_path = repo_root / "outputs" / f"qa_interval_person_id={person.id}" / f"IntervalQASet_from={ts_from}_to={ts_to}_id={idx}.json"
                    if not output_path.parent.exists():
                        output_path.parent.mkdir(parents=True)
                    with open(output_path, "w", encoding="utf-8") as fp:
                        json.dump(interval_qa_set.to_dict(), fp, ensure_ascii=False, indent=2)

            # Collect single point candidates
            for evidence in evidences:
                if media_mapping.get(evidence.id):
                    all_single_point_candidates.append(
                        (evidence, media_mapping[evidence.id][0], window.end_time)
                    )

            logger.info(
                f"Completed window {idx + 1}/{total_windows}: "
                f"{window.start_time.isoformat()} - {window.end_time.isoformat()}"
            )

        # Generate single point questions (40-60 total) - 增加目标数量以确保足够的候选问题
        single_point_qas = await self._generate_single_point_batch(
            person=person,
            relations=relations,
            candidates=all_single_point_candidates,
            target_count=50
        )

        if single_point_qas:
            single_point_interval = IntervalQASet(
                person_id=person.id,
                window_start=windows[0].start_time.isoformat(),
                window_end=windows[-1].end_time.isoformat(),
                window_index=-1,  # Special marker for single point set
                qa_items=single_point_qas
            )
            benchmark.add_interval(single_point_interval, AnswerType.FREE_TEXT)

        logger.info(f"Benchmark generation complete. Stats:\n{benchmark.to_summary_str()}")
        return benchmark

    async def _generate_bucket_qa_set(
            self,
            gen_ctx: GenerationContext,
            media_mapping: Dict[str, List[Media]]
    ) -> IntervalQASet:
        bucket = gen_ctx.bucket
        qa_items: List[QAItem] = []

        # Determine which question types to attempt
        question_types = self._get_applicable_question_types(gen_ctx)

        for q_type in question_types:
            try:
                # Step 1: Evidence filtering and decision
                step1_result = await self._step1_filter_and_decide(
                    gen_ctx=gen_ctx,
                    question_type=q_type
                )

                if not step1_result.should_generate:
                    logger.debug(f"Skipping {q_type.value} for bucket {bucket.bucket_id}: {step1_result.reason}")
                    continue

                # Step 2: Generate detailed QA for each question draft
                for q_draft in step1_result.questions:
                    qa_item = await self._step2_generate_qa(
                        gen_ctx=gen_ctx,
                        question_draft=q_draft,
                        question_type=q_type,
                        media_mapping=media_mapping
                    )

                    if qa_item:
                        qa_items.append(qa_item)

            except Exception as e:
                logger.error(f"Error generating {q_type.value} for bucket {bucket.bucket_id}: {e}")
                continue

        # Build media contexts
        media_contexts = self._build_media_contexts(gen_ctx)

        return IntervalQASet(
            person_id=gen_ctx.person.id,
            window_start=gen_ctx.window_start.isoformat(),
            window_end=gen_ctx.window_end.isoformat(),
            window_index=gen_ctx.window_index,
            context_media=media_contexts,
            context_media_count=len(media_contexts),
            new_media_ids=[item.evidence.id for item in bucket.new_items],
            new_media_count=len(bucket.new_items),
            active_buckets=[self._bucket_to_snapshot(bucket)],
            qa_items=qa_items
        )

    def _get_applicable_question_types(self, gen_ctx: GenerationContext) -> List[QAType]:
        bucket = gen_ctx.bucket
        types = []

        # Get current progress (from the latest item's anchor progress)
        current_progress = bucket.new_items[-1].arc_anchor_progress

        anchor_count = len(bucket.anchor_item_map)

        if self._has_sufficient_time_span(bucket):
            types.append(QAType.TRAJECTORY)

        if current_progress >= PROGRESS_THRESHOLD:
            types.append(QAType.COUNTERFACTUAL)

        types.append(QAType.CAUSAL)

        types.append(QAType.PATTERN)

        if anchor_count >= 1:
            types.append(QAType.COMPARISON)

        if gen_ctx.is_last_window or current_progress >= 50:
            types.append(QAType.INFERENCE)

        types.append(QAType.UNANSWERABLE)

        return types

    def _has_sufficient_time_span(self, bucket: ArcTrajectoryBucket) -> bool:
        if not bucket.items:
            return False

        earliest = min(item.evidence.event_date for item in bucket.items)
        latest = max(item.evidence.event_date for item in bucket.items)

        span_days = (latest - earliest).days
        return span_days >= MIN_TRAJECTORY_SPAN_DAYS

    async def _step1_filter_and_decide(
            self,
            gen_ctx: GenerationContext,
            question_type: QAType
    ) -> Step1Decision:
        bucket = gen_ctx.bucket

        # Prepare evidence context
        new_evidences = self._prepare_evidence_list(bucket.new_items, max_count=NEW_EVIDENCE_MAX_SIZE)
        old_items_len = len(bucket.items) - len(bucket.new_items)
        old_evidences = self._sample_old_evidence(bucket.items[:old_items_len], sample_size=OLD_EVIDENCE_SAMPLE_SIZE)

        anchor_info = {}
        for anchor_id, items in bucket.anchor_item_map.items():
            if items:
                anchor_info[anchor_id] = {
                    "count": len(items),
                    "date_range": f"{items[0].evidence.event_date.isoformat()} - {items[-1].evidence.event_date.isoformat()}",
                    "sample_statements": [item.evidence.statement for item in items[:10]]
                }

        # Build prompt context
        prompt_context = {
            "person_profile": render_person_profile(gen_ctx.person, gen_ctx.relations, self.ctx.lang),
            "arc_subject": bucket.arc_definition.subject,
            "arc_trajectory_summary": bucket.arc_definition.trajectory_summary,
            "arc_anchors": [a.to_dict() for a in bucket.arc_definition.anchors],
            "running_summary": bucket.dynamic_running_summary,
            "new_evidences": new_evidences,
            "sampled_old_evidences": old_evidences,
            "anchor_info": anchor_info,
            "question_type": question_type.value,
            "window_start": gen_ctx.window_start.isoformat(),
            "window_end": gen_ctx.window_end.isoformat(),
            "is_last_window": gen_ctx.is_last_window,
        }

        # Select appropriate prompt template
        prompt_template = f"step1_{question_type.value}.jinja2"

        logger.info(f"Finish Building Context for {prompt_template}")

        prompt = render_instruction(
            filename=prompt_template,
            lang=self.ctx.lang,
            **prompt_context
        )

        response, token_usage = await self.llm_service.ask(
            [Message.system_message(prompt).to_dict()],
            temperature=0.7,
            response_format={"type": "json_object"}
        )

        await self.ctx.tracker.add(
            model=self.llm_service.model,
            generator="QAGenerator",
            prompt_name=f"step1_{question_type.value}",
            usage=token_usage,
        )

        data = parse_llm_response(response)

        return Step1Decision(
            should_generate=data.get("should_generate", False),
            reason=data.get("reason", ""),
            num_questions=data.get("num_questions", 0),
            questions=data.get("questions", [])
        )

    async def _step2_generate_qa(
            self,
            gen_ctx: GenerationContext,
            question_draft: Dict[str, Any],
            question_type: QAType,
            media_mapping: Dict[str, List[Media]]
    ) -> Optional[QAItem]:
        bucket = gen_ctx.bucket

        # Collect relevant evidence details
        relevant_evidence_ids = question_draft.get("relevant_evidence_ids", [])
        relevant_evidences = []
        relevant_medias = []

        for item in bucket.items:
            if item.evidence.id in relevant_evidence_ids:
                relevant_evidences.append(item)
                for media in media_mapping.get(item.evidence.id, []):
                    if media not in relevant_medias:
                        relevant_medias.append(media)

        # Prepare prompt context
        prompt_context = {
            "person_profile": render_person_profile(gen_ctx.person, gen_ctx.relations, self.ctx.lang),
            "friend_context": "作为你的亲密朋友，我们经常聊天分享生活中的喜怒哀乐",
            "question_draft": question_draft.get("draft", ""),
            "question_time": question_draft.get("question_time_anchor", gen_ctx.window_end.isoformat()),
            "time_expression_hint": question_draft.get("time_expression_hint", ""),
            "relevant_evidences": [self._bucket_item_to_dict(item) for item in relevant_evidences],
            "relevant_medias": [media.to_dict() for media in relevant_medias],
            "question_type": question_type.value,
            "arc_subject": bucket.arc_definition.subject,
            # Type-specific context
            "comparison_span": question_draft.get("comparison_span"),
            "trajectory_span": question_draft.get("trajectory_span"),
        }

        prompt = render_instruction(
            filename="step2_generate.jinja2",
            lang=self.ctx.lang,
            **prompt_context
        )

        response, token_usage = await self.llm_service.ask(
            [Message.system_message(prompt).to_dict()],
            temperature=0.7,
            response_format={"type": "json_object"}
        )

        logger.info(f"Generated Q&A for {question_type.value}. LLM Response is: {response}")

        await self.ctx.tracker.add(
            model=self.llm_service.model,
            generator="QAGenerator",
            prompt_name="step2_generate",
            usage=token_usage,
        )

        data = parse_llm_response(response)

        if not data.get("question") or not data.get("answer"):
            return None

        if not data.get("evidence_reasoning"):
            return None

        # Build evidence refs
        used_evidence_ids = []
        evidences_refs = []
        media_refs = []
        media_id_set = set()

        for key, value in data["evidence_reasoning"].items():
            if is_not_number_string(key):
                no_matched = False
                for evidence in relevant_evidences:
                    if evidence.id == key:
                        no_matched = True
                        used_evidence_ids.append(evidence.id)
                        # Build Evidence Ref
                        evidences_refs.append(EvidenceRef(
                            evidence_id=evidence.id,
                            source_span=evidence.statement,
                            reasoning_text=value,
                            related_media_id=[m.id for m in media_mapping.get(evidence.id, [])]
                        ))

                        # Build Media Ref
                        related_medias = [m for m in media_mapping.get(evidence.id, [])]
                        for media in related_medias:
                            pre_len = len(media_id_set)
                            media_id_set.add(media.id)
                            if len(media_id_set) > pre_len:
                                media_refs.append(MediaRef(
                                    media_id=media.id,
                                    medium=media.medium,
                                    event_date=media.event_date.isoformat()
                                ))

                if not no_matched:
                    logger.warning(f"Detecting violated evidence with generated index={key}")
                    return None

            idx = int(key)
            if 0 <= idx < len(relevant_evidences):
                evidence = relevant_evidences[idx].evidence
                used_evidence_ids.append(evidence.id)

                # Build Evidence Ref
                evidences_refs.append(EvidenceRef(
                    evidence_id=evidence.id,
                    source_span=evidence.statement,
                    reasoning_text=value,
                    related_media_id=[m.id for m in media_mapping.get(evidence.id, [])]
                ))

                # Build Media Ref
                related_medias = [m for m in media_mapping.get(evidence.id, [])]
                for media in related_medias:
                    pre_len = len(media_id_set)
                    media_id_set.add(media.id)
                    if len(media_id_set) > pre_len:
                        media_refs.append(MediaRef(
                            media_id=media.id,
                            medium=media.medium,
                            event_date=media.event_date.isoformat()
                        ))
            else:
                logger.warning(f"Detecting violated evidence id={idx}")
                return None

        return QAItem(
            question=data["question"],
            question_type=question_type,
            question_time=question_draft.get("question_time_anchor", gen_ctx.window_end.isoformat()),
            answer=data["answer"],
            answer_type=AnswerType.FREE_TEXT,
            dimension=QADimension(data.get("dimension", "experience")),
            evidence_refs=evidences_refs,
            media_refs=media_refs
        )

    async def _generate_single_point_batch(
            self,
            person: Person,
            relations: List[SocialRelation],
            candidates: List[Tuple[EvidenceUnit, Media, datetime]],
            target_count: int = 25
    ) -> List[QAItem]:
        if not candidates:
            return []

        sample_size = min(target_count * 3, len(candidates))
        sampled = random.sample(candidates, sample_size)

        qa_items: List[QAItem] = []

        for evidence, media, window_end in sampled:
            scenario = random.choice(SINGLE_POINT_SCENARIOS)

            prompt_context = {
                "person_profile": render_person_profile(person, relations, self.ctx.lang),
                "evidence": evidence.to_dict() if hasattr(evidence, 'to_dict') else str(evidence),
                "media": media.to_dict(),
                "scenario": scenario,
                "question_time": window_end.isoformat(),
                "event_date": media.event_date.isoformat(),
            }

            prompt = render_instruction(
                filename="step1_single_point.jinja2",
                lang=self.ctx.lang,
                **prompt_context
            )

            try:
                response, token_usage = await self.llm_service.ask(
                    [Message.system_message(prompt).to_dict()],
                    temperature=0.7,
                    response_format={"type": "json_object"}
                )

                await self.ctx.tracker.add(
                    model=self.llm_service.model,
                    generator="QAGenerator",
                    prompt_name="step1_single_point",
                    usage=token_usage,
                )

                data = parse_llm_response(response)

                if not data.get("should_generate", False):
                    continue

                # Generate the actual question
                qa_item = await self._generate_single_point_qa(
                    person=person,
                    relations=relations,
                    evidence=evidence,
                    media=media,
                    scenario=scenario,
                    question_draft=data,
                    question_time=window_end
                )

                if qa_item:
                    qa_items.append(qa_item)

                if len(qa_items) >= target_count:
                    break

            except Exception as e:
                logger.error(f"Error generating single point QA: {e}")
                continue

        return qa_items

    async def _generate_single_point_qa(
            self,
            person: Person,
            relations: List[SocialRelation],
            evidence: EvidenceUnit,
            media: Media,
            scenario: Dict[str, str],
            question_draft: Dict[str, Any],
            question_time: datetime
    ) -> Optional[QAItem]:
        prompt_context = {
            "person_profile": render_person_profile(person, relations, self.ctx.lang),
            "friend_context": "作为你的亲密朋友，我们经常聊天分享生活",
            "evidence": evidence.to_dict() if hasattr(evidence, 'to_dict') else str(evidence),
            "media": media.to_dict(),
            "scenario": scenario,
            "question_draft": question_draft.get("draft", ""),
            "question_time": question_time.isoformat(),
            "time_expression_hint": question_draft.get("time_expression_hint", ""),
        }

        prompt = render_instruction(
            filename="step2_single_point.jinja2",
            lang=self.ctx.lang,
            **prompt_context
        )

        response, token_usage = await self.llm_service.ask(
            [Message.system_message(prompt).to_dict()],
            temperature=0.7,
            response_format={"type": "json_object"}
        )

        await self.ctx.tracker.add(
            model=self.llm_service.model,
            generator="QAGenerator",
            prompt_name="step2_single_point",
            usage=token_usage,
        )

        data = parse_llm_response(response)

        if not data.get("question") or not data.get("answer"):
            return None

        evidence_refs = [
            EvidenceRef(
                evidence_id=evidence.id,
                source_span=evidence.statement if hasattr(evidence, 'statement') else "",
                reasoning_text="",
                related_media_id=[media.id]
            )
        ]

        media_refs = [
            MediaRef(
                media_id=media.id,
                medium=media.medium,
                event_date=media.event_date.isoformat()
            )
        ]

        return QAItem(
            question=data["question"],
            question_type=QAType.SINGLE_POINT,
            question_time=question_time.isoformat(),
            answer=data["answer"],
            answer_type=AnswerType.FREE_TEXT,
            dimension=QADimension(data.get("dimension", "experience")),
            evidence_refs=evidence_refs,
            media_refs=media_refs
        )

    def _prepare_evidence_list(
            self,
            items: List[BucketItem],
            max_count: int
    ) -> List[Dict[str, Any]]:
        """Prepare evidence list for prompt, with optional truncation."""
        result = []
        for item in items[:max_count]:
            result.append(self._bucket_item_to_dict(item))
        return result

    def _sample_old_evidence(
            self,
            items: List[BucketItem],
            sample_size: int
    ) -> List[Dict[str, Any]]:
        """Uniformly sample from old evidence items."""
        if len(items) <= sample_size:
            return [self._bucket_item_to_dict(item) for item in items]

        # Uniform sampling
        step = len(items) / sample_size
        sampled = []
        idx = 0.0
        for _ in range(sample_size):
            sampled.append(self._bucket_item_to_dict(items[int(idx)]))
            idx += step

        return sampled

    def _bucket_item_to_dict(self, item: BucketItem) -> Dict[str, Any]:
        """Convert BucketItem to dictionary for prompt."""
        evidence = item.evidence
        return {
            "id": evidence.id,
            "event_date": evidence.event_date.isoformat() if hasattr(evidence, 'event_date') else "",
            "statement": evidence.statement if hasattr(evidence, 'statement') else "",
            "significance": evidence.significance if hasattr(evidence, 'significance') else "",
            "arc_state_label": item.arc_state_label,
            "arc_anchor_progress": item.arc_anchor_progress,
            "arc_anchor_mindset": item.arc_anchor_mindset,
            "state_context": item.state_context.to_dict() if item.state_context else {},
        }

    def _bucket_to_snapshot(self, bucket: ArcTrajectoryBucket) -> BucketSnapshot:
        """Convert ArcTrajectoryBucket to BucketSnapshot for output."""
        items = bucket.items + bucket.new_items
        start_date = min(item.evidence.event_date for item in items) if items else datetime.now()
        end_date = max(item.evidence.event_date for item in items) if items else datetime.now()

        return BucketSnapshot(
            bucket_id=bucket.bucket_id,
            topic=bucket.arc_definition.subject,
            summary=bucket.dynamic_running_summary,
            kind=bucket.arc_definition.dimension_type,
            domain="life_arc",
            evidence_count=len(items),
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
            recent_statements=[item.evidence.statement for item in items[-5:] if hasattr(item.evidence, 'statement')],
            has_turning_point=any(
                hasattr(item.evidence, 'significance') and item.evidence.significance == "TRIGGER"
                for item in bucket.new_items
            )
        )

    def _build_media_contexts(
            self,
            gen_ctx: GenerationContext
    ) -> List[MediaContext]:
        """Build media context list for IntervalQASet."""
        media_contexts = []
        medias = self.media_repo.get_in_date_range(person_id=gen_ctx.person.id, start_date=gen_ctx.window_start.isoformat(timespec="seconds"), end_date=gen_ctx.window_end.isoformat(timespec="seconds"))

        for media in medias:
            media_contexts.append(MediaContext.from_media(media))

        return media_contexts

    def _split_medias_by_window(
            self,
            medias: List[Media],
            global_start: datetime,
            global_end: datetime
    ) -> List[MediaWindow]:
        """Split media items into time windows."""
        windows: List[MediaWindow] = []
        n = len(medias)
        i = 0
        start = global_start
        delta = self.window_interval

        while start < global_end and i < n:
            end = min(start + delta, global_end)

            window_medias: List[Media] = []
            j = i
            while j < n and medias[j].event_date < end:
                window_medias.append(medias[j])
                j += 1

            # Extend window if not enough media
            while len(window_medias) < self.min_new_medias_per_interval and end < global_end:
                prev_len = len(window_medias)
                end = min(end + delta, global_end)

                while j < n and medias[j].event_date < end:
                    window_medias.append(medias[j])
                    j += 1

                if len(window_medias) == prev_len:
                    break

            if not window_medias:
                start = end
                continue

            # Cap at max media count with uniform sampling
            if len(window_medias) > self.max_new_medias_per_interval:
                k = len(window_medias)
                max_medias = self.max_new_medias_per_interval
                step = k / max_medias
                selected = []
                idx = 0.0
                for _ in range(max_medias):
                    selected.append(window_medias[int(idx)])
                    idx += step
                window_medias = selected

            windows.append(
                MediaWindow(
                    start_time=start,
                    end_time=end,
                    medias=window_medias
                )
            )

            i = j
            start = end

        return windows
