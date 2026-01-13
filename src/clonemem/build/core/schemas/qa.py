from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
from clonemem.build.core.models import Media
import uuid


class QADimension(str, Enum):
    EXPERIENCE = "experience"
    OPINION = "opinion"
    EMOTION = "emotion"


class QAType(str, Enum):
    # 只关注某个时间点的动态
    SINGLE_POINT = "single_point"
    # 比较两个时间点的差异
    COMPARISON = "comparison"
    # 关注某一主题在一段时间中的走向以及阶段变化
    TRAJECTORY = "trajectory"
    # 反复出现的规律
    PATTERN = "pattern"
    # 因果推理
    CAUSAL = "causal"
    # 基于现有感受进行推断
    COUNTERFACTUAL = "counterfactual"  # 修改名字: 假设...
    # 当上下文信息不足时，应该回答不知道
    UNANSWERABLE = "unanswerable"
    INFERENCE = "inference"
    OTHER = "other"


class AnswerDerivation(str, Enum):
    # Directly supported by a single media span
    EXTRACTIVE = "extractive"
    # Requiring integration of multiple evidence units and temporal reasoning
    INFERENTIAL = "inferential"


class AnswerType(str, Enum):
    FREE_TEXT = "free_text"
    MULTIPLE_CHOICE = "multiple_choice"


class EvidenceRef(BaseModel):
    evidence_id: str
    source_span: Optional[str] = None
    reasoning_text: str
    related_media_id: List[str] = Field(default_factory=list)


class MediaRef(BaseModel):
    media_id: str
    medium: str
    event_date: str


class ChoiceOption(BaseModel):
    id: str      # "A"/"B"/"C"...
    text: str    # Option Text


class QAItem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    question_type: QAType
    question_time: str
    answer: str
    answer_type: AnswerType
    unanswerable_reason: Optional[str] = None
    dimension: QADimension = QADimension.EXPERIENCE

    choices: Optional[List[ChoiceOption]] = None
    correct_choice_id: Optional[List[str]] = None

    evidence_refs: List[EvidenceRef] = Field(default_factory=list)
    media_refs: List[MediaRef] = Field(default_factory=list)

    human_verified: bool = False


class BucketSnapshot(BaseModel):
    bucket_id: str
    topic: str
    summary: str
    kind: str
    domain: str

    evidence_count: int
    start_date: str
    end_date: str

    recent_statements: List[str] = Field(default_factory=list)
    has_turning_point: bool = False


class MediaContext(BaseModel):
    id: str
    medium: str
    event_date: str
    content: str
    audience: Optional[str] = None

    @classmethod
    def from_media(cls, media: Media) -> "MediaContext":
        return cls(
            id=media.id,
            medium=media.medium,
            event_date=media.event_date.isoformat(),
            content=media.content,
            audience=getattr(media, 'audience', None),
        )


class IntervalQASet(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    person_id: str

    window_start: str
    window_end: str
    window_index: int

    context_media: List[MediaContext] = Field(default_factory=list)
    context_media_count: int = 0

    new_media_ids: List[str] = Field(default_factory=list)
    new_media_count: int = 0

    active_buckets: List[BucketSnapshot] = Field(default_factory=list)
    qa_items: List[QAItem] = Field(default_factory=list)

    @property
    def qa_count(self) -> int:
        return len(self.qa_items)

    @property
    def qa_by_dimension(self) -> Dict[str, int]:
        counts = {}
        for qa in self.qa_items:
            dim = qa.dimension.value
            counts[dim] = counts.get(dim, 0) + 1
        return counts

    @property
    def qa_by_difficulty(self) -> Dict[str, int]:
        counts = {}
        for qa in self.qa_items:
            diff = qa.difficulty.value
            counts[diff] = counts.get(diff, 0) + 1
        return counts

    @property
    def qa_by_type(self) -> Dict[str, int]:
        counts = {}
        for qa in self.qa_items:
            t = qa.question_type.value
            counts[t] = counts.get(t, 0) + 1
        return counts

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> "IntervalQASet":
        return cls(**data)

    def to_eval_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "person_id": self.person_id,
            "window": f"{self.window_start} ~ {self.window_end}",
            "questions": [
                {
                    "id": qa.id,
                    "question": qa.question,
                    "dimension": qa.dimension.value,
                    "difficulty": qa.difficulty.value,
                }
                for qa in self.qa_items
            ],
            "answers": {
                qa.id: {
                    "answer": qa.answer,
                    "acceptable": qa.acceptable_answers,
                    "eval_method": qa.eval_method.value,
                }
                for qa in self.qa_items
            }
        }


class BenchmarkMetadata(BaseModel):
    time_range_start: str
    time_range_end: str
    interval_days: int
    person_id: str
    person_profile_summary: Optional[str] = None

    total_intervals: int = 0
    total_qa_items: int = 0
    total_media: int = 0
    total_buckets: int = 0


class BenchmarkStats(BaseModel):
    """Aggregated statistics for the entire benchmark."""
    total_intervals: int = 0
    total_qa_items: int = 0
    total_media: int = 0
    total_buckets: int = 0

    # Distribution by dimension
    qa_by_dimension: Dict[str, int] = Field(default_factory=dict)
    # Distribution by question type
    qa_by_type: Dict[str, int] = Field(default_factory=dict)
    # Distribution by answer type
    qa_by_answer_type: Dict[str, int] = Field(default_factory=dict)

    # Per-interval averages
    avg_qa_per_interval: float = 0.0
    avg_media_per_interval: float = 0.0
    avg_buckets_per_interval: float = 0.0


class Benchmark(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    all_intervals: List[IntervalQASet] = Field(default_factory=list)
    free_text_intervals: List[IntervalQASet] = Field(default_factory=list)
    mul_choice_intervals: List[IntervalQASet] = Field(default_factory=list)

    def add_interval(self, interval: IntervalQASet, answer_type: AnswerType):
        self.all_intervals.append(interval)
        if answer_type == AnswerType.MULTIPLE_CHOICE:
            self.mul_choice_intervals.append(interval)
        else:
            self.free_text_intervals.append(interval)

    def compute_stats(self) -> BenchmarkStats:
        """Compute comprehensive statistics for the benchmark."""
        stats = BenchmarkStats()

        if not self.all_intervals:
            return stats

        stats.total_intervals = len(self.all_intervals)

        all_qa_items: List[QAItem] = []
        total_media = 0
        total_buckets = 0

        for interval in self.all_intervals:
            all_qa_items.extend(interval.qa_items)
            total_media += interval.context_media_count
            total_buckets += len(interval.active_buckets)

        stats.total_qa_items = len(all_qa_items)
        stats.total_media = total_media
        stats.total_buckets = total_buckets

        # Distribution counters
        for qa in all_qa_items:
            # By dimension
            dim = qa.dimension.value
            stats.qa_by_dimension[dim] = stats.qa_by_dimension.get(dim, 0) + 1

            # By question type
            qtype = qa.question_type.value
            stats.qa_by_type[qtype] = stats.qa_by_type.get(qtype, 0) + 1

            # By answer type
            atype = qa.answer_type.value
            stats.qa_by_answer_type[atype] = stats.qa_by_answer_type.get(atype, 0) + 1

        # Averages
        n = stats.total_intervals
        stats.avg_qa_per_interval = stats.total_qa_items / n
        stats.avg_media_per_interval = stats.total_media / n
        stats.avg_buckets_per_interval = stats.total_buckets / n

        return stats

    def to_summary_str(self) -> str:
        """Generate a formatted summary string of the benchmark statistics."""
        stats = self.compute_stats()

        lines = [
            "=" * 60,
            "BENCHMARK SUMMARY",
            "=" * 60,
            "",
            f"Benchmark ID: {self.id}",
            ]

        lines.extend([
            "",
            "-" * 40,
            "OVERALL STATISTICS",
            "-" * 40,
            f"Total Intervals: {stats.total_intervals}",
            f"Total QA Items: {stats.total_qa_items}",
            f"Total Media: {stats.total_media}",
            f"Total Buckets: {stats.total_buckets}",
            "",
            f"Avg QA per Interval: {stats.avg_qa_per_interval:.2f}",
            f"Avg Media per Interval: {stats.avg_media_per_interval:.2f}",
            f"Avg Buckets per Interval: {stats.avg_buckets_per_interval:.2f}",
            "",
            ])

        # Distribution tables
        def format_distribution(title: str, dist: Dict[str, int], total: int) -> List[str]:
            result = ["-" * 40, title, "-" * 40]
            for key, count in sorted(dist.items(), key=lambda x: -x[1]):
                pct = (count / total * 100) if total > 0 else 0
                bar = "█" * int(pct / 5)  # Simple bar chart
                result.append(f"  {key:20s} {count:5d} ({pct:5.1f}%) {bar}")
            result.append("")
            return result

        lines.extend(format_distribution(
            "BY DIMENSION", stats.qa_by_dimension, stats.total_qa_items
        ))
        lines.extend(format_distribution(
            "BY QUESTION TYPE", stats.qa_by_type, stats.total_qa_items
        ))
        lines.extend(format_distribution(
            "BY ANSWER TYPE", stats.qa_by_answer_type, stats.total_qa_items
        ))

        lines.append("=" * 60)

        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_summary_str()

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> "Benchmark":
        return cls(**data)
