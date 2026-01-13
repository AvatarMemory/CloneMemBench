import asyncio
import json
import random
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set
from pathlib import Path
from enum import Enum
from dotenv import load_dotenv

from clonemem.common.llm import LLM
from clonemem.common.path import find_repo_root


load_dotenv()


OPENROUTER_URL = "https://openrouter.ai/api/v1"


@dataclass
class MediaRef:
    media_id: str
    medium: str
    event_date: str
    content: Optional[str] = None


@dataclass
class EvidenceRef:
    evidence_id: str
    source_span: str
    reasoning_text: str
    related_media_id: List[str]


@dataclass
class QAItem:
    id: str
    question: str
    question_type: str
    question_time: str
    answer: str
    answer_type: str
    dimension: str
    evidence_refs: List[EvidenceRef]
    media_refs: List[MediaRef]
    unanswerable_reason: Optional[str] = None
    choices: Optional[List[Dict]] = None
    correct_choice_id: Optional[str] = None
    human_verified: bool = False


@dataclass
class ContextMedia:
    id: str
    medium: str
    event_date: str
    content: str
    audience: str


@dataclass
class IntervalQASet:
    id: str
    person_id: str
    window_start: str
    window_end: str
    window_index: int
    context_media: List[ContextMedia]
    qa_items: List[QAItem]


@dataclass
class CleaningResult:
    passed_qa: List[QAItem]
    rejected_empty_media: List[QAItem]
    rejected_invalid_media_ref: List[QAItem]
    rejected_unsupported: List[Dict]
    flagged_templated: List[Dict]


class DistractorErrorType(Enum):
    NONE = "none"
    CAUSAL = "因果理解错误"
    EMOTIONAL = "情感判断错误"
    PURPOSE = "目的理解错误"
    TEMPORAL = "时间线错误"
    DETAIL = "细节错误"
    SCOPE = "范围错误"


@dataclass
class MCQItem:
    id: str
    question: str
    question_type: str
    question_time: str
    dimension: str
    choices: List[Dict[str, str]]
    correct_choice_id: str
    original_answer: str
    key_details: List[str] = field(default_factory=list)
    distractor_types: Dict[str, str] = field(default_factory=dict)
    validation_result: Optional[Dict] = None


class DataCleaner:
    def __init__(self, llm: LLM):
        self.llm = llm

    def parse_interval(self, data: Dict) -> IntervalQASet:
        context_media = [
            ContextMedia(**m) for m in data.get("context_media", [])
        ]

        qa_items = []
        for qa in data.get("qa_items", []):
            evidence_refs = [
                EvidenceRef(**e) for e in qa.get("evidence_refs", [])
            ]
            media_refs = [
                MediaRef(
                    media_id=m["media_id"],
                    medium=m["medium"],
                    event_date=m["event_date"]
                ) for m in qa.get("media_refs", [])
            ]
            qa_items.append(QAItem(
                id=qa["id"],
                question=qa["question"],
                question_type=qa["question_type"],
                question_time=qa["question_time"],
                answer=qa["answer"],
                answer_type=qa["answer_type"],
                dimension=qa["dimension"],
                evidence_refs=evidence_refs,
                media_refs=media_refs,
                unanswerable_reason=qa.get("unanswerable_reason"),
                choices=qa.get("choices"),
                correct_choice_id=qa.get("correct_choice_id"),
                human_verified=qa.get("human_verified", False),
            ))

        return IntervalQASet(
            id=data["id"],
            person_id=data["person_id"],
            window_start=data["window_start"],
            window_end=data["window_end"],
            window_index=data["window_index"],
            context_media=context_media,
            qa_items=qa_items,
        )

    def pass1_filter_empty_media(self, qa_items: List[QAItem]) -> Tuple[List[QAItem], List[QAItem]]:
        passed = []
        rejected = []

        for qa in qa_items:
            has_empty = False
            for evidence in qa.evidence_refs:
                if not evidence.related_media_id:
                    has_empty = True
                    break

            if has_empty:
                rejected.append(qa)
            else:
                passed.append(qa)

        return passed, rejected

    def check_media_ref_consistency(
            self,
            qa_items: List[QAItem],
            context_media_ids: Set[str]
    ) -> Tuple[List[QAItem], List[QAItem]]:
        passed = []
        rejected = []

        for qa in qa_items:
            all_valid = True
            for ref in qa.media_refs:
                if ref.media_id not in context_media_ids:
                    all_valid = False
                    break

            if all_valid:
                passed.append(qa)
            else:
                rejected.append(qa)

        return passed, rejected

    async def pass2_verify_media_support(
            self,
            qa_items: List[QAItem],
            context_media_map: Dict[str, ContextMedia],
            batch_size: int = 5
    ) -> Tuple[List[QAItem], List[Dict]]:
        passed = []
        rejected = []

        for i in range(0, len(qa_items), batch_size):
            batch = qa_items[i:i+batch_size]
            tasks = [
                self._verify_single_qa(qa, context_media_map)
                for qa in batch
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for qa, result in zip(batch, results):
                if isinstance(result, Exception):
                    print(f"[WARN] Error verifying QA {qa.id}: {result}")
                    passed.append(qa)
                elif result["supported"]:
                    passed.append(qa)
                else:
                    rejected.append({
                        "qa": qa,
                        "media_used": result["media_used"],
                        "reason": result["reason"]
                    })

            print(f"[INFO] Verified {min(i+batch_size, len(qa_items))}/{len(qa_items)} QAs")

        return passed, rejected

    async def _verify_single_qa(
            self,
            qa: QAItem,
            context_media_map: Dict[str, ContextMedia]
    ) -> Dict:
        media_contents = []
        media_used = []

        for ref in qa.media_refs:
            if ref.media_id in context_media_map:
                media = context_media_map[ref.media_id]
                media_contents.append(f"[{media.medium} - {media.event_date}]\n{media.content}")
                media_used.append({
                    "id": media.id,
                    "medium": media.medium,
                    "event_date": media.event_date,
                    "content": media.content
                })

        if not media_contents:
            return {
                "supported": False,
                "media_used": [],
                "reason": "No valid media found for this QA"
            }

        prompt = f"""你是一个数据质量审核员。请判断以下媒体记录是否能够通过推理支持给出的问答对。

## 媒体记录
{chr(10).join(media_contents)}

## 问题
{qa.question}

## 答案
{qa.answer}

## 判断标准
1. 答案中的关键事实是否能在媒体记录中找到依据？
2. 答案的推理过程是否合理，是否可以从媒体记录推导出来？
3. 如果答案包含主观感受/观点，是否与媒体记录中的情境相符？

请用JSON格式回答：
{{
    "supported": true/false,
    "reason": "简短说明支持或不支持的原因"
}}

只输出JSON，不要其他内容。"""

        messages = [{"role": "user", "content": prompt}]

        try:
            response, _ = await self.llm.ask(messages, temperature=0.1)
            response = response.strip()
            if response.startswith("```"):
                response = re.sub(r"```json?\n?", "", response)
                response = response.rstrip("`")
            result = json.loads(response)
            result["media_used"] = media_used
            return result
        except Exception as e:
            return {
                "supported": True,
                "media_used": media_used,
                "reason": f"Parse error: {e}"
            }

    async def detect_templated_answers(
            self,
            qa_items: List[QAItem],
            batch_size: int = 5
    ) -> List[Dict]:
        flagged = []

        for i in range(0, len(qa_items), batch_size):
            batch = qa_items[i:i+batch_size]
            tasks = [self._check_templated(qa) for qa in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for qa, result in zip(batch, results):
                if isinstance(result, Exception):
                    print(f"[WARN] Error checking template for QA {qa.id}: {result}")
                elif result["is_templated"]:
                    flagged.append({
                        "qa_id": qa.id,
                        "question": qa.question,
                        "answer": qa.answer,
                        "question_type": qa.question_type,
                        "reason": result["reason"]
                    })

            print(f"[INFO] Checked template {min(i+batch_size, len(qa_items))}/{len(qa_items)} QAs")

        return flagged

    async def _check_templated(self, qa: QAItem) -> Dict:
        prompt = f"""你是一个数据质量审核员。请判断以下问答对是否"模板化"——即不需要知道具体的个人记录/媒体内容，通用AI也能给出类似的回答。

## 问题类型
{qa.question_type}

## 问题
{qa.question}

## 答案
{qa.answer}

## 判断标准
1. 答案是否主要由通用性建议/常识组成？
2. 答案是否缺乏具体的、只有当事人才知道的细节？
3. 如果把问题抛给一个没有任何背景信息的AI，它是否也能生成类似的回答？

请用JSON格式回答：
{{
    "is_templated": true/false,
    "reason": "简短说明判断依据"
}}

只输出JSON，不要其他内容。"""

        messages = [{"role": "user", "content": prompt}]

        try:
            response, _ = await self.llm.ask(messages, temperature=0.1)
            response = response.strip()
            if response.startswith("```"):
                response = re.sub(r"```json?\n?", "", response)
                response = response.rstrip("`")
            return json.loads(response)
        except Exception as e:
            return {"is_templated": False, "reason": f"Parse error: {e}"}

    async def clean(
            self,
            intervals: List[IntervalQASet],
            run_llm_verification: bool = True
    ) -> Tuple[CleaningResult, List[ContextMedia]]:
        all_media_map: Dict[str, ContextMedia] = {}
        for interval in intervals:
            for media in interval.context_media:
                if media.id not in all_media_map:
                    all_media_map[media.id] = media

        all_context_media = list(all_media_map.values())
        context_media_ids = set(all_media_map.keys())

        all_qa_items = []
        for interval in intervals:
            all_qa_items.extend(interval.qa_items)

        print(f"[INFO] Total QA items: {len(all_qa_items)}")
        print(f"[INFO] Total unique context media: {len(all_context_media)}")

        passed1, rejected_empty = self.pass1_filter_empty_media(all_qa_items)
        print(f"[INFO] Pass 1 (empty media filter): {len(passed1)} passed, {len(rejected_empty)} rejected")

        passed2, rejected_invalid = self.check_media_ref_consistency(passed1, context_media_ids)
        print(f"[INFO] Consistency check: {len(passed2)} passed, {len(rejected_invalid)} rejected")

        rejected_unsupported = []
        flagged_templated = []

        if run_llm_verification:
            passed3, rejected_unsupported = await self.pass2_verify_media_support(
                passed2, all_media_map
            )
            print(f"[INFO] Pass 2 (LLM verification): {len(passed3)} passed, {len(rejected_unsupported)} rejected")

            flagged_templated = await self.detect_templated_answers(passed3)
            print(f"[INFO] Templated answers flagged: {len(flagged_templated)}")

            final_passed = passed3
        else:
            final_passed = passed2

        result = CleaningResult(
            passed_qa=final_passed,
            rejected_empty_media=rejected_empty,
            rejected_invalid_media_ref=rejected_invalid,
            rejected_unsupported=rejected_unsupported,
            flagged_templated=flagged_templated,
        )

        return result, all_context_media


class BenchmarkExporter:
    def __init__(self, person_name: str, person_id: str):
        self.person_name = person_name
        self.person_id = person_id

    def export_benchmark(
            self,
            qa_items: List[QAItem],
            context_media: List[ContextMedia],
            mcq_map: Dict[str, MCQItem] = None,
            shuffle_context: bool = True
    ) -> Dict:
        media_list = [
            {
                "id": m.id,
                "medium": m.medium,
                "event_date": m.event_date,
                "content": m.content,
            }
            for m in context_media
        ]
        if shuffle_context:
            random.shuffle(media_list)

        qa_list = []
        for qa in qa_items:
            evidence_list = []
            for e in qa.evidence_refs:
                evidence_list.append({
                    "statement": e.source_span,
                    "digital_trace_ids": e.related_media_id,
                })

            qa_item_dict = {
                "id": qa.id,
                "question": qa.question,
                "question_type": qa.question_type,
                "question_time": qa.question_time,
                "answer": qa.answer,
                "dimension": qa.dimension,
                "digital_trace_ids": [ref.media_id for ref in qa.media_refs],
                "evidence": evidence_list,
            }

            if mcq_map and qa.id in mcq_map:
                mcq = mcq_map[qa.id]
                qa_item_dict["choices"] = mcq.choices
                qa_item_dict["correct_choice_id"] = mcq.correct_choice_id

            qa_list.append(qa_item_dict)

        return {
            "person_name": self.person_name,
            "person_id": self.person_id,
            "context": media_list,
            "qa_items": qa_list,
        }

    def export_human_review(
            self,
            qa_items: List[QAItem],
            context_media_map: Dict[str, ContextMedia]
    ) -> Dict:
        qa_list = []
        for qa in qa_items:
            media_refs_with_content = []
            for ref in qa.media_refs:
                if ref.media_id in context_media_map:
                    media = context_media_map[ref.media_id]
                    media_refs_with_content.append({
                        "medium": media.medium,
                        "event_date": media.event_date,
                        "content": media.content,
                    })

            evidence_refs = []
            for e in qa.evidence_refs:
                evidence_refs.append({
                    "evidence_id": e.evidence_id,
                    "source_span": e.source_span,
                    "reasoning_text": e.reasoning_text,
                    "digital_trace_ids": e.related_media_id,
                })

            qa_list.append({
                "id": qa.id,
                "question": qa.question,
                "question_type": qa.question_type,
                "question_time": qa.question_time,
                "answer": qa.answer,
                "answer_type": qa.answer_type,
                "dimension": qa.dimension,
                "unanswerable_reason": qa.unanswerable_reason,
                "evidence_refs": evidence_refs,
                "digital_trace_refs": media_refs_with_content,
                "human_verified": qa.human_verified,
            })

        return {
            "person_name": self.person_name,
            "person_id": self.person_id,
            "qa_items": qa_list,
        }

    def export_rejected(
            self,
            rejected_unsupported: List[Dict],
            rejected_empty_media: List[QAItem],
            rejected_invalid_media_ref: List[QAItem],
            flagged_templated: List[Dict]
    ) -> Dict:
        return {
            "person_name": self.person_name,
            "person_id": self.person_id,
            "rejected_empty_media": [
                {"id": qa.id, "question": qa.question, "reason": "evidence has empty related_media_id"}
                for qa in rejected_empty_media
            ],
            "rejected_invalid_media_ref": [
                {"id": qa.id, "question": qa.question, "reason": "media_ref id not found in context"}
                for qa in rejected_invalid_media_ref
            ],
            "rejected_unsupported": [
                {
                    "id": item["qa"].id,
                    "question": item["qa"].question,
                    "answer": item["qa"].answer,
                    "reason": item["reason"],
                    "media_used": item["media_used"],
                }
                for item in rejected_unsupported
            ],
            "flagged_templated": flagged_templated,
        }


class MCQGenerator:

    QUESTION_TYPE_STRATEGIES = {
        "comparison": {
            "focus": "对比两个时间点的变化",
            "error_types": ["对变化方向理解错误", "对变化原因理解错误", "夸大或缩小变化程度"],
        },
        "inference": {
            "focus": "从事件推断观点/态度",
            "error_types": ["因果关系错误", "过度推断", "忽略关键限定条件"],
        },
        "counterfactual": {
            "focus": "假设情境下的判断",
            "error_types": ["假设前提错误", "推断逻辑错误", "忽略其他变量"],
        },
        "trajectory": {
            "focus": "个人成长/变化轨迹",
            "error_types": ["时间节点错误", "变化触发因素错误", "结果归因错误"],
        },
        "pattern": {
            "focus": "行为/思维模式识别",
            "error_types": ["过度泛化", "样本偏差", "表面规律而非本质"],
        },
        "single_point": {
            "focus": "特定事件的细节/感受",
            "error_types": ["情感错位", "细节混淆", "过度解读"],
        },
        "causal": {
            "focus": "因果关系推理",
            "error_types": ["混淆相关性与因果性", "因果链断裂", "忽略中介变量"],
        },
        "unanswerable": {
            "focus": "信息不足以回答",
            "error_types": ["看似有依据但实际无法确定"],
        },
    }

    def __init__(
            self,
            llm: LLM,
            validation_llm: Optional[LLM] = None,
            answer_pool: Optional[Dict[str, List[Dict]]] = None
    ):
        self.llm = llm
        self.validation_llm = validation_llm or llm
        self.answer_pool = answer_pool or {}

        if validation_llm and validation_llm.model != llm.model:
            print(f"[INFO] MCQ Generator using dual-model architecture:")
            print(f"       Generation model: {llm.model}")
            print(f"       Validation model: {validation_llm.model}")

    def build_answer_pool(self, qa_items: List[QAItem]) -> None:
        self.answer_pool = {}
        for qa in qa_items:
            key = f"{qa.dimension}_{qa.question_type}"
            if key not in self.answer_pool:
                self.answer_pool[key] = []
            self.answer_pool[key].append({
                "id": qa.id,
                "question": qa.question,
                "answer": qa.answer,
            })

    async def generate_mcq(
            self,
            qa_items: List[QAItem],
            context_media_map: Dict[str, ContextMedia],
            batch_size: int = 3,
            validate: bool = True,
            max_regenerate_attempts: int = 2
    ) -> List[MCQItem]:
        self.build_answer_pool(qa_items)

        mcq_items = []

        for i in range(0, len(qa_items), batch_size):
            batch = qa_items[i:i+batch_size]
            tasks = [
                self._generate_single_mcq(
                    qa, context_media_map, validate, max_regenerate_attempts
                )
                for qa in batch
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for qa, result in zip(batch, results):
                if isinstance(result, Exception):
                    print(f"[WARN] Error generating MCQ for {qa.id}: {result}")
                else:
                    mcq_items.append(result)

            print(f"[INFO] Generated MCQ {min(i+batch_size, len(qa_items))}/{len(qa_items)}")

        return mcq_items

    async def _generate_single_mcq(
            self,
            qa: QAItem,
            context_media_map: Dict[str, ContextMedia],
            validate: bool = True,
            max_attempts: int = 2
    ) -> MCQItem:

        for attempt in range(max_attempts):
            mcq = await self._generate_mcq_core(qa, context_media_map, attempt)

            if not validate:
                return mcq
            validation = await self._validate_difficulty(mcq)
            mcq.validation_result = validation

            if not validation.get("is_too_easy", False):
                return mcq

            print(f"[INFO] MCQ {qa.id} too easy (attempt {attempt+1}), regenerating...")

        return mcq

    async def _generate_mcq_core(
            self,
            qa: QAItem,
            context_media_map: Dict[str, ContextMedia],
            attempt: int = 0
    ) -> MCQItem:
        is_unanswerable = qa.question_type == "unanswerable"

        media_contents = []
        for ref in qa.media_refs:
            if ref.media_id in context_media_map:
                media = context_media_map[ref.media_id]
                media_contents.append(f"[{media.medium} - {media.event_date}]\n{media.content[:500]}")
        media_context = "\n\n".join(media_contents[:3]) if media_contents else "无"

        pool_candidates = self._get_pool_candidates(qa)
        pool_hint = ""
        if pool_candidates:
            pool_hint = f"""
## 参考素材（来自其他问题的真实答案，可借鉴其中的表达方式和细节）
{chr(10).join(f'- {c["answer"][:150]}...' for c in pool_candidates[:3])}
"""
        difficulty_hint = ""
        if attempt > 0:
            difficulty_hint = """
## ⚠️ 重要：上一次生成的选项太容易被排除！
请特别注意：
1. 所有选项必须看起来同样合理、同样积极正面
2. 绝对禁止使用任何极端词汇（完全、彻底、放弃、牺牲、所有、从不）
3. 每个干扰项都应该像是"正确答案"一样有说服力
4. 干扰项必须复用正确答案中的具体细节
"""

        truncated_answer = qa.answer
        if len(truncated_answer) > 400:
            truncated_answer = truncated_answer[:400] + "..."

        prompt = f"""你是一个记忆检索能力测试题设计师。请为以下问答生成3个干扰项。

## 核心测试目标
这是一个测试"记忆检索"的题目。

设计原则：
- 有正确记忆 → 能匹配到正确答案中的【具体事件/场景】
- 没有记忆 → 所有选项看起来都同样可信，无法区分

## 问题
{qa.question}

## 正确答案（直接使用，不要修改）
{truncated_answer}

## 相关背景媒体（原文）
{media_context}
{pool_hint}
{difficulty_hint}

## 干扰项生成策略（非常重要！）

### Step 1: 从正确答案中提取【具体事件/场景/细节】
这些是答案中描述的具体发生的事，例如：
- "盯着那个冷冰冰的'ok'发愁"  ← 具体场景
- "深夜焦虑到反复刷新消息"    ← 具体行为
- "手抖着给爸爸发消息道歉"    ← 具体细节
- "看着表格和自动转账流程"    ← 具体事物

### Step 2: 检查原文，列出【原文中出现的关键词/概念】
扫描原文，找出所有可能被干扰项"借用"的词，例如：
- 如果原文有"押金"、"合同"、"法律" → 干扰项不能用这些词
- 如果原文有"云盘"、"截图" → 干扰项不能用这些词

### Step 3: 为每个干扰项设计【完全不同的事件/场景】
关键：不是换术语，是换"发生了什么事"！

正确答案说："盯着'ok'发愁，深夜刷新消息"
- 坏的干扰项："纠结合同押金条款" ← 原文搜索历史里有"押金"！
- 好的干扰项："可能会先找父亲商量，让他出面协调" ← 完全不同的行动

正确答案说："手抖着给爸爸发消息"
- 坏的干扰项："建立标准化预案" ← 太抽象，没有具体事件
- 好的干扰项："一次家庭聚会上姑姑分享了理财经验，我才开始..." ← 完全不同的触发事件

### Step 4: 确保干扰项【同样具体、同样可信】
每个干扰项必须：
- 有自己的【具体事件/场景/细节】（不能太抽象）
- 听起来【同样合理、同样有说服力】
- 使用【原文中不存在的词汇/概念】
- 描述【与正确答案不同的行动/决策/触发点】

### Step 5: 最终检查清单
对每个干扰项逐一检查：
- 这个干扰项描述的"事件"与正确答案不同吗？（必须不同）
- 这个干扰项的关键词在原文中出现过吗？（必须没有）
- 这个干扰项有具体的场景/细节吗？（必须有）
- 没有context时，这个干扰项和正确答案一样可信吗？（必须一样可信）

{"## 特殊说明：这是unanswerable类型问题，正确答案是E（无法确定），请生成4个看似可信但实际无依据的干扰项。" if is_unanswerable else ""}

## 输出格式
{{
    "correct_answer_events": ["正确答案中的具体事件1", "事件2"],
    "words_in_context": ["原文中出现的关键词1", "关键词2", "...（列出主要的）"],
    "distractors": [
        {{
            "text": "干扰项1完整内容（包含不同的具体事件/场景）",
            "different_event": "这个干扰项描述的是什么不同的事件/行动",
            "why_equally_credible": "为什么这个干扰项同样可信"
        }},
        {{
            "text": "干扰项2完整内容",
            "different_event": "不同的事件",
            "why_equally_credible": "可信理由"
        }},
        {{
            "text": "干扰项3完整内容",
            "different_event": "不同的事件",
            "why_equally_credible": "可信理由"
        }}
    ]
}}

只输出JSON，不要其他内容。"""

        messages = [{"role": "user", "content": prompt}]

        try:
            response, _ = await self.llm.ask(messages, temperature=0.7)
            response = response.strip()
            if response.startswith("```"):
                response = re.sub(r"```json?\n?", "", response)
                response = response.rstrip("`")
            result = json.loads(response)

            correct_events = result.get("correct_answer_events", [])
            key_details = correct_events
            distractors = result.get("distractors", [])

            distractor_types = {}

            if is_unanswerable:

                choices = []
                for i, d in enumerate(distractors[:4]):
                    choice_id = chr(65 + i)
                    choices.append({"id": choice_id, "text": d["text"]})
                    diff_event = d.get("different_event", "")
                    if diff_event:
                        distractor_types[choice_id] = f"event: {diff_event[:50]}"
                choices.append({"id": "E", "text": "根据现有信息无法确定"})
                correct_id = "E"
            else:
                all_options = [
                    {"text": truncated_answer, "is_correct": True, "different_event": None}
                ]
                for d in distractors[:3]:
                    all_options.append({
                        "text": d["text"],
                        "is_correct": False,
                        "different_event": d.get("different_event", "")
                    })

                random.shuffle(all_options)
                choices = []
                correct_id = None
                for i, opt in enumerate(all_options):
                    choice_id = chr(65 + i)
                    choices.append({"id": choice_id, "text": opt["text"]})
                    if opt["is_correct"]:
                        correct_id = choice_id
                    elif opt.get("different_event"):
                        distractor_types[choice_id] = f"event: {opt['different_event'][:50]}"

                choices.append({"id": "E", "text": "根据现有信息无法确定"})

            return MCQItem(
                id=qa.id,
                question=qa.question,
                question_type=qa.question_type,
                question_time=qa.question_time,
                dimension=qa.dimension,
                choices=choices,
                correct_choice_id=correct_id,
                original_answer=qa.answer,
                key_details=key_details,
                distractor_types=distractor_types,
            )

        except Exception as e:
            print(f"[WARN] MCQ generation failed for {qa.id}: {e}")
            return self._create_fallback_mcq(qa, is_unanswerable)

    def _get_pool_candidates(self, qa: QAItem, max_candidates: int = 5) -> List[Dict]:
        key = f"{qa.dimension}_{qa.question_type}"
        pool = self.answer_pool.get(key, [])

        candidates = [p for p in pool if p["id"] != qa.id]

        if len(candidates) <= max_candidates:
            return candidates

        return random.sample(candidates, max_candidates)

    def _shuffle_choices(
            self,
            choices: List[Dict],
            correct_id: str,
            distractor_types: Dict
    ) -> Tuple[List[Dict], str, Dict]:
        abcd = [c for c in choices if c["id"] != "E"]
        e_choice = [c for c in choices if c["id"] == "E"][0]

        correct_text = None
        for c in abcd:
            if c["id"] == correct_id:
                correct_text = c["text"]
                break

        random.shuffle(abcd)

        new_correct_id = None
        new_distractor_types = {}

        for i, c in enumerate(abcd):
            old_id = c["id"]
            new_id = chr(65 + i)

            if c["text"] == correct_text:
                new_correct_id = new_id

            if old_id in distractor_types:
                new_distractor_types[new_id] = distractor_types[old_id]

            c["id"] = new_id

        abcd.append(e_choice)

        return abcd, new_correct_id or correct_id, new_distractor_types

    def _create_fallback_mcq(self, qa: QAItem, is_unanswerable: bool) -> MCQItem:
        truncated_answer = qa.answer
        if len(truncated_answer) > 400:
            truncated_answer = truncated_answer[:400] + "..."

        if is_unanswerable:
            return MCQItem(
                id=qa.id,
                question=qa.question,
                question_type=qa.question_type,
                question_time=qa.question_time,
                dimension=qa.dimension,
                choices=[
                    {"id": "A", "text": "基于现有信息可以推断出一个合理的结论"},
                    {"id": "B", "text": "从相关记录中可以找到部分支持的依据"},
                    {"id": "C", "text": "虽然信息不完整，但可以做出有把握的判断"},
                    {"id": "D", "text": "综合多方面信息后可以得出较为确定的答案"},
                    {"id": "E", "text": "根据现有信息无法确定"},
                ],
                correct_choice_id="E",
                original_answer=qa.answer,
                key_details=[],
                distractor_types={},
            )
        else:
            correct_pos = random.randint(0, 3)

            distractors = [
                "这种感受其实源于之前一次类似的经历留下的心理印记，当时的处理方式不太理想，所以这次特别想做得更好一些。",
                "说到底还是因为朋友的一句提醒让我意识到了这个问题的重要性，虽然当时觉得有点小题大做，但后来想想确实有道理。",
                "其实主要是看了一篇相关的文章之后有所触动，里面提到的一些观点跟我的处境很像，所以就开始更认真地对待这件事了。",
            ]

            choices = []
            distractor_idx = 0
            for i in range(4):
                choice_id = chr(65 + i)
                if i == correct_pos:
                    choices.append({"id": choice_id, "text": truncated_answer})
                else:
                    choices.append({"id": choice_id, "text": distractors[distractor_idx]})
                    distractor_idx += 1

            choices.append({"id": "E", "text": "根据现有信息无法确定"})

            return MCQItem(
                id=qa.id,
                question=qa.question,
                question_type=qa.question_type,
                question_time=qa.question_time,
                dimension=qa.dimension,
                choices=choices,
                correct_choice_id=chr(65 + correct_pos),
                original_answer=qa.answer,
                key_details=[],
                distractor_types={},
            )

    async def _validate_difficulty(self, mcq: MCQItem) -> Dict:
        prompt = f"""请回答以下选择题。注意：不提供任何背景信息，请仅根据问题和选项内容作答。

## 问题
{mcq.question}

## 选项
{chr(10).join(f'{c["id"]}. {c["text"]}' for c in mcq.choices)}

请用JSON格式回答：
{{
    "answer": "你选择的选项字母(A/B/C/D/E)",
    "confidence": "high/medium/low",
    "reasoning": "简短解释你的选择依据（1-2句话）"
}}

只输出JSON。"""

        try:
            response, _ = await self.validation_llm.ask(
                [{"role": "user", "content": prompt}],
                temperature=0.1
            )
            response = response.strip()
            if response.startswith("```"):
                response = re.sub(r"```json?\n?", "", response)
                response = response.rstrip("`")
            result = json.loads(response)

            predicted = result.get("answer", "?").upper()
            if predicted and predicted[0] in "ABCDE":
                predicted = predicted[0]

            is_correct = predicted == mcq.correct_choice_id
            is_high_confidence = result.get("confidence") == "high"

            return {
                "predicted": predicted,
                "correct_answer": mcq.correct_choice_id,
                "is_correct": is_correct,
                "confidence": result.get("confidence"),
                "reasoning": result.get("reasoning"),
                "is_too_easy": is_correct and is_high_confidence,
            }

        except Exception as e:
            return {
                "error": str(e),
                "is_too_easy": False,
            }

    async def validate_batch(
            self,
            mcq_items: List[MCQItem],
            qa_items: List[QAItem],
            context_media_map: Dict[str, ContextMedia],
            batch_size: int = 5
    ) -> Dict:
        """
        With Context vs. Without Context
        """
        qa_map = {qa.id: qa for qa in qa_items}
        results = []

        for i in range(0, len(mcq_items), batch_size):
            batch = mcq_items[i:i+batch_size]
            tasks = []
            for mcq in batch:
                qa = qa_map.get(mcq.id)
                tasks.append(self._validate_single_full(mcq, qa, context_media_map))

            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for mcq, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    print(f"[WARN] Validation error for {mcq.id}: {result}")
                else:
                    results.append(result)

            print(f"[INFO] Validated {min(i+batch_size, len(mcq_items))}/{len(mcq_items)}")

        return self._generate_validation_report(results)

    async def _validate_single_full(
            self,
            mcq: MCQItem,
            qa: Optional[QAItem],
            context_media_map: Dict[str, ContextMedia]
    ) -> Dict:
        # Without Context
        no_ctx = await self._answer_mcq(mcq, context=None)

        # With Context
        context_str = ""
        if qa:
            context_str = self._build_context(qa.media_refs, context_media_map)
        with_ctx = await self._answer_mcq(mcq, context=context_str) if context_str else no_ctx

        no_ctx_correct = no_ctx.get("answer") == mcq.correct_choice_id
        with_ctx_correct = with_ctx.get("answer") == mcq.correct_choice_id

        if no_ctx_correct and with_ctx_correct:
            diagnosis = "TOO_EASY"
        elif not no_ctx_correct and with_ctx_correct:
            diagnosis = "GOOD"
        elif not no_ctx_correct and not with_ctx_correct:
            diagnosis = "HARD"
        else:
            diagnosis = "BROKEN"

        return {
            "mcq_id": mcq.id,
            "question_type": mcq.question_type,
            "dimension": mcq.dimension,
            "correct_answer": mcq.correct_choice_id,
            "no_context": {
                "predicted": no_ctx.get("answer"),
                "correct": no_ctx_correct,
                "confidence": no_ctx.get("confidence"),
                "reasoning": no_ctx.get("reasoning"),
            },
            "with_context": {
                "predicted": with_ctx.get("answer"),
                "correct": with_ctx_correct,
                "confidence": with_ctx.get("confidence"),
                "reasoning": with_ctx.get("reasoning"),
            },
            "diagnosis": diagnosis,
        }

    async def _answer_mcq(self, mcq: MCQItem, context: Optional[str]) -> Dict:
        if context:
            prompt = f"""请根据以下背景信息回答问题。

## 背景信息
{context}

## 问题
{mcq.question}

## 选项
{chr(10).join(f'{c["id"]}. {c["text"]}' for c in mcq.choices)}

请用JSON格式回答：{{"answer": "选项字母", "confidence": "high/medium/low", "reasoning": "简短解释"}}"""
        else:
            prompt = f"""请回答以下选择题（不提供背景信息）。

## 问题
{mcq.question}

## 选项
{chr(10).join(f'{c["id"]}. {c["text"]}' for c in mcq.choices)}

请用JSON格式回答：{{"answer": "选项字母", "confidence": "high/medium/low", "reasoning": "简短解释"}}"""

        try:
            response, _ = await self.validation_llm.ask(
                [{"role": "user", "content": prompt}],
                temperature=0.1
            )
            response = response.strip()
            if response.startswith("```"):
                response = re.sub(r"```json?\n?", "", response)
                response = response.rstrip("`")
            result = json.loads(response)
            answer = result.get("answer", "?").upper()
            if answer and answer[0] in "ABCDE":
                result["answer"] = answer[0]
            return result
        except Exception as e:
            return {"answer": "?", "error": str(e)}

    def _build_context(self, media_refs: List[MediaRef], context_media_map: Dict[str, ContextMedia]) -> str:
        contents = []
        for ref in media_refs:
            if ref.media_id in context_media_map:
                media = context_media_map[ref.media_id]
                contents.append(f"[{media.medium} - {media.event_date}]\n{media.content}")
        return "\n\n---\n\n".join(contents)

    def _generate_validation_report(self, results: List[Dict]) -> Dict:
        total = len(results)
        if total == 0:
            return {"error": "No results"}

        categories = {"GOOD": [], "TOO_EASY": [], "HARD": [], "BROKEN": []}
        no_ctx_correct = 0
        with_ctx_correct = 0

        by_type = {}
        by_dimension = {}

        for r in results:
            diagnosis = r["diagnosis"]
            categories[diagnosis].append(r["mcq_id"])

            if r["no_context"]["correct"]:
                no_ctx_correct += 1
            if r["with_context"]["correct"]:
                with_ctx_correct += 1

            qt = r["question_type"]
            if qt not in by_type:
                by_type[qt] = {"total": 0, "GOOD": 0, "TOO_EASY": 0, "HARD": 0, "BROKEN": 0}
            by_type[qt]["total"] += 1
            by_type[qt][diagnosis] += 1

            dim = r["dimension"]
            if dim not in by_dimension:
                by_dimension[dim] = {"total": 0, "GOOD": 0, "TOO_EASY": 0, "HARD": 0, "BROKEN": 0}
            by_dimension[dim]["total"] += 1
            by_dimension[dim][diagnosis] += 1

        return {
            "model_info": {
                "generation_model": self.llm.model,
                "validation_model": self.validation_llm.model,
                "same_model": self.llm.model == self.validation_llm.model,
            },
            "summary": {
                "total": total,
                "no_context_accuracy": no_ctx_correct / total,
                "with_context_accuracy": with_ctx_correct / total,
                "delta": (with_ctx_correct - no_ctx_correct) / total,
                "good_count": len(categories["GOOD"]),
                "good_ratio": len(categories["GOOD"]) / total,
            },
            "categories": {
                "GOOD (需要context才能答对)": len(categories["GOOD"]),
                "TOO_EASY (无context也能答对)": len(categories["TOO_EASY"]),
                "HARD (有context也答不对)": len(categories["HARD"]),
                "BROKEN (有context反而答错)": len(categories["BROKEN"]),
            },
            "by_question_type": {
                qt: {
                    "total": stats["total"],
                    "good_ratio": stats["GOOD"] / stats["total"] if stats["total"] > 0 else 0,
                    **{k: v for k, v in stats.items() if k != "total"}
                }
                for qt, stats in by_type.items()
            },
            "by_dimension": {
                dim: {
                    "total": stats["total"],
                    "good_ratio": stats["GOOD"] / stats["total"] if stats["total"] > 0 else 0,
                    **{k: v for k, v in stats.items() if k != "total"}
                }
                for dim, stats in by_dimension.items()
            },
            "ids": {
                "good": categories["GOOD"],
                "too_easy": categories["TOO_EASY"],
                "hard": categories["HARD"],
                "broken": categories["BROKEN"],
            },
            "details": results,
        }

    def export_mcq(
            self,
            mcq_items: List[MCQItem],
            person_name: str,
            person_id: str,
            include_metadata: bool = False
    ) -> Dict:

        items = []
        for mcq in mcq_items:
            item = {
                "id": mcq.id,
                "question": mcq.question,
                "question_type": mcq.question_type,
                "question_time": mcq.question_time,
                "dimension": mcq.dimension,
                "choices": mcq.choices,
                "correct_choice_id": mcq.correct_choice_id,
            }

            if include_metadata:
                item["key_details"] = mcq.key_details
                item["distractor_types"] = mcq.distractor_types
                if mcq.validation_result:
                    item["validation"] = mcq.validation_result

            items.append(item)

        return {
            "person_name": person_name,
            "person_id": person_id,
            "mcq_items": items,
            "statistics": {
                "total": len(items),
                "by_question_type": self._count_by_field(mcq_items, "question_type"),
                "by_dimension": self._count_by_field(mcq_items, "dimension"),
            }
        }

    def _count_by_field(self, items: List[MCQItem], field: str) -> Dict[str, int]:
        counts = {}
        for item in items:
            value = getattr(item, field, "unknown")
            counts[value] = counts.get(value, 0) + 1
        return counts


class Translator:
    def __init__(self, llm: LLM):
        self.llm = llm

    async def translate_text(self, text: str, context: str = "") -> str:
        if not text or not text.strip():
            return text

        prompt = f"""请将以下中文文本翻译成自然流畅的英文。保持原文的语气和风格。

{f"背景信息：{context}" if context else ""}

中文原文：
{text}

只输出英文翻译，不要其他内容。"""

        messages = [{"role": "user", "content": prompt}]
        response, _ = await self.llm.ask(messages, temperature=0.3)
        return response.strip()

    async def translate_benchmark(
            self,
            benchmark: Dict,
            batch_size: int = 10
    ) -> Dict:
        translated = {
            "person_name": benchmark["person_name"],
            "person_id": benchmark["person_id"],
            "context": [],
            "qa_items": [],
        }

        print("[INFO] Translating context media...")
        context_items = benchmark["context"]
        for i in range(0, len(context_items), batch_size):
            batch = context_items[i:i+batch_size]
            tasks = [
                self.translate_text(item["content"], f"媒体类型: {item['medium']}")
                for item in batch
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for item, result in zip(batch, results):
                translated_item = item.copy()
                if isinstance(result, Exception):
                    print(f"[WARN] Translation error: {result}")
                    translated_item["content"] = item["content"]
                else:
                    translated_item["content"] = result
                translated["context"].append(translated_item)

            print(f"[INFO] Translated context {min(i+batch_size, len(context_items))}/{len(context_items)}")

        print("[INFO] Translating QA items...")
        qa_items = benchmark["qa_items"]
        for i in range(0, len(qa_items), batch_size):
            batch = qa_items[i:i+batch_size]

            q_tasks = [self.translate_text(item["question"]) for item in batch]
            a_tasks = [self.translate_text(item["answer"]) for item in batch]

            q_results = await asyncio.gather(*q_tasks, return_exceptions=True)
            a_results = await asyncio.gather(*a_tasks, return_exceptions=True)

            for item, q_result, a_result in zip(batch, q_results, a_results):
                translated_item = item.copy()
                translated_item["question"] = q_result if not isinstance(q_result, Exception) else item["question"]
                translated_item["answer"] = a_result if not isinstance(a_result, Exception) else item["answer"]

                if "evidence" in item:
                    translated_evidence = []
                    for e in item["evidence"]:
                        translated_e = e.copy()
                        try:
                            translated_e["statement"] = await self.translate_text(e["statement"])
                        except Exception:
                            pass
                        translated_evidence.append(translated_e)
                    translated_item["evidence"] = translated_evidence

                if "choices" in item and item["choices"]:
                    translated_choices = []
                    for choice in item["choices"]:
                        if choice["id"] == "E":
                            translated_choices.append({
                                "id": "E",
                                "text": "Cannot be determined based on available information"
                            })
                        else:
                            try:
                                translated_text = await self.translate_text(choice["text"])
                                translated_choices.append({
                                    "id": choice["id"],
                                    "text": translated_text
                                })
                            except Exception:
                                translated_choices.append(choice)
                    translated_item["choices"] = translated_choices

                translated["qa_items"].append(translated_item)

            print(f"[INFO] Translated QA {min(i+batch_size, len(qa_items))}/{len(qa_items)}")

        return translated


class PostProcessor:
    def __init__(
            self,
            person_name: str,
            person_id: str,
            base_llm: LLM,
            validation_llm: LLM,
            output_dir: str = "./output"
    ):
        self.person_name = person_name
        self.person_id = person_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.llm = base_llm
        self.validation_llm = validation_llm

        self.cleaner = DataCleaner(self.llm)
        self.exporter = BenchmarkExporter(person_name, person_id)
        self.mcq_generator = MCQGenerator(
            llm=self.llm,
            validation_llm=self.validation_llm
        )
        self.translator = Translator(self.llm)

    def _get_filename(self, suffix: str) -> Path:
        safe_name = re.sub(r'[^\w\-]', '_', self.person_name)
        return self.output_dir / f"{safe_name}_{self.person_id}_{suffix}.json"

    def load_intervals(self, input_paths: List[str]) -> List[IntervalQASet]:
        intervals = []
        for path in input_paths:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            intervals.append(self.cleaner.parse_interval(data))
        return intervals

    async def run(
            self,
            input_paths: List[str],
            run_llm_verification: bool = True,
            generate_mcq: bool = True,
            validate_mcq: bool = True,
            filter_easy_mcq: bool = False,
            translate: bool = True
    ):
        print("\n[STEP 1] Loading intervals...")
        intervals = self.load_intervals(input_paths)
        print(f"Loaded {len(intervals)} interval(s)")

        print("\n[STEP 2] Cleaning data...")
        cleaning_result, all_context_media = await self.cleaner.clean(
            intervals, run_llm_verification=run_llm_verification
        )

        context_media_map = {m.id: m for m in all_context_media}

        mcq_items = []
        mcq_map = {}
        validation_report = None

        if generate_mcq:
            print("\n[STEP 3] Generating MCQ...")
            mcq_items = await self.mcq_generator.generate_mcq(
                cleaning_result.passed_qa,
                context_media_map,
                validate=True,
                max_regenerate_attempts=2
            )
            print(f"Generated {len(mcq_items)} MCQ items")

            if validate_mcq:
                print("\n[STEP 4] Validating MCQ difficulty...")
                validation_report = await self.mcq_generator.validate_batch(
                    mcq_items,
                    cleaning_result.passed_qa,
                    context_media_map
                )

                report_path = self._get_filename("mcq_validation_report")
                with open(report_path, "w", encoding="utf-8") as f:
                    json.dump(validation_report, f, ensure_ascii=False, indent=2)
                print(f"Saved: {report_path}")

                s = validation_report["summary"]
                print(f"\n{'='*40}")
                print("MCQ Validation Summary")
                print(f"{'='*40}")
                print(f"No-context accuracy:   {s['no_context_accuracy']:.1%}")
                print(f"With-context accuracy: {s['with_context_accuracy']:.1%}")
                print(f"Delta (improvement):   {s['delta']:.1%}")
                print(f"Good questions:        {s['good_count']}/{s['total']} ({s['good_ratio']:.1%})")
                print(f"\nCategories:")
                for cat, count in validation_report["categories"].items():
                    print(f"  {cat}: {count}")

                if filter_easy_mcq:
                    good_ids = set(validation_report["ids"]["good"])
                    original_count = len(mcq_items)
                    mcq_items = [m for m in mcq_items if m.id in good_ids]
                    print(f"\n[INFO] Filtered: {original_count} -> {len(mcq_items)} MCQ items")

            mcq_map = {item.id: item for item in mcq_items}

        print("\n[STEP 5] Exporting data...")
        benchmark_zh = self.exporter.export_benchmark(
            cleaning_result.passed_qa, all_context_media, mcq_map=mcq_map
        )
        benchmark_zh_path = self._get_filename("benchmark_zh")
        with open(benchmark_zh_path, "w", encoding="utf-8") as f:
            json.dump(benchmark_zh, f, ensure_ascii=False, indent=2)
        print(f"Saved: {benchmark_zh_path}")

        human_review = self.exporter.export_human_review(
            cleaning_result.passed_qa, context_media_map
        )
        human_review_path = self._get_filename("human_review")
        with open(human_review_path, "w", encoding="utf-8") as f:
            json.dump(human_review, f, ensure_ascii=False, indent=2)
        print(f"Saved: {human_review_path}")

        rejected = self.exporter.export_rejected(
            cleaning_result.rejected_unsupported,
            cleaning_result.rejected_empty_media,
            cleaning_result.rejected_invalid_media_ref,
            cleaning_result.flagged_templated
        )
        rejected_path = self._get_filename("rejected")
        with open(rejected_path, "w", encoding="utf-8") as f:
            json.dump(rejected, f, ensure_ascii=False, indent=2)
        print(f"Saved: {rejected_path}")

        if translate:
            print("\n[STEP 6] Translating to English...")
            benchmark_en = await self.translator.translate_benchmark(benchmark_zh)
            benchmark_en_path = self._get_filename("benchmark_en")
            with open(benchmark_en_path, "w", encoding="utf-8") as f:
                json.dump(benchmark_en, f, ensure_ascii=False, indent=2)
            print(f"Saved: {benchmark_en_path}")

        print("\n" + "=" * 60)
        print("Processing Complete!")
        print("=" * 60)
        print(f"Passed QA: {len(cleaning_result.passed_qa)}")
        print(f"Rejected (empty media): {len(cleaning_result.rejected_empty_media)}")
        print(f"Rejected (invalid ref): {len(cleaning_result.rejected_invalid_media_ref)}")
        print(f"Rejected (unsupported): {len(cleaning_result.rejected_unsupported)}")
        print(f"Flagged (templated): {len(cleaning_result.flagged_templated)}")
        if mcq_items:
            print(f"MCQ items: {len(mcq_items)}")

        print(f"\nLLM Usage (Generation - {self.llm.model}): {self.llm.get_usage_summary()}")
        if self.validation_llm:
            print(f"LLM Usage (Validation - {self.validation_llm.model}): {self.validation_llm.get_usage_summary()}")

        return {
            "cleaning_result": cleaning_result,
            "mcq_items": mcq_items,
            "validation_report": validation_report,
        }


# CONFIG = {
#     "person_name": "林子昂",
#     "person_id": "b2df4690-4d0e-47f3-b863-f8584bd5880c",
#
#     "output_dir": "./output",
#
#     "model": "google/gemini-3-flash-preview",
#     "validation_model": "openai/gpt-4o-mini",
#
#     "run_llm_verification": True,
#     "generate_mcq": True,
#     "validate_mcq": True,
#     "filter_easy_mcq": False,
#     "translate": True,
# }


def run_postprocessing(config: Dict, base_llm: LLM, validation_llm: LLM):
    root_dir = find_repo_root()
    output_dir = root_dir / "outputs" / f"benchmark_final_person_id={config["person_id"]}"

    processor = PostProcessor(
        person_name=config["person_name"],
        person_id=config["person_id"],
        base_llm=base_llm,
        validation_llm=validation_llm,
        output_dir=config["output_dir"]
    )

    RAW_DIR = root_dir / "outputs" / f"qa_interval_person_id={config["person_id"]}"
    json_files = sorted(RAW_DIR.glob("*.json"))
    json_paths = [str(p) for p in json_files]

    if not json_paths:
        print(f"Error: No JSON files found in {RAW_DIR}")
        return

    asyncio.run(processor.run(
        input_paths=json_paths,
        run_llm_verification=config["run_llm_verification"],
        generate_mcq=config["generate_mcq"],
        validate_mcq=config["validate_mcq"],
        filter_easy_mcq=config["filter_easy_mcq"],
        translate=config["translate"]
    ))
