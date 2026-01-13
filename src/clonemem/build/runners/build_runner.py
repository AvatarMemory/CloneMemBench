import asyncio
import datetime
import logging
import uuid
from pathlib import Path
from typing import Any, Dict

from clonemem.build.core.database.repositories import PersonRepository, SocialRelationRepository, LifeArcRepository
from clonemem.common.config import load_dotenv_required, require_env, require_env_many
from clonemem.build.core.models import BigFiveTraits
from clonemem.build.pipeline import BenchmarkPipeline
from clonemem.build.context import GenContext
from clonemem.build.core.services import Neo4jConnection
from clonemem.build.core.utils.i18n import Lang
from clonemem.common.llm import LLM
from clonemem.common.llm import TokenTracker


logger = logging.getLogger("cloneMem.build")


def _lang_from_str(s: str) -> Lang:
    s = (s or "").lower()
    if s.startswith("zh"):
        return Lang.ZH
    if s.startswith("en"):
        return Lang.EN
    raise ValueError(f"Unsupported lang: {s}")


def _make_run_id(person_id: str) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{person_id}__{ts}__{uuid.uuid4().hex[:8]}"


def _get_required(cfg: Dict[str, Any], key: str) -> Any:
    if key not in cfg:
        raise KeyError(f"Missing required config key: {key}")
    return cfg[key]


async def run_build(cfg: Dict[str, Any]) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    env_cfg = _get_required(cfg, "env")
    dotenv_path = env_cfg.get("dotenv_path", ".env")
    load_dotenv_required(dotenv_path)

    require_env_many(cfg.get("required_env", []))

    neo_cfg = _get_required(cfg, "neo4j")
    neo4j_conn = Neo4jConnection(
        uri=require_env(_get_required(neo_cfg, "uri_env")),
        user=neo_cfg.get("user", "neo4j"),
        password=require_env(_get_required(neo_cfg, "password_env")),
    )
    if neo_cfg.get("create_constraints", True):
        neo4j_conn.create_constraints()

    run_cfg = _get_required(cfg, "run")
    person_cfg = _get_required(cfg, "person")
    person_id = _get_required(person_cfg, "person_id")
    run_id = _make_run_id(person_id)

    token_tracker = TokenTracker(run_id=run_id)
    lang = _lang_from_str(run_cfg.get("lang", "zh"))

    gen_cfg = _get_required(cfg, "generation")

    min_m = int(_get_required(gen_cfg, "min_new_medias_per_interval"))
    max_m = int(_get_required(gen_cfg, "max_new_medias_per_interval"))
    if min_m > max_m:
        raise ValueError(
            f"generation.min_new_medias_per_interval ({min_m}) "
            f"> generation.max_new_medias_per_interval ({max_m})"
        )

    ctx_config = {
        **gen_cfg,
        "person_id": person_id,
        "display_name": person_cfg.get("display_name"),
    }

    ctx = GenContext(token_tracker, lang=lang, run_id=run_id, config=ctx_config)

    llm_cfg = _get_required(cfg, "llm")
    base_url = llm_cfg.get("base_url")
    api_key = require_env(_get_required(llm_cfg, "api_key_env"))

    llm_data = LLM(
        model=_get_required(_get_required(llm_cfg, "build_data"), "model"),
        api_key=api_key,
        base_url=base_url,
    )
    llm_qa = LLM(
        model=_get_required(_get_required(llm_cfg, "build_qa"), "model"),
        api_key=api_key,
        base_url=base_url,
    )

    pipeline_data = BenchmarkPipeline(ctx, llm_data, neo4j_conn)
    pipeline_qa = BenchmarkPipeline(ctx, llm_qa, neo4j_conn)

    bf = _get_required(_get_required(person_cfg, "big_five"), None) if False else person_cfg["big_five"]
    big_five = BigFiveTraits(
        openness=float(bf["openness"]),
        conscientiousness=float(bf["conscientiousness"]),
        extroversion=float(bf["extroversion"]),
        agreeableness=float(bf["agreeableness"]),
        neuroticism=float(bf["neuroticism"]),
    )

    person, relations, life_arcs = await pipeline_data.run_event_media(big_five=big_five)

    token_dir = Path(run_cfg.get("token_save_dir", "data/runs"))
    await token_tracker.save(token_dir)

    benchmark = await pipeline_qa.run_qa(person, relations, life_arcs)
    print(benchmark.to_summary_str())

    await token_tracker.save(token_dir)
    print(token_tracker.summary_by_prompt())


async def run_qa_only(cfg: Dict[str, Any], person_id: str) -> None:
    """
    Only build QA from existing Neo4j data.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    dotenv_path = cfg.get("env", {}).get("dotenv_path", ".env")
    load_dotenv_required(dotenv_path)
    require_env_many(cfg.get("required_env", []))

    neo_cfg = cfg["neo4j"]
    neo4j_conn = Neo4jConnection(
        uri=require_env(neo_cfg["uri_env"]),
        user=neo_cfg.get("user", "neo4j"),
        password=require_env(neo_cfg["password_env"]),
    )

    person_repo = PersonRepository(neo4j_conn)
    relation_repo = SocialRelationRepository(neo4j_conn)
    arcs_repo = LifeArcRepository(neo4j_conn)

    person = person_repo.get(person_id)
    if person is None:
        raise ValueError(f"Person not found in Neo4j: person_id={person_id}")

    relations = relation_repo.get_relations_for_person(person_id)
    life_anchors = arcs_repo.get_arcs_for_person(person_id)

    run_cfg = cfg.get("run", {})
    gen_cfg = cfg.get("generation", {})
    run_id = _make_run_id(f"qa_only__{person_id}")

    token_tracker = TokenTracker(run_id=run_id)
    lang = _lang_from_str(run_cfg.get("lang", "zh"))

    ctx_config = {**gen_cfg, "person_id": person_id, "display_name": getattr(person, "name", None)}
    ctx = GenContext(token_tracker, lang=lang, run_id=run_id, config=ctx_config)

    llm_cfg = cfg["llm"]
    base_url = llm_cfg.get("base_url")
    api_key = require_env(llm_cfg["api_key_env"])

    llm_qa = LLM(
        model=llm_cfg["build_qa"]["model"],
        api_key=api_key,
        base_url=base_url,
    )

    pipeline_qa = BenchmarkPipeline(ctx, llm_qa, neo4j_conn)

    benchmark = await pipeline_qa.run_qa(person, relations, life_anchors)
    print(benchmark.to_summary_str())

    token_dir = Path(run_cfg.get("token_save_dir", "outputs/tokens"))
    await token_tracker.save(token_dir)
    print(token_tracker.summary_by_prompt())


async def run_trace_data_only(cfg: Dict[str, Any]) -> tuple[Any, Any, Any, str]:
    """
    Only generate and persist trace data (events + medias) into Neo4j.
    Does NOT build QA / benchmark.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    env_cfg = _get_required(cfg, "env")
    dotenv_path = env_cfg.get("dotenv_path", ".env")
    load_dotenv_required(dotenv_path)
    require_env_many(cfg.get("required_env", []))

    neo_cfg = _get_required(cfg, "neo4j")
    neo4j_conn = Neo4jConnection(
        uri=require_env(_get_required(neo_cfg, "uri_env")),
        user=neo_cfg.get("user", "neo4j"),
        password=require_env(_get_required(neo_cfg, "password_env")),
    )
    if neo_cfg.get("create_constraints", True):
        neo4j_conn.create_constraints()

    run_cfg = _get_required(cfg, "run")
    person_cfg = _get_required(cfg, "person")
    person_id = _get_required(person_cfg, "person_id")
    run_id = _make_run_id(f"trace_only__{person_id}")

    token_tracker = TokenTracker(run_id=run_id)
    lang = _lang_from_str(run_cfg.get("lang", "zh"))

    gen_cfg = _get_required(cfg, "generation")
    min_m = int(_get_required(gen_cfg, "min_new_medias_per_interval"))
    max_m = int(_get_required(gen_cfg, "max_new_medias_per_interval"))
    if min_m > max_m:
        raise ValueError(
            f"generation.min_new_medias_per_interval ({min_m}) "
            f"> generation.max_new_medias_per_interval ({max_m})"
        )

    ctx_config = {
        **gen_cfg,
        "person_id": person_id,
        "display_name": person_cfg.get("display_name"),
    }
    ctx = GenContext(token_tracker, lang=lang, run_id=run_id, config=ctx_config)

    llm_cfg = _get_required(cfg, "llm")
    base_url = llm_cfg.get("base_url")
    api_key = require_env(_get_required(llm_cfg, "api_key_env"))

    llm_data = LLM(
        model=_get_required(_get_required(llm_cfg, "build_data"), "model"),
        api_key=api_key,
        base_url=base_url,
    )

    pipeline_data = BenchmarkPipeline(ctx, llm_data, neo4j_conn)

    bf = person_cfg["big_five"]
    big_five = BigFiveTraits(
        openness=float(bf["openness"]),
        conscientiousness=float(bf["conscientiousness"]),
        extroversion=float(bf["extroversion"]),
        agreeableness=float(bf["agreeableness"]),
        neuroticism=float(bf["neuroticism"]),
    )

    person, relations, life_arcs = await pipeline_data.run_event_media(big_five=big_five)

    token_dir = Path(run_cfg.get("token_save_dir", "data/runs"))
    await token_tracker.save(token_dir)
    logger.info("Trace data generation done. Tokens saved to %s", token_dir)

    return person, relations, life_arcs, run_id


def run_trace_data_only_sync(cfg: Dict[str, Any]) -> tuple[Any, Any, Any, str]:
    return asyncio.run(run_trace_data_only(cfg))


def run_qa_only_sync(cfg: Dict[str, Any], person_id: str) -> None:
    asyncio.run(run_qa_only(cfg, person_id))


def run_build_sync(cfg: Dict[str, Any]) -> None:
    asyncio.run(run_build(cfg))
