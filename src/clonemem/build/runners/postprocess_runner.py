from typing import Any, Dict, Optional

from clonemem.common.config import load_dotenv_required, require_env, require_env_many
from clonemem.common.llm import LLM
from clonemem.common.path import find_repo_root
from clonemem.build.postprocess import run_postprocessing


def run_postprocess_sync(
        cfg: Dict[str, Any],
        person_id: str,
        person_name: str,
        model: Optional[str] = None,
        validation_model: Optional[str] = None,
) -> None:
    dotenv_path = cfg.get("env", {}).get("dotenv_path", ".env")
    load_dotenv_required(dotenv_path)
    require_env_many(cfg.get("required_env", []))

    root_dir = find_repo_root()
    output_dir = root_dir / "outputs" / f"benchmark_final_person_id={person_id}"
    if not output_dir.exists():
        output_dir.mkdir()

    DEFAULT = {
        "person_name": person_name,
        "person_id": person_id,
        "output_dir": str(output_dir),

        "model": model or "google/gemini-3-flash-preview",
        "validation_model": validation_model or "openai/gpt-4o-mini",

        "run_llm_verification": True,
        "generate_mcq": True,
        "validate_mcq": True,
        "filter_easy_mcq": False,
        "translate": True,
    }

    llm_cfg = cfg.get("llm", {})
    base_url = llm_cfg.get("base_url", "https://openrouter.ai/api/v1")
    api_key = require_env(llm_cfg.get("api_key_env", "OPEN_ROUTER_API_KEY"))

    llm_main = LLM(model=DEFAULT["model"], api_key=api_key, base_url=base_url)
    llm_val = LLM(model=DEFAULT["validation_model"], api_key=api_key, base_url=base_url)

    run_postprocessing(
        config=DEFAULT,
        base_llm=llm_main,
        validation_llm=llm_val
    )
