from dataclasses import dataclass, field
from typing import Dict, Any
from clonemem.common.llm import TokenTracker
from clonemem.build.core.utils.i18n import Lang


@dataclass
class GenContext:
    tracker: TokenTracker
    lang: Lang
    run_id: str = ""
    config: Dict[str, Any] = field(default_factory=dict)

