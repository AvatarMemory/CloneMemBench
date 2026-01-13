from clonemem.build.prompting import render_template
from clonemem.build.core.utils.i18n import Lang
from clonemem.build.core.models import EvidenceUnit
from typing import List


def render_evidences(evidences: List[EvidenceUnit], lang: Lang | str) -> str:
    return render_template(
        filename=f"evidences_{lang.value}.jinja",
        lang=lang,
        evidences=evidences
    )
