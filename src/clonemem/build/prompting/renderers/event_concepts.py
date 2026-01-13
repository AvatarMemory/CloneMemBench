from clonemem.build.prompting import render_template
from clonemem.build.core.utils.i18n import Lang
from clonemem.build.core.models import EventConcept
from typing import List


def render_event_concepts(event_concept: List[EventConcept], lang: Lang | str) -> str:
    return render_template(
        filename=f"event_concept_{lang.value}.jinja",
        lang=lang,
        events=event_concept
    )
