from clonemem.build.prompting import render_template
from clonemem.build.core.utils.i18n import Lang
from clonemem.build.core.models import StateSnapshot


def render_state_snapshot(state: StateSnapshot, lang: Lang | str) -> str:
    return render_template(
        filename=f"state_snapshot_{lang.value}.jinja",
        lang=lang,
        snapshot=state
    )
