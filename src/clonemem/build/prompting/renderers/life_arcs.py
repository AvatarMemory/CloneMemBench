from clonemem.build.prompting import render_template
from clonemem.build.core.utils.i18n import Lang
from clonemem.build.core.models import LifeArc, ActiveArcSnapshot
from typing import List


def render_life_arcs(life_arcs: List[LifeArc], lang: Lang | str) -> str:
    return render_template(
        filename=f"life_arcs_{lang.value}.jinja",
        lang=lang,
        life_arcs=life_arcs
    )


def render_active_arcs(active_arcs: List[ActiveArcSnapshot], lang: Lang | str) -> str:
    return render_template(
        filename=f"active_arcs_{lang.value}.jinja",
        lang=lang,
        active_arcs=active_arcs
    )
