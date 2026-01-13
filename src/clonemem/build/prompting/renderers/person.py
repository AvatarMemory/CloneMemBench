from clonemem.build.prompting import render_template
from clonemem.build.core.utils.i18n import Lang
from clonemem.build.core.models import Person, SocialRelation
from typing import List


def render_person_profile(person: Person, relations: List[SocialRelation], lang: Lang | str, include_rels: bool = True) -> str:
    return render_template(
        filename=f"person_profile_{lang.value}.jinja",
        lang=lang,
        person=person,
        big_five_desc=person.get_big_five_description(),
        relations=relations,
        past_k=3
    )
