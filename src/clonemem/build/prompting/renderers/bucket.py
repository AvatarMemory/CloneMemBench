from clonemem.build.prompting import render_template
from clonemem.build.core.utils.i18n import Lang
from clonemem.build.core.models import ArcTrajectoryBucket, BucketItem
from typing import List


def render_trajectory_bucket(bucket: ArcTrajectoryBucket, lang: Lang | str) -> str:
    return render_template(
        filename=f"bucket_{lang.value}.jinja",
        lang=lang,
        bucket=bucket
    )


def render_bucket_items(bucket_items: List[BucketItem], lang: Lang | str) -> str:
    return render_template(
        filename=f"bucket_items_{lang.value}.jinja",
        lang=lang,
        items=bucket_items
    )
