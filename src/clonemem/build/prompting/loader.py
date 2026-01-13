from typing import Any
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from clonemem.build.core.utils.i18n import Lang, normalize_lang

BASE_DIR = Path(__file__).parent
INSTRUCTION_DIR = BASE_DIR / "instructions"
TEMPLATE_DIR = BASE_DIR / "templates"

_instruction_env = Environment(
    loader=FileSystemLoader(INSTRUCTION_DIR),
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)

_template_env = Environment(
    loader=FileSystemLoader(TEMPLATE_DIR),
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_instruction(filename: str, *, lang: Lang | str, **ctx: Any) -> str:
    """Render an instruction template from instructions/{lang}/{filename} with ctx."""
    lang = normalize_lang(lang)
    template = _instruction_env.get_template(f"{lang.value}/{filename}")
    return template.render(**ctx)


def render_template(filename: str, *, lang: Lang | str, **ctx: Any) -> str:
    """Render a prompt template from templates/{lang}/{filename} with ctx."""
    lang = normalize_lang(lang)
    template = _template_env.get_template(f"{lang.value}/{filename}")
    return template.render(**ctx)
