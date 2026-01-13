from enum import Enum


class Lang(str, Enum):
    ZH = "zh"
    EN = "en"


def normalize_lang(lang: "Lang | str") -> Lang:
    return lang if isinstance(lang, Lang) else Lang(lang)
