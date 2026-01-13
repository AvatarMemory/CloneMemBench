from datetime import datetime, UTC
from typing import Literal, List
from pydantic import BaseModel, Field
from .base import Neo4jCompatibleModel
import uuid


class BigFiveTraits(BaseModel):
    openness: float = Field(..., ge=0, le=1)
    conscientiousness: float = Field(..., ge=0, le=1)
    extroversion: float = Field(..., ge=0, le=1)
    agreeableness: float = Field(..., ge=0, le=1)
    neuroticism: float = Field(..., ge=0, le=1)


DESCRIPTORS = {
    'O': {
        'very_low': "very low: prefers routines, more conventional",
        'low': "somewhat low: practical, comfort in familiar settings",
        'average': "moderate: balanced between novelty and routine",
        'high': "somewhat high: curious, enjoys new ideas",
        'very_high': "very high: highly curious, imaginative, explores widely"
    },
    'C': {
        'very_low': "very low: spontaneous, flexible, less organized",
        'low': "somewhat low: casual approach, adaptable",
        'average': "moderate: balanced between structure and flexibility",
        'high': "somewhat high: organized, reliable, goal-oriented",
        'very_high': "very high: highly disciplined, meticulous, achievement-focused"
    },
    'E': {
        'very_low': "very low: highly introverted, prefers solitude, reserved",
        'low': "somewhat low: quiet, introspective, selective socializing",
        'average': "moderate: balanced between social and solitary activities",
        'high': "somewhat high: sociable, energetic, outgoing",
        'very_high': "very high: highly extraverted, thrives in social settings"
    },
    'A': {
        'very_low': "very low: competitive, skeptical, direct",
        'low': "somewhat low: independent-minded, questioning",
        'average': "moderate: balanced between cooperation and assertiveness",
        'high': "somewhat high: cooperative, considerate, trusting",
        'very_high': "very high: highly compassionate, altruistic, harmonious"
    },
    'N': {
        'very_low': "very low: highly stable, calm, resilient",
        'low': "somewhat low: generally calm, handles stress well",
        'average': "moderate: balanced emotional responses",
        'high': "somewhat high: sensitive, prone to worry",
        'very_high': "very high: highly sensitive, emotionally reactive"
    }
}


def get_level(score: float) -> str:
    if score < 0.2:
        return 'very_low'
    elif score < 0.4:
        return 'low'
    elif score < 0.6:
        return 'average'
    elif score < 0.8:
        return 'high'
    else:
        return 'very_high'


def score_descriptor(dimension: str, score: float) -> str:
    """
    Get descriptor for a Big Five dimension score.

    Args:
        dimension: One of 'O', 'C', 'E', 'A', 'N'
        score: Score value between 0 and 1

    Returns:
        Descriptor string
    """
    level = get_level(score)
    return DESCRIPTORS[dimension.upper()][level]


def format_big_five(big_five: BigFiveTraits) -> str:
    labels = {
        "openness": score_descriptor("o", big_five.openness),
        "conscientiousness": score_descriptor("c", big_five.conscientiousness),
        "extroversion": score_descriptor("e", big_five.extroversion),
        "agreeableness": score_descriptor("a", big_five.agreeableness),
        "neuroticism": score_descriptor("n", big_five.neuroticism),
    }

    lines = []
    for trait in ["openness", "conscientiousness", "extroversion", "agreeableness", "neuroticism"]:
        if trait in labels:
            lines.append(f"{trait.capitalize()}: {labels[trait]}")

    return "\n".join(lines)


class Person(Neo4jCompatibleModel):
    id: str = Field(default=str(uuid.uuid4()))
    name: str = Field(..., max_length=100)
    age: int = Field(..., ge=0, le=120)
    gender: str = Literal["Male", "Female"]

    big_five_traits: BigFiveTraits = Field(...)
    personality_description: str = Field(...)  # Description of the big-five personality

    family_background: str = Field(...)  # Description of a person's family
    occupation: str = Field(...)
    education: str = Field(...)  # Description of education background

    concerns: List[str] = Field(default_factory=list)  # Main focuses on life
    interests: List[str] = Field(default_factory=list)

    background: str = Field(...)  # Description of this person's background
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def get_big_five_description(self) -> str:
        return format_big_five(self.big_five_traits)

    def to_prompt(self) -> str:
        big_five_desc = format_big_five(self.big_five_traits)
        return (
            f"name: {self.name}\n"
            f"age: {self.age}\n"
            f"gender: {self.gender}\n"
            f"big_five_traits: {big_five_desc}\n"
            f"personality_description: {self.personality_description}\n"
            f"family_background: {self.family_background}\n"
            f"occupation: {self.occupation}\n"
            f"education: {self.education}\n"
            f"concerns: {".".join(self.concerns)}\n"
            f"interests: {".".join(self.interests)}\n"
            f"background: {self.background}\n"
        )
