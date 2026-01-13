import random
import uuid

import pandas as pd
from pathlib import Path
from typing import Optional, List

from clonemem.build.core.models import Person, BigFiveTraits, score_descriptor
from clonemem.build.core.utils.llm import parse_llm_response
from clonemem.build.prompting import render_instruction
from clonemem.build.context import GenContext
from clonemem.common.llm import Message
from clonemem.common.llm import LLM
from clonemem.common.path import find_repo_root


class PersonGenerator:
    def __init__(self, llm: LLM, ctx: GenContext, big_five_data_path: Optional[str] = None):
        self.llm = llm
        self.ctx = ctx
        self.start_year = self.ctx.config["start_year"]

        if big_five_data_path is None:
            project_root = find_repo_root()
            big_five_data_path = project_root / "data/big_five/big_five_selected_200.csv"

        if Path(big_five_data_path).exists():
            self.big_five_df = pd.read_csv(big_five_data_path)
            print(f"✅ Loaded {len(self.big_five_df)} Big Five profiles")
        else:
            self.big_five_df = None
            print(f"⚠️ Big Five data not found at {big_five_data_path}")

    async def generate_all_persons(self) -> List[Person]:
        """
        Generate persons for all Big Five profiles in the dataset
        """
        if self.big_five_df is None:
            raise ValueError("No Big Five data loaded. Please provide big_five_data_path.")

        persons = []
        total = len(self.big_five_df)
        print(f"Generating {total} persons from Big Five profiles...")
        for idx, row in self.big_five_df.iterrows():
            print(f"[{idx+1}/{total}] Generating person...")
            big_five = BigFiveTraits(
                openness=float(row['O']),
                conscientiousness=float(row['C']),
                extraversion=float(row['E']),
                agreeableness=float(row['A']),
                neuroticism=float(row['N'])
            )

            try:
                person = await self.generate_person(big_five)
                persons.append(person)
                print(f"✅ {person.name}")
            except Exception as e:
                print(f"❌ Failed: {e}")
                continue

        print(f"✅ Successfully generated {len(persons)}/{total} persons")

        return persons

    async def generate_person(self, big_five: BigFiveTraits) -> Person:
        """
        Generate a complete person from Big Five traits
        """
        age = random.randint(22, 65)
        gender = random.choice(['Male', 'Female'])

        prompt = self._build_prompt(big_five=big_five, age=age, gender=gender)
        msg = Message.system_message(prompt)

        # Call LLM
        llm_response, token_usage = await self.llm.ask(messages=[msg.to_dict()], temperature=0.7, response_format={"type": "json_object"})
        await self.ctx.tracker.add(
            model=self.llm.model,
            generator="PersonGenerator",
            prompt_name="person_profile",
            usage=token_usage,
        )
        person_data = parse_llm_response(llm_response)

        # Create Person object
        person_id = self.ctx.config.get("person_id") or str(uuid.uuid4())
        person = Person(
            id=person_id,
            name=person_data["name"],
            age=age,
            gender=gender,
            big_five_traits=big_five,
            personality_description=person_data["personality_description"],
            family_background=person_data["family_background"],
            occupation=person_data["occupation"],
            education=person_data["education"],
            interests=person_data["interests"],
            concerns=person_data["concerns"],
            background=person_data["background"]
        )

        return person

    def _build_prompt(self, big_five: BigFiveTraits, age: int, gender: int) -> str:
        labels = {
            "openness": score_descriptor("o", big_five.openness),
            "conscientiousness": score_descriptor("c", big_five.conscientiousness),
            "extroversion": score_descriptor("e", big_five.extroversion),
            "agreeableness": score_descriptor("a", big_five.agreeableness),
            "neuroticism": score_descriptor("n", big_five.neuroticism),
        }

        prompt = render_instruction(
            filename="person_profile.jinja",
            lang=self.ctx.lang,
            age=age,
            gender=gender,
            big_five=big_five,
            labels=labels,
            start_year=self.start_year
        )

        return prompt
