import logging
from typing import List, Tuple

from clonemem.common.llm import LLM
from clonemem.build.core.models import BigFiveTraits, SocialRelation, Person
from clonemem.build.core.models import LifeArc
from clonemem.build.core.schemas.qa import Benchmark
from clonemem.build.core.services import Neo4jConnection
from clonemem.build.core.database.repositories import RepoBundle
from clonemem.build.generators import PersonGenerator
from clonemem.build.generators import SocialRelationExtractor
from clonemem.build.generators import QAGenerator
from clonemem.build.context import GenContext
from clonemem.build.workflows import TraceWorkflow


logger = logging.getLogger(__name__)


class BenchmarkPipeline:
    def __init__(self, ctx: GenContext, llm_service: LLM, database_conn: Neo4jConnection):
        self.ctx = ctx
        self.llm_service = llm_service
        self.repo_bundle = RepoBundle(database_conn)
        self.person_generator = PersonGenerator(llm_service, ctx)
        self.social_relation_extractor = SocialRelationExtractor(llm_service, ctx)
        self.trace_workflow = TraceWorkflow(
            llm_service=llm_service,
            ctx=ctx,
            repo_bundle=self.repo_bundle
        )

        self.qa_generator = QAGenerator(
            llm_service=llm_service,
            ctx=ctx,
            repo_bundle=self.repo_bundle
        )

    async def run_event_media(self, big_five: BigFiveTraits) -> Tuple[Person, List[SocialRelation], List[LifeArc]]:
        """ Generate a person, his/her social relations and life events with corresponding media recording them """
        person: Person = await self.person_generator.generate_person(big_five=big_five)

        relations: List[SocialRelation] = await self.social_relation_extractor.extract(person)

        result = await self.trace_workflow.generate_life_events(
            person=person,
            relations=relations,
            generate_detail_events=True
        )

        logger.info(f"\nSuccessfully generate Event-Media Data!")
        logger.info(f"\nGenerated a total of {len(result['major_events'])} major events.")
        logger.info(f"\nGenerated a total of {len(result['event_relations'])} event relations.")
        logger.info(f"\nGenerated a total of {len(result['social_network'])} social relations.")
        logger.info(f"\nGenerated a total of {len(result['phases'])} phases and {len(result['detail_events'])} detail events.")

        return person, relations, result["life_arcs"]

    async def run_qa(self, person: Person, relations: List[SocialRelation], life_arcs: List[LifeArc]) -> Benchmark:
        benchmark = await self.qa_generator.generate_benchmark(person, relations, life_arcs)
        logger.info(f"\nSuccessfully generate Q&A Data!")
        logger.info(f"\nQ&A Data Summary: \n{benchmark.to_summary_str()}")

        return benchmark
