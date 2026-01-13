from .detail_event_repo import DetailEventRepository
from .person_repo import PersonRepository
from .event_relation_repo import EventRelationRepository
from .major_event_repo import MajorEventRepository
from .phase_repo import PhaseRepository
from .social_relation_repo import SocialRelationRepository
from .media_repo import MediaRepository
from .evidence_repo import EvidenceUnitRepository
from .life_arc_repo import LifeArcRepository
from clonemem.build.core.services.neo4j_connection import Neo4jConnection


class RepoBundle:
    def __init__(self, conn: Neo4jConnection):
        self.detail_event = DetailEventRepository(conn)
        self.person = PersonRepository(conn)
        self.event_relation = EventRelationRepository(conn)
        self.major_event = MajorEventRepository(conn)
        self.phase = PhaseRepository(conn)
        self.social_relation = SocialRelationRepository(conn)
        self.media = MediaRepository(conn)
        self.evidence_unit = EvidenceUnitRepository(conn)
        self.life_arc = LifeArcRepository(conn)
