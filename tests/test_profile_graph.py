import datetime as dt
import json
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.db import Base
from app.models import (
    Claim,
    Document,
    Profile,
    ProfileClaim,
    ProfileGraphEdge,
    ProfileGraphNode,
    User,
)
from app.services.profile_graph import repair_all_profile_graphs, sync_profile_graph


def _session_factory(tmp_path: Path) -> sessionmaker[Session]:
    engine = create_engine(f"sqlite:///{tmp_path / 'profile-graph.db'}", future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def _seed_two_profiles(factory: sessionmaker[Session]) -> tuple[str, str]:
    created_at = dt.datetime(2025, 1, 1, tzinfo=dt.UTC)
    with factory() as session:
        user_a = User(
            id="user-a",
            full_name="User A",
            email="user-a@example.com",
            password_hash="hash",
        )
        user_b = User(
            id="user-b",
            full_name="User B",
            email="user-b@example.com",
            password_hash="hash",
        )
        profile_a = Profile(id="profile-a", user_id=user_a.id, name="Profile A", profile_data={})
        profile_b = Profile(id="profile-b", user_id=user_b.id, name="Profile B", profile_data={})
        session.add_all([user_a, user_b, profile_a, profile_b])
        session.flush()

        document_a = Document(
            id="document-a",
            profile_id=profile_a.id,
            filename="a.txt",
            storage_path="/tmp/a.txt",
            source_type="upload",
            mime_type="text/plain",
            checksum="checksum-a",
            extracted_text="Profile A evidence",
            parse_metadata={},
        )
        document_b = Document(
            id="document-b",
            profile_id=profile_b.id,
            filename="b.txt",
            storage_path="/tmp/b.txt",
            source_type="upload",
            mime_type="text/plain",
            checksum="checksum-b",
            extracted_text="Profile B evidence",
            parse_metadata={},
        )
        session.add_all([document_a, document_b])
        session.flush()

        claim_a = Claim(
            id="claim-a",
            document_id=document_a.id,
            text="Built Python and FastAPI services for 20 teams.",
            normalized_text="built python and fastapi services for 20 teams",
            category="work_experience",
            skills=["Python", "FastAPI"],
            confidence=0.95,
            status="approved",
            support_chunk_ids=[],
            created_at=created_at,
        )
        claim_b = Claim(
            id="claim-b",
            document_id=document_b.id,
            text="Built Java and Spring services for 10 teams.",
            normalized_text="built java and spring services for 10 teams",
            category="project",
            skills=["Java", "Spring"],
            confidence=0.94,
            status="approved",
            support_chunk_ids=[],
            created_at=created_at,
        )
        session.add_all([claim_a, claim_b])
        session.flush()

        session.add_all(
            [
                ProfileClaim(
                    id="profile-claim-a",
                    claim_id=claim_a.id,
                    document_id=document_a.id,
                    text=claim_a.text,
                    category=claim_a.category,
                    skills=claim_a.skills,
                    confidence=claim_a.confidence,
                    evidence={"document_filename": document_a.filename},
                    created_at=created_at,
                ),
                ProfileClaim(
                    id="profile-claim-b",
                    claim_id=claim_b.id,
                    document_id=document_b.id,
                    text=claim_b.text,
                    category=claim_b.category,
                    skills=claim_b.skills,
                    confidence=claim_b.confidence,
                    evidence={"document_filename": document_b.filename},
                    created_at=created_at,
                ),
            ]
        )
        session.commit()
    return "profile-a", "profile-b"


def _graph_snapshot(session: Session, profile_id: str) -> tuple[tuple, tuple]:
    nodes = list(
        session.scalars(
            select(ProfileGraphNode)
            .where(ProfileGraphNode.profile_id == profile_id)
            .order_by(ProfileGraphNode.node_key.asc())
        ).all()
    )
    edges = list(
        session.scalars(
            select(ProfileGraphEdge)
            .where(ProfileGraphEdge.profile_id == profile_id)
            .order_by(
                ProfileGraphEdge.source_node_id.asc(),
                ProfileGraphEdge.target_node_id.asc(),
                ProfileGraphEdge.relation_type.asc(),
                ProfileGraphEdge.id.asc(),
            )
        ).all()
    )
    return (
        tuple(
            (
                node.id,
                node.node_key,
                node.node_type,
                node.label,
                node.weight,
                json.dumps(node.node_metadata, sort_keys=True),
            )
            for node in nodes
        ),
        tuple(
            (
                edge.id,
                edge.source_node_id,
                edge.target_node_id,
                edge.relation_type,
                edge.weight,
                json.dumps(edge.edge_metadata, sort_keys=True),
            )
            for edge in edges
        ),
    )


def test_scoped_sync_never_rebuilds_another_profiles_graph(tmp_path: Path) -> None:
    factory = _session_factory(tmp_path)
    profile_a_id, profile_b_id = _seed_two_profiles(factory)

    with factory() as session:
        sync_profile_graph(session, profile_id=profile_a_id)
        sync_profile_graph(session, profile_id=profile_b_id)
        session.commit()
        profile_b_before = _graph_snapshot(session, profile_b_id)

        profile_claim_a = session.get(ProfileClaim, "profile-claim-a")
        assert profile_claim_a is not None
        profile_claim_a.text = "Built React applications for 30 teams."
        profile_claim_a.category = "project"
        profile_claim_a.skills = ["React"]

        sync_profile_graph(session, profile_id=profile_a_id)
        session.commit()

        assert _graph_snapshot(session, profile_b_id) == profile_b_before
        profile_a_node_keys = {
            node.node_key
            for node in session.scalars(
                select(ProfileGraphNode).where(ProfileGraphNode.profile_id == profile_a_id)
            ).all()
        }
        assert f"profile:{profile_a_id}:skill:react" in profile_a_node_keys
        assert f"profile:{profile_a_id}:skill:python" not in profile_a_node_keys
        profile_a_node_ids = {
            node.id
            for node in session.scalars(
                select(ProfileGraphNode).where(ProfileGraphNode.profile_id == profile_a_id)
            ).all()
        }
        for edge in session.scalars(
            select(ProfileGraphEdge).where(ProfileGraphEdge.profile_id == profile_a_id)
        ).all():
            assert edge.source_node_id in profile_a_node_ids
            assert edge.target_node_id in profile_a_node_ids


def test_scoped_sync_is_idempotent_and_keeps_graph_ids_stable(tmp_path: Path) -> None:
    factory = _session_factory(tmp_path)
    profile_a_id, _profile_b_id = _seed_two_profiles(factory)

    with factory() as session:
        first_counts = sync_profile_graph(session, profile_id=profile_a_id)
        session.commit()
        first_snapshot = _graph_snapshot(session, profile_a_id)

        second_counts = sync_profile_graph(session, profile_id=profile_a_id)
        session.commit()
        second_snapshot = _graph_snapshot(session, profile_a_id)

        assert second_counts == first_counts
        assert second_snapshot == first_snapshot
        edge_semantics = {
            (source_node_id, target_node_id, relation_type)
            for (
                _edge_id,
                source_node_id,
                target_node_id,
                relation_type,
                _weight,
                _metadata,
            ) in second_snapshot[1]
        }
        assert len(edge_semantics) == len(second_snapshot[1])


def test_scoped_sync_clears_only_an_empty_target_profile(tmp_path: Path) -> None:
    factory = _session_factory(tmp_path)
    profile_a_id, profile_b_id = _seed_two_profiles(factory)

    with factory() as session:
        sync_profile_graph(session, profile_id=profile_a_id)
        sync_profile_graph(session, profile_id=profile_b_id)
        session.commit()
        profile_b_before = _graph_snapshot(session, profile_b_id)

        profile_claim_a = session.get(ProfileClaim, "profile-claim-a")
        assert profile_claim_a is not None
        session.delete(profile_claim_a)

        assert sync_profile_graph(session, profile_id=profile_a_id) == (0, 0)
        session.commit()

        assert _graph_snapshot(session, profile_a_id) == ((), ())
        assert _graph_snapshot(session, profile_b_id) == profile_b_before


def test_scoped_sync_does_not_commit_the_callers_transaction(tmp_path: Path) -> None:
    factory = _session_factory(tmp_path)
    profile_a_id, _profile_b_id = _seed_two_profiles(factory)

    with factory() as session:
        sync_profile_graph(session, profile_id=profile_a_id)
        session.commit()
        committed_snapshot = _graph_snapshot(session, profile_a_id)

        profile_claim_a = session.get(ProfileClaim, "profile-claim-a")
        assert profile_claim_a is not None
        profile_claim_a.text = "A graph change that must be rolled back."
        profile_claim_a.skills = ["Rust"]
        sync_profile_graph(session, profile_id=profile_a_id)
        assert _graph_snapshot(session, profile_a_id) != committed_snapshot
        session.rollback()

    with factory() as verification_session:
        assert _graph_snapshot(verification_session, profile_a_id) == committed_snapshot


def test_explicit_global_repair_reconciles_all_scopes_and_removes_orphans(tmp_path: Path) -> None:
    factory = _session_factory(tmp_path)
    profile_a_id, profile_b_id = _seed_two_profiles(factory)

    with factory() as session:
        session.add_all(
            [
                ProfileGraphNode(
                    id="stale-profile-b-node",
                    profile_id=profile_b_id,
                    node_key=f"profile:{profile_b_id}:stale",
                    node_type="stale",
                    label="Stale",
                    weight=1.0,
                    node_metadata={"profile_id": profile_b_id},
                ),
                ProfileGraphNode(
                    id="orphan-node",
                    profile_id="orphan-profile",
                    node_key="profile:orphan-profile:stale",
                    node_type="stale",
                    label="Orphan",
                    weight=1.0,
                    node_metadata={"profile_id": "orphan-profile"},
                ),
            ]
        )
        session.commit()

        expected_counts = repair_all_profile_graphs(session)
        session.commit()

        actual_counts = (
            sum(
                len(_graph_snapshot(session, profile_id)[0])
                for profile_id in (profile_a_id, profile_b_id)
            ),
            sum(
                len(_graph_snapshot(session, profile_id)[1])
                for profile_id in (profile_a_id, profile_b_id)
            ),
        )
        assert expected_counts == actual_counts
        assert _graph_snapshot(session, profile_a_id)[0]
        assert _graph_snapshot(session, profile_b_id)[0]
        assert session.scalar(
            select(ProfileGraphNode.id).where(ProfileGraphNode.profile_id == "orphan-profile")
        ) is None
        assert session.scalar(
            select(ProfileGraphNode.id).where(ProfileGraphNode.id == "stale-profile-b-node")
        ) is None
