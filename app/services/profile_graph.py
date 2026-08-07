from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Document, Profile, ProfileClaim, ProfileGraphEdge, ProfileGraphNode
from app.services.claim_utils import extract_claim_entities


NodeSpec = dict[str, Any]
EdgeKey = tuple[str, str, str]
EdgeSpec = dict[str, Any]


def _build_graph_specs(
    approved_claim_rows: list[tuple[ProfileClaim, Document]],
    *,
    profile_id: str,
) -> tuple[dict[str, NodeSpec], dict[EdgeKey, EdgeSpec]]:
    node_specs: dict[str, NodeSpec] = {}
    edge_specs: dict[EdgeKey, EdgeSpec] = {}

    def ensure_node(node_key: str, node_type: str, label: str, metadata: dict | None = None) -> None:
        current = node_specs.get(node_key)
        if current is None:
            node_specs[node_key] = {
                "node_key": node_key,
                "node_type": node_type,
                "label": label,
                "weight": 1.0,
                "node_metadata": metadata or {},
            }
        else:
            current["weight"] += 1.0

    def add_edge(
        source_key: str,
        target_key: str,
        relation_type: str,
        metadata: dict | None = None,
    ) -> None:
        edge_key = (source_key, target_key, relation_type)
        current = edge_specs.get(edge_key)
        if current is None:
            edge_specs[edge_key] = {
                "source_key": source_key,
                "target_key": target_key,
                "relation_type": relation_type,
                "weight": 1.0,
                "edge_metadata": metadata or {},
            }
        else:
            current["weight"] += 1.0

    for claim, document in approved_claim_rows:
        claim_key = f"profile:{profile_id}:claim:{claim.claim_id}"
        category_key = f"profile:{profile_id}:category:{claim.category}"
        document_name = (claim.evidence or {}).get("document_filename") or claim.document_id
        document_key = f"profile:{profile_id}:document:{claim.document_id}"

        ensure_node(
            claim_key,
            "claim",
            claim.text,
            {"claim_id": claim.claim_id, "profile_id": profile_id},
        )
        ensure_node(
            category_key,
            "category",
            claim.category.replace("_", " "),
            {"profile_id": profile_id},
        )
        ensure_node(
            document_key,
            "document",
            document_name,
            {"document_id": claim.document_id, "profile_id": profile_id},
        )
        add_edge(claim_key, category_key, "classified_as", {"profile_id": profile_id})
        add_edge(claim_key, document_key, "supported_by", {"profile_id": profile_id})

        entities = extract_claim_entities(claim.text, claim.skills, claim.category)
        entity_keys: list[str] = []
        for entity in entities:
            entity_key = f"profile:{profile_id}:{entity['type']}:{entity['normalized']}"
            ensure_node(entity_key, entity["type"], entity["name"], {"profile_id": profile_id})
            add_edge(claim_key, entity_key, f"mentions_{entity['type']}", {"profile_id": profile_id})
            entity_keys.append(entity_key)

        skill_keys = [key for key in entity_keys if ":skill:" in key]
        for index, source_key in enumerate(skill_keys):
            for target_key in skill_keys[index + 1 :]:
                ordered = tuple(sorted((source_key, target_key)))
                add_edge(ordered[0], ordered[1], "co_occurs", {"profile_id": profile_id})

    return node_specs, edge_specs


def _lock_profile_for_sync(session: Session, profile_id: str) -> None:
    """Serialize graph reconciliation for one profile on databases with row locks."""
    with session.no_autoflush:
        session.scalar(
            select(Profile.id)
            .where(Profile.id == profile_id)
            .with_for_update()
        )


def sync_profile_graph(session: Session, *, profile_id: str) -> tuple[int, int]:
    """Reconcile one profile's graph without reading or mutating another profile.

    Existing rows are updated in place where possible. Besides reducing write load,
    this keeps node and edge IDs stable across repeated rebuilds. A profile-row lock
    serializes same-profile rebuilds on databases that support ``FOR UPDATE``.
    """
    if not profile_id:
        raise ValueError("profile_id is required for a scoped graph sync")

    _lock_profile_for_sync(session, profile_id)
    session.flush()

    approved_claim_rows = list(
        session.execute(
            select(ProfileClaim, Document)
            .join(Document, ProfileClaim.document_id == Document.id)
            .where(Document.profile_id == profile_id)
            .order_by(ProfileClaim.created_at.asc(), ProfileClaim.id.asc())
        ).all()
    )
    node_specs, edge_specs = _build_graph_specs(
        approved_claim_rows,
        profile_id=profile_id,
    )

    existing_nodes = list(
        session.scalars(
            select(ProfileGraphNode)
            .where(ProfileGraphNode.profile_id == profile_id)
            .order_by(ProfileGraphNode.node_key.asc(), ProfileGraphNode.id.asc())
        ).all()
    )
    nodes_by_key = {node.node_key: node for node in existing_nodes}
    node_keys_by_id = {node.id: node.node_key for node in existing_nodes}

    existing_edges = list(
        session.scalars(
            select(ProfileGraphEdge)
            .where(ProfileGraphEdge.profile_id == profile_id)
            .order_by(ProfileGraphEdge.id.asc())
        ).all()
    )
    edges_by_key: dict[EdgeKey, ProfileGraphEdge] = {}
    for edge in existing_edges:
        source_key = node_keys_by_id.get(edge.source_node_id)
        target_key = node_keys_by_id.get(edge.target_node_id)
        edge_key = (source_key, target_key, edge.relation_type) if source_key and target_key else None
        if edge_key is None or edge_key not in edge_specs or edge_key in edges_by_key:
            session.delete(edge)
            continue
        edges_by_key[edge_key] = edge

    # Remove obsolete edges before their nodes so foreign-key enforcement remains safe.
    session.flush()

    for node_key, node in list(nodes_by_key.items()):
        spec = node_specs.get(node_key)
        if spec is None:
            session.delete(node)
            nodes_by_key.pop(node_key)
            continue
        node.node_type = spec["node_type"]
        node.label = spec["label"]
        node.weight = spec["weight"]
        node.node_metadata = spec["node_metadata"]

    for node_key in sorted(node_specs):
        if node_key in nodes_by_key:
            continue
        spec = node_specs[node_key]
        node = ProfileGraphNode(
            profile_id=profile_id,
            node_key=node_key,
            node_type=spec["node_type"],
            label=spec["label"],
            weight=spec["weight"],
            node_metadata=spec["node_metadata"],
        )
        session.add(node)
        nodes_by_key[node_key] = node

    session.flush()

    for edge_key, edge in edges_by_key.items():
        spec = edge_specs[edge_key]
        edge.weight = spec["weight"]
        edge.edge_metadata = spec["edge_metadata"]

    for edge_key in sorted(edge_specs):
        if edge_key in edges_by_key:
            continue
        spec = edge_specs[edge_key]
        source = nodes_by_key.get(spec["source_key"])
        target = nodes_by_key.get(spec["target_key"])
        if source is None or target is None:
            continue
        session.add(
            ProfileGraphEdge(
                profile_id=profile_id,
                source_node_id=source.id,
                target_node_id=target.id,
                relation_type=spec["relation_type"],
                weight=spec["weight"],
                edge_metadata=spec["edge_metadata"],
            )
        )

    session.flush()
    return len(node_specs), len(edge_specs)


def repair_all_profile_graphs(session: Session) -> tuple[int, int]:
    """Explicitly reconcile every known graph scope for repair/backfill workflows."""
    session.flush()
    profile_ids = set(session.scalars(select(Profile.id)).all())
    profile_ids.update(session.scalars(select(ProfileGraphNode.profile_id).distinct()).all())
    profile_ids.update(session.scalars(select(ProfileGraphEdge.profile_id).distinct()).all())
    profile_ids.update(
        session.scalars(
            select(Document.profile_id)
            .join(ProfileClaim, ProfileClaim.document_id == Document.id)
            .distinct()
        ).all()
    )

    total_nodes = 0
    total_edges = 0
    for profile_id in sorted(item for item in profile_ids if item):
        node_count, edge_count = sync_profile_graph(session, profile_id=profile_id)
        total_nodes += node_count
        total_edges += edge_count
    return total_nodes, total_edges
