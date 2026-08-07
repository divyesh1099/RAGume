from types import SimpleNamespace

from app.config import Settings
from app.services import claim_extractor
from app.services.claim_utils import assess_claim_evidence
from app.services.retrieval import RetrievedChunk, _corpus_fingerprint
from app.services.resume_parser import _gpt_refinement_is_safe


def test_unrelated_or_metric_mismatched_evidence_cannot_score_strong() -> None:
    unrelated = assess_claim_evidence(
        claim_text="Reduced invoice processing time by 40% using Python and OCR.",
        supporting_chunks=[{"text": "Managed a retail store and coordinated weekly employee schedules."}],
        confidence=0.99,
        skills=["Python", "OCR"],
    )
    assert unrelated["score"] <= 30
    assert unrelated["label"] == "weak"
    assert unrelated["overclaim_risk"] == "high"
    assert unrelated["unsupported_metrics"] == ["40%"]

    grounded = assess_claim_evidence(
        claim_text="Reduced invoice processing time by 40% using Python and OCR.",
        supporting_chunks=[
            {"text": "Built a Python OCR workflow that reduced invoice processing time by 40%."}
        ],
        confidence=0.9,
        skills=["Python", "OCR"],
    )
    assert grounded["score"] >= 80
    assert grounded["unsupported_metrics"] == []


def test_llm_claim_without_a_valid_model_selected_citation_is_rejected(monkeypatch) -> None:
    chunk = SimpleNamespace(id="chunk-1", chunk_index=0, text="Built a Python API.")
    document = SimpleNamespace(id="doc-1")
    retrieved = [RetrievedChunk(chunk=chunk, document=document, score=1.0)]
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"claims":[{"text":"Invented unsupported metric 99%",'
                        '"support_chunk_ids":["unknown"],"confidence":1.0}]}'
                    )
                )
            )
        ]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response))
    )
    monkeypatch.setattr(claim_extractor, "client_available", lambda _: True)
    monkeypatch.setattr(claim_extractor, "create_settings_client", lambda _: client)

    result = claim_extractor.llm_claim_extraction(
        retrieved,
        Settings(enable_llm_extractor=True),
        max_claims=8,
    )
    assert result == []


def test_bm25_fingerprint_changes_when_chunk_text_changes() -> None:
    chunk = SimpleNamespace(id="chunk-1", text="original evidence")
    before = _corpus_fingerprint("profile-1", [chunk])
    chunk.text = "replacement evidence"
    after = _corpus_fingerprint("profile-1", [chunk])
    assert before != after


def test_gpt_formatter_cannot_replace_missing_fields_with_invented_complete_data() -> None:
    draft = {
        "identity": {"full_name": "Asha Rao", "emails": [], "phones": []},
        "skills": ["Python"],
        "work_experience": [],
        "education": [],
        "projects": [],
        "certifications": [],
    }
    refined = {
        "identity": {
            "full_name": "Asha Rao",
            "emails": ["asha@example.com"],
            "phones": ["9999999999"],
        },
        "skills": ["Python", "Kubernetes"],
        "work_experience": [{"title": "Principal Engineer", "organization": "Invented Corp"}],
        "education": [{"institution": "Imaginary University", "degree": "PhD"}],
        "projects": [{"name": "Fabricated Platform"}],
        "certifications": [],
    }
    sections = {
        "__header__": [{"text": "Asha Rao"}],
        "skills": [{"text": "Python"}],
    }

    safe, reason = _gpt_refinement_is_safe(
        draft=draft,
        refined=refined,
        section_blocks=sections,
        local_mode="local",
        gpt_mode="gpt",
    )
    assert safe is False
    assert reason is not None
    assert "not grounded" in reason
