import asyncio
from pathlib import Path

import httpx
from sqlalchemy import func, select

from app.config import Settings
from app.db import session_scope
from app.main import create_app
from app.models import ClaimGroup, ProfileAnomaly
from app.services.company_research import _sanitize_research_result


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'trust.db'}",
        uploads_dir=str(tmp_path / "uploads"),
        benchmark_reports_dir=str(tmp_path / "reports"),
        enable_llm_extractor=False,
        enable_embedding_retrieval=False,
        enable_resume_ner=False,
        enable_resume_gpt_formatter=False,
        enable_job_applier=False,
    )


async def _register_profile(client: httpx.AsyncClient) -> str:
    response = await client.post(
        "/auth/register",
        json={
            "full_name": "Safety Reviewer",
            "email": "reviewer@example.com",
            "password": "safe-password-123",
        },
    )
    assert response.status_code == 200
    response = await client.post("/profiles", json={"name": "Reviewed Profile"})
    assert response.status_code == 200
    return response.json()["id"]


def test_pending_extraction_cannot_generate_resume_until_reviewed(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = create_app(_settings(tmp_path))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            profile_id = await _register_profile(client)
            resume = """
            Safety Reviewer
            Backend Engineer | Bengaluru, India
            reviewer@example.com

            SKILLS
            Python, FastAPI, PostgreSQL

            WORK EXPERIENCE
            Backend Engineer | Example Systems | Jan 2022 - Present
            Built Python APIs used by internal operations teams.
            """
            upload = await client.post(
                "/documents/upload",
                data={"profile_id": profile_id, "parser_backend": "auto"},
                files={"file": ("resume.txt", resume, "text/plain")},
            )
            assert upload.status_code == 200
            assert upload.json()["auto_approved_claims"] == 0

            generic_claims = await client.get(f"/profile/claims?profile_id={profile_id}")
            assert generic_claims.status_code == 200
            assert generic_claims.json() == []

            review = await client.get(f"/profile/studio/review?profile_id={profile_id}")
            assert review.status_code == 200
            review_payload = review.json()
            claims = [claim for section in review_payload["sections"] for claim in section["claims"]]
            assert claims
            assert all(claim["status"] == "pending" for claim in claims)
            grounded_claims = [claim for claim in claims if claim["source_text"]]
            assert grounded_claims
            normalized_resume = " ".join(resume.split()).lower()
            assert all(" ".join(claim["source_text"].split()).lower() in normalized_resume for claim in grounded_claims)
            assert all(claim["source_page"] is None for claim in claims)

            with session_scope() as session:
                assert session.scalar(select(func.count(ClaimGroup.id))) == 0
                assert session.scalar(select(func.count(ProfileAnomaly.id))) == 0
            repeated_review = await client.get(f"/profile/studio/review?profile_id={profile_id}")
            assert repeated_review.status_code == 200
            with session_scope() as session:
                assert session.scalar(select(func.count(ClaimGroup.id))) == 0
                assert session.scalar(select(func.count(ProfileAnomaly.id))) == 0

            blocked = await client.post(f"/resume/generate?profile_id={profile_id}")
            assert blocked.status_code == 409
            before = await client.get(f"/resume/content?profile_id={profile_id}")
            assert before.json() == {"resume": "", "cv": ""}

            accepted = await client.patch(
                f"/profile/studio/claims/{claims[0]['id']}?profile_id={profile_id}",
                json={"status": "accepted"},
            )
            assert accepted.status_code == 200
            saved = await client.post(f"/profile/studio/save?profile_id={profile_id}")
            assert saved.status_code == 200
            assert saved.json()["profile_mode"] == "canonical"

            generated = await client.post(f"/resume/generate?profile_id={profile_id}")
            assert generated.status_code == 200
            assert generated.json()["resume"].strip()

    asyncio.run(scenario())


def test_security_headers_and_profile_route_are_origin_enforced(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = create_app(_settings(tmp_path))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/profile")
            assert response.status_code == 200
            assert response.headers["x-frame-options"] == "DENY"
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.headers["cache-control"] == "no-store"
            csp = response.headers["content-security-policy"]
            assert "frame-ancestors 'none'" in csp
            script_policy = next(item for item in csp.split("; ") if item.startswith("script-src"))
            assert "'unsafe-inline'" not in script_policy

            asset = await client.get("/assets/profile.js")
            assert asset.status_code == 200
            assert asset.headers["cache-control"].startswith("public")

    asyncio.run(scenario())


def test_research_result_requires_citations_and_rejects_unsafe_urls() -> None:
    result = _sanitize_research_result(
        {
            "company": {
                "full_name": "<img src=x onerror=alert(1)>",
                "is_real": True,
                "is_reliable": True,
                "website": "javascript:alert(1)",
            },
            "job": {"is_verified": True, "job_urls": ["file:///etc/passwd", "https://jobs.example.test/1"]},
            "salary": {"low": 300, "mid": 200, "high": 100, "currency": "usd"},
            "sources": ["javascript:alert(1)"],
        },
        model="search-model",
    )

    assert result["company"]["is_real"] is False
    assert result["company"]["is_reliable"] is False
    assert result["company"]["website"] == ""
    assert result["job"]["is_verified"] is False
    assert result["job"]["job_urls"] == ["https://jobs.example.test/1"]
    assert result["salary"]["low"] is None
    assert result["sources"] == []
