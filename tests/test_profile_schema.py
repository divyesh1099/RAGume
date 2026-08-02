from app.models import Profile
from app.services.docling_resume_parser import _group_work_blocks
from app.services.job_applier import build_answer_sheet, build_profile_field_lookup
from app.services.profile_memory import _merge_item_collection, _normalize_overview_data
from app.services.resume_parser import _gpt_refinement_is_safe, _parse_work_experience


def test_profile_schema_keeps_form_filling_fields() -> None:
    normalized = _normalize_overview_data(
        {
            "identity": {
                "full_name": "Divyesh N Vishwakarma",
                "prefix": "Mr.",
                "first_name": "Divyesh",
                "middle_name": "N",
                "last_name": "Vishwakarma",
                "date_of_birth": "01/01/1999",
                "emails": [{"title": "Primary", "email": "divyesh@example.com"}],
                "phones": "+91 9999999999",
            },
            "skills": [{"name": "Python", "details": "Backend and AI services", "proficiency_out_of_10": 9}],
            "addresses": {"country": "India", "state": "Maharashtra", "city": "Mumbai", "zip_code": "400001"},
            "work_experience": {
                "company_name": "Acme",
                "title": "Software Engineer",
                "roles": "Backend",
                "still_working_there": "yes",
                "notice_period": "30 days",
            },
            "projects": {
                "name": "Agentic Form Filler",
                "project_owners": "Self",
                "skills": "LLM",
                "project_site": "https://example.com/form-filler",
            },
            "salary": {
                "currency": "INR",
                "current_salary_fixed": "1000000",
                "variable_amount": "200000",
            },
        }
    )

    assert normalized["identity"]["name"]["first_name"] == "Divyesh"
    assert normalized["identity"]["emails"] == ["divyesh@example.com"]
    assert normalized["skill_details"][0]["proficiency_out_of_10"] == 9.0
    assert normalized["addresses"][0]["state_province"] == "Maharashtra"
    assert normalized["work_experience"][0]["roles"] == ["Backend"]
    assert normalized["work_experience"][0]["is_current"] is True
    assert normalized["projects"][0]["project_owners"] == ["Self"]
    assert normalized["projects"][0]["skills"] == ["LLM"]
    assert normalized["compensation"][0]["fixed_amount"] == 1000000.0


def test_form_filler_lookup_exposes_new_scalar_fields() -> None:
    normalized = _normalize_overview_data(
        {
            "identity": {
                "full_name": "Divyesh N Vishwakarma",
                "first_name": "Divyesh",
                "last_name": "Vishwakarma",
                "date_of_birth": "01/01/1999",
                "emails": ["divyesh@example.com"],
            },
            "addresses": [{"city": "Mumbai", "country": "India", "zip_code": "400001"}],
            "compensation": [{"currency": "INR", "fixed_amount": 1000000, "expected": False}],
        }
    )
    profile = Profile(
        id="profile-schema",
        name="Schema",
        profile_data={"canonical": normalized, "auto": {}, "compiled_views": {}, "manual": {}},
    )

    lookup = build_profile_field_lookup(build_answer_sheet(profile))

    assert lookup["first_name"] == "Divyesh"
    assert lookup["last_name"] == "Vishwakarma"
    assert lookup["date_of_birth"] == "01/01/1999"
    assert lookup["city"] == "Mumbai"
    assert lookup["current_salary_currency"] == "INR"
    assert lookup["current_salary_fixed"] == "1000000.0"


def test_gpt_resume_refinement_rejects_identity_regression() -> None:
    draft = {
        "identity": {
            "full_name": "DIVYESH VISHWAKARMA",
            "emails": ["divyesh1099@gmail.com"],
            "phones": ["+919920192856"],
        },
        "skills": ["Python"],
        "work_experience": [],
        "education": [],
        "projects": [{"name": "FastPDF"}],
        "certifications": [],
    }
    refined = {
        "identity": {"full_name": None, "emails": [], "phones": []},
        "skills": [],
        "work_experience": [],
        "education": [],
        "projects": [],
        "certifications": [],
    }

    safe, reason = _gpt_refinement_is_safe(
        draft=draft,
        refined=refined,
        section_blocks={},
        local_mode="docling_ner_local",
        gpt_mode="docling_ner_gpt",
    )

    assert safe is False
    assert reason is not None
    assert "dropped existing identity fields" in reason


def test_docling_work_blocks_preserve_multiline_title_company_location() -> None:
    raw_lines = [
        {"text": "Machine Learning Developer", "label": "section_header", "is_bold": True},
        {"text": "Pal India Computer Training Pvt. Ltd - Indian Navy", "label": "text", "is_bold": False},
        {"text": "May 2023 - Feb 2024", "label": "text", "is_bold": False},
        {"text": "Mumbai, Maharashtra", "label": "text", "is_bold": False},
        {"text": "Implemented computer vision pipelines with Python and Django for operational workflows.", "label": "list_item", "is_bold": False},
        {"text": "Software Developer", "label": "section_header", "is_bold": True},
        {"text": "Zeus Learning", "label": "text", "is_bold": False},
        {"text": "Jun 2022 - Mar 2023 Lower Parel", "label": "text", "is_bold": False},
        {"text": "Developed and optimized SQL queries for reporting and product workflows.", "label": "list_item", "is_bold": False},
    ]

    blocks = _group_work_blocks(raw_lines)
    entries = _parse_work_experience(blocks, "doc-1", lambda _text: [])

    assert len(blocks) == 2
    assert len(entries) == 2
    assert entries[0]["title"] == "Machine Learning Developer"
    assert entries[0]["organization"] == "Pal India Computer Training Pvt. Ltd - Indian Navy"
    assert entries[0]["location"] == "Mumbai, Maharashtra"
    assert entries[1]["title"] == "Software Developer"
    assert entries[1]["organization"] == "Zeus Learning"
    assert entries[1]["location"] == "Lower Parel"


def test_docling_work_blocks_preserve_company_first_headers() -> None:
    raw_lines = [
        {"text": "Neural IT Pvt. Ltd.", "label": "section_header", "is_bold": True},
        {"text": "Senior Python / ML Engineer", "label": "text", "is_bold": False},
        {"text": "Apr 2024 - May 2026 Navi Mumbai", "label": "text", "is_bold": False},
        {"text": "Built and operated Python/FastAPI services for an LLM healthcare pipeline.", "label": "list_item", "is_bold": True},
        {"text": "Pal India Computer Training Pvt. Ltd.", "label": "section_header", "is_bold": True},
        {"text": "Machine Learning Developer | Client: Indian Navy May 2023 - Feb 2024 Mumbai", "label": "text", "is_bold": False},
        {"text": "Built and compared forecasting models for inventory demand planning.", "label": "list_item", "is_bold": True},
    ]

    blocks = _group_work_blocks(raw_lines)
    entries = _parse_work_experience(blocks, "doc-1", lambda _text: [])

    assert len(blocks) == 2
    assert len(entries) == 2
    assert entries[0]["title"] == "Senior Python / ML Engineer"
    assert entries[0]["organization"] == "Neural IT Pvt. Ltd."
    assert entries[0]["location"] == "Navi Mumbai"
    assert entries[1]["title"] == "Machine Learning Developer"
    assert entries[1]["organization"] == "Pal India Computer Training Pvt. Ltd. - Indian Navy"
    assert entries[1]["location"] == "Mumbai"


def test_work_parser_rejects_project_only_entry() -> None:
    entries = _parse_work_experience(
        [
            {
                "text": "Waah / dPOS\nOffline-first restaurant POS platform with FastAPI and Flutter.",
                "lines": ["Waah / dPOS", "Offline-first restaurant POS platform with FastAPI and Flutter."],
                "is_bold": True,
                "page": 0,
            },
        ],
        "doc-1",
        lambda _text: [],
    )

    assert entries == []


def test_work_parser_does_not_treat_email_suffix_as_year() -> None:
    entries = _parse_work_experience(
        [
            {
                "text": "Web Developer\nSuvens Consultants\ndivyesh1099@gmail.com\nlinkedin.com/in/divyesh-vishwakarma-621197175/\nBuilt Django apps.",
                "lines": [
                    "Web Developer",
                    "Suvens Consultants",
                    "divyesh1099@gmail.com",
                    "linkedin.com/in/divyesh-vishwakarma-621197175/",
                    "Built Django apps.",
                ],
                "is_bold": True,
                "page": 0,
            },
        ],
        "doc-1",
        lambda _text: [],
    )

    assert len(entries) == 1
    assert entries[0]["start_date"] is None
    assert entries[0]["end_date"] is None


def test_work_collection_merges_punctuation_and_month_variants() -> None:
    merged = _merge_item_collection(
        [
            {
                "title": "Machine Learning Developer",
                "organization": "Pal India Computer Training Pvt. Ltd. - Indian Navy",
                "location": "Mumbai",
                "start_date": "May 2023",
                "end_date": "Feb 2024",
            },
            {
                "title": "Machine Learning Developer",
                "organization": "Pal India Computer Training Pvt Ltd - Indian Navy",
                "location": "Mumbai, Maharashtra",
                "start_date": "01 May 2023",
                "end_date": "February 2024",
            },
        ],
        "work_experience",
    )

    assert len(merged) == 1
    assert merged[0]["location"] == "Mumbai, Maharashtra"
