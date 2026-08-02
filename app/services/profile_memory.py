import datetime as dt
import json
import re
from collections import defaultdict
from typing import Any
from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import Document, Profile, User
from app.services.claim_utils import extract_skills
from app.services.openai_compat import client_available, create_settings_client
from app.services.parser_backends import parse_resume_with_backend, resolve_resume_parser_backend

EMAIL_PATTERN = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")
URL_PATTERN = re.compile(r"https?://[^\s)>\]]+|www\.[^\s)>\]]+")
SECTION_HEADING_PATTERN = re.compile(r"^[A-Za-z][A-Za-z /&+-]{1,40}:?$")
DATE_RANGE_PATTERN = re.compile(
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}"
    r"(?:\s*[-–to]+\s*(?:(?:present|current)|(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}))?",
    flags=re.IGNORECASE,
)
DEGREE_PATTERN = re.compile(
    r"\b(?:b\.?tech|m\.?tech|bachelor(?:'s)?|master(?:'s)?|ph\.?d|diploma|mba|bca|mca|bs|ms|be|me)\b",
    flags=re.IGNORECASE,
)
ROLE_PATTERN = re.compile(
    r"\b(?:engineer|developer|scientist|analyst|intern|consultant|researcher|manager|lead|architect|specialist|designer)\b",
    flags=re.IGNORECASE,
)
INSTITUTION_PATTERN = re.compile(
    r"\b(?:university|college|institute|school|academy|polytechnic)\b",
    flags=re.IGNORECASE,
)
PROJECT_PATTERN = re.compile(
    r"\b(?:project|platform|application|system|tool|pipeline|dashboard|agent|assistant)\b",
    flags=re.IGNORECASE,
)
SECTION_ALIASES = {
    "summary": {"summary", "professional summary", "about", "profile", "overview"},
    "skills": {"skills", "technical skills", "technologies", "tools", "stack", "core skills"},
    "work_experience": {
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "career history",
    },
    "education": {"education", "academic background", "academics"},
    "projects": {"projects", "selected projects", "personal projects", "key projects", "portfolio"},
    "certifications": {"certifications", "certification", "licenses", "courses"},
    "contact": {"contact", "details", "contact details", "contact information"},
}
GENERIC_HEADINGS = set().union(*SECTION_ALIASES.values())
LOCATION_PATTERN = re.compile(
    r"\b(?:remote|hybrid|india|usa|united states|canada|uk|london|new york|california|"
    r"bengaluru|bangalore|mumbai|delhi|pune|hyderabad|chennai|gurugram|gurgaon)\b",
    flags=re.IGNORECASE,
)
CERTIFICATION_PATTERN = re.compile(
    r"\b(?:certification|certificate|certified|credential|license|licensed)\b",
    flags=re.IGNORECASE,
)
AI_PROFILE_SIGNALS = {
    "llm",
    "rag",
    "ocr",
    "nlp",
    "layoutlmv3",
    "langchain",
    "llamaindex",
    "langgraph",
    "pytorch",
    "tensorflow",
    "document ai",
    "genai",
    "machine learning",
    "mlflow",
    "azure openai",
}
WEB_PROFILE_SIGNALS = {
    "react",
    "angular",
    "asp.net",
    "mvc",
    "jquery",
    "shopify",
    "wix",
    "css",
    "html",
    "typescript",
    "javascript",
    "django",
    "flask",
}
MASTER_PROFILE_SIGNALS = {
    "detailed",
    "master",
    "full experience",
    "all projects",
    "comprehensive",
}
DOCUMENT_ROLE_PRIORITY = {
    "current_headline": {
        "latest_ai_resume": 1.0,
        "work_experience_resume": 0.86,
        "asp_react_resume": 0.68,
        "detailed_old_resume": 0.46,
        "general_resume": 0.74,
    },
    "summary": {
        "latest_ai_resume": 0.98,
        "work_experience_resume": 0.82,
        "asp_react_resume": 0.8,
        "detailed_old_resume": 0.58,
        "general_resume": 0.74,
    },
    "skills": {
        "latest_ai_resume": 0.96,
        "asp_react_resume": 0.9,
        "work_experience_resume": 0.82,
        "detailed_old_resume": 0.76,
        "general_resume": 0.78,
    },
    "projects": {
        "project_note": 1.0,
        "detailed_old_resume": 0.96,
        "latest_ai_resume": 0.82,
        "asp_react_resume": 0.84,
        "general_resume": 0.78,
    },
    "current_experience": {
        "latest_ai_resume": 1.0,
        "work_experience_resume": 0.95,
        "general_resume": 0.78,
        "detailed_old_resume": 0.6,
        "asp_react_resume": 0.66,
    },
    "historical_experience": {
        "detailed_old_resume": 0.96,
        "work_experience_resume": 0.92,
        "asp_react_resume": 0.84,
        "latest_ai_resume": 0.78,
        "general_resume": 0.8,
    },
    "education": {
        "latest_ai_resume": 0.84,
        "detailed_old_resume": 0.88,
        "general_resume": 0.8,
    },
    "public_profile": {
        "latest_ai_resume": 0.94,
        "detailed_old_resume": 0.82,
        "general_resume": 0.8,
    },
}


def _default_identity() -> dict[str, Any]:
    return {
        "full_name": None,
        "name": {
            "prefix": None,
            "first_name": None,
            "middle_name": None,
            "last_name": None,
            "preferred_name": None,
        },
        "headline": None,
        "summary": None,
        "current_position": None,
        "target_headline": None,
        "date_of_birth": None,
        "location": None,
        "emails": [],
        "email_addresses": [],
        "phones": [],
    }


def _default_overview_data() -> dict[str, Any]:
    return {
        "identity": _default_identity(),
        "skills": [],
        "public_profiles": [],
        "addresses": [],
        "photos": [],
        "education": [],
        "work_experience": [],
        "projects": [],
        "awards_achievements": [],
        "certificates": [],
        "certifications": [],
        "courses": [],
        "compensation": [],
        "skill_details": [],
        "profile_focus": None,
        "profile_view": None,
        "available_views": [],
        "mode_summaries": {},
        "source_documents": [],
        "auto_updated_at": None,
    }


def _default_profile_container() -> dict[str, Any]:
    return {
        "auto": _default_overview_data(),
        "canonical": None,
        "compiled_views": {},
        "manual": {},
    }


def _clean_line(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def _focus_signal_counts(text: str) -> dict[str, int]:
    lowered = text.lower()
    return {
        "ai_ml": sum(1 for signal in AI_PROFILE_SIGNALS if signal in lowered),
        "web_dev": sum(1 for signal in WEB_PROFILE_SIGNALS if signal in lowered),
        "master": sum(1 for signal in MASTER_PROFILE_SIGNALS if signal in lowered),
    }


def infer_profile_focus(insights: dict[str, Any], filename: str = "") -> str:
    haystack = " ".join(
        part
        for part in (
            filename,
            insights.get("identity", {}).get("headline") or "",
            insights.get("identity", {}).get("summary") or "",
            " ".join(insights.get("skills", []) or []),
            " ".join(
                " ".join(
                    filter(
                        None,
                        [
                            item.get("title"),
                            item.get("organization"),
                            item.get("summary"),
                            " ".join(item.get("technologies", []) or []),
                        ],
                    )
                )
                for item in insights.get("work_experience", []) or []
            ),
            " ".join(
                " ".join(
                    filter(
                        None,
                        [
                            item.get("name"),
                            item.get("summary"),
                            " ".join(item.get("technologies", []) or []),
                        ],
                    )
                )
                for item in insights.get("projects", []) or []
            ),
        )
        if part
    )
    counts = _focus_signal_counts(haystack)
    filename_lower = filename.lower()
    if counts["ai_ml"] >= max(3, counts["web_dev"] + 1):
        return "ai_ml"
    if counts["web_dev"] >= max(3, counts["ai_ml"] + 1):
        return "web_dev"
    if any(token in filename_lower for token in ("master", "detailed", "full")) or counts["master"] > 0:
        return "master"
    if counts["ai_ml"] or counts["web_dev"]:
        return "ai_ml" if counts["ai_ml"] >= counts["web_dev"] else "web_dev"
    return "master"


def infer_document_role(insights: dict[str, Any], filename: str = "") -> str:
    filename_lower = filename.lower()
    focus = infer_profile_focus(insights, filename)
    work_items = insights.get("work_experience", []) or []
    project_items = insights.get("projects", []) or []
    certification_items = insights.get("certifications", []) or []
    identity = insights.get("identity", {}) or {}
    summary_text = " ".join(
        filter(
            None,
            [
                identity.get("headline"),
                identity.get("summary"),
                " ".join(insights.get("skills", []) or []),
            ],
        )
    ).lower()
    current_roles = [
        item
        for item in work_items
        if (item.get("end_date") and re.search(r"\b(?:present|current|now)\b", item.get("end_date"), flags=re.IGNORECASE))
        or not item.get("end_date")
    ]

    if certification_items and not work_items and not project_items:
        return "certificate"
    if any(token in filename_lower for token in ("portfolio", "case-study", "case_study", "demo")) and project_items:
        return "portfolio_note"
    if any(token in filename_lower for token in ("project", "open-source", "opensource", "readme")) and project_items and not work_items:
        return "project_note"
    if any(token in filename_lower for token in ("work-experience", "experience", "career")) and work_items:
        return "work_experience_resume"
    if focus == "ai_ml" and (current_roles or any(token in summary_text for token in ("genai", "llm", "rag", "ocr", "document ai"))):
        return "latest_ai_resume"
    if focus == "web_dev" and any(token in summary_text for token in ("react", "angular", "asp.net", "mvc", "shopify", "wix", "jquery", "css")):
        return "asp_react_resume"
    if len(work_items) >= 3 or len(project_items) >= 4 or any(token in filename_lower for token in ("detailed", "master", "full")):
        return "detailed_old_resume"
    return "general_resume"


def source_priority_for_role(field_bucket: str, document_role: str | None) -> float:
    if not document_role:
        return 0.72
    return float(DOCUMENT_ROLE_PRIORITY.get(field_bucket, {}).get(document_role, DOCUMENT_ROLE_PRIORITY.get(field_bucket, {}).get("general_resume", 0.72)))


def annotate_document_profile_metadata(document: Document, insights: dict[str, Any]) -> dict[str, Any]:
    role = infer_document_role(insights, document.filename)
    focus = infer_profile_focus(insights, document.filename)
    quality = round(
        min(
            1.0,
            0.55
            + 0.15 * min(1.0, len(insights.get("work_experience", []) or []) / 3)
            + 0.12 * min(1.0, len(insights.get("projects", []) or []) / 4)
            + 0.10 * min(1.0, len(insights.get("skills", []) or []) / 12)
            + (0.08 if insights.get("identity", {}).get("summary") else 0.0),
        ),
        4,
    )
    return {
        "document_role": role,
        "profile_focus": focus,
        "source_quality": quality,
    }


def _split_contact_segments(line: str) -> list[str]:
    return [
        segment
        for segment in (_clean_line(part) for part in re.split(r"\s*[|•·]\s*|\s{2,}", line))
        if segment
    ]


def _normalize_url(url: str) -> str:
    cleaned = url.strip().rstrip(".,);")
    if cleaned.startswith("www."):
        cleaned = f"https://{cleaned}"
    return cleaned


def _canonical_url_key(url: str) -> str:
    parsed = urlparse(url if "://" in url else f"https://{url}")
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/")
    return f"{host}{path}"


def _url_path_segments(url: str) -> list[str]:
    parsed = urlparse(url if "://" in url else f"https://{url}")
    return [segment for segment in parsed.path.split("/") if segment]


def _looks_like_project_repository_url(url: str) -> bool:
    parsed = urlparse(url if "://" in url else f"https://{url}")
    host = parsed.netloc.lower().removeprefix("www.")
    segments = _url_path_segments(url)
    if host in {"github.com", "gitlab.com", "bitbucket.org"}:
        return len(segments) >= 2
    if host == "huggingface.co":
        if not segments:
            return False
        if segments[0] in {"spaces", "datasets", "models"}:
            return True
        return len(segments) >= 2
    return False


def _project_link_keys(projects: list[dict[str, Any]]) -> set[str]:
    keys: set[str] = set()
    for project in projects:
        for link in project.get("links", []) or []:
            normalized = _normalize_url(str(link))
            if normalized:
                keys.add(_canonical_url_key(normalized))
    return keys


def _filter_public_profile_links(links: list[dict[str, str]], projects: list[dict[str, Any]]) -> list[dict[str, str]]:
    project_keys = _project_link_keys(projects)
    filtered: list[dict[str, str]] = []
    for item in links:
        url = _normalize_url(item.get("url", ""))
        if not url:
            continue
        if _canonical_url_key(url) in project_keys:
            continue
        if _looks_like_project_repository_url(url):
            continue
        filtered.append({"label": _clean_line(item.get("label") or "Link"), "url": url})
    return _unique_links(filtered)


def _unique_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        cleaned = _clean_line(value)
        lowered = cleaned.lower()
        if not cleaned or lowered in seen:
            continue
        unique.append(cleaned)
        seen.add(lowered)
    return unique


def _unique_links(links: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in links:
        url = _normalize_url(item.get("url", ""))
        if not url or url.lower() in seen:
            continue
        normalized = {
            "label": _clean_line(item.get("label") or item.get("site_name") or "Link"),
            "url": url,
        }
        for key in ("site_name", "title", "username", "profile_type"):
            value = _normalize_text_field(item.get(key))
            if value:
                normalized[key] = value
        unique.append(normalized)
        seen.add(url.lower())
    return unique


def _normalize_text_field(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = _clean_line(str(value))
    return cleaned or None


def _normalize_bool_field(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    lowered = str(value).strip().lower()
    if lowered in {"true", "yes", "y", "1", "present", "current", "ongoing"}:
        return True
    if lowered in {"false", "no", "n", "0"}:
        return False
    return None


def _normalize_number_field(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _string_values(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value)]


def _normalize_identity_name(value: dict[str, Any] | None) -> dict[str, Any]:
    raw = value if isinstance(value, dict) else {}
    return {
        "prefix": _normalize_text_field(raw.get("prefix")),
        "first_name": _normalize_text_field(raw.get("first_name")),
        "middle_name": _normalize_text_field(raw.get("middle_name")),
        "last_name": _normalize_text_field(raw.get("last_name")),
        "preferred_name": _normalize_text_field(raw.get("preferred_name")),
    }


def _normalize_email_addresses(values: list[Any]) -> list[dict[str, str]]:
    seen: set[str] = set()
    normalized: list[dict[str, str]] = []
    for item in values:
        if isinstance(item, dict):
            email = _normalize_text_field(item.get("email") or item.get("value"))
            label = _normalize_text_field(item.get("label") or item.get("title") or item.get("type"))
        else:
            email = _normalize_text_field(item)
            label = None
        if not email or email.lower() in seen:
            continue
        normalized.append({"label": label or "Email", "email": email})
        seen.add(email.lower())
    return normalized


def _normalize_named_records(items: list[Any], *, default_type: str | None = None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        raw = item if isinstance(item, dict) else {"name": item}
        record = {
            "name": _normalize_text_field(raw.get("name") or raw.get("title")),
            "link": _normalize_text_field(raw.get("link") or raw.get("url")),
            "issuer": _normalize_text_field(raw.get("issuer") or raw.get("given_by") or raw.get("organization")),
            "given_by": _normalize_text_field(raw.get("given_by") or raw.get("issuer") or raw.get("organization")),
            "date": _normalize_text_field(raw.get("date") or raw.get("date_of_achievement") or raw.get("start_date")),
            "valid_from": _normalize_text_field(raw.get("valid_from") or raw.get("start_date")),
            "valid_until": _normalize_text_field(raw.get("valid_until") or raw.get("validity") or raw.get("end_date")),
            "details": _normalize_text_field(raw.get("details") or raw.get("summary") or raw.get("description")),
            "credential_id": _normalize_text_field(raw.get("credential_id")),
            "record_type": _normalize_text_field(raw.get("record_type") or default_type),
            "source_document_ids": _unique_strings(_string_values(raw.get("source_document_ids"))),
        }
        if not any(record.get(key) for key in ("name", "link", "issuer", "details")):
            continue
        key = json.dumps(record, sort_keys=True).lower()
        if key in seen:
            continue
        normalized.append(record)
        seen.add(key)
    return normalized


def _normalize_skill_details(items: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        raw = item if isinstance(item, dict) else {"name": item}
        name = _normalize_text_field(raw.get("name") or raw.get("skill_name"))
        if not name or name.lower() in seen:
            continue
        proficiency = _normalize_number_field(raw.get("proficiency") or raw.get("proficiency_out_of_10"))
        normalized.append(
            {
                "name": name,
                "details": _normalize_text_field(raw.get("details") or raw.get("detail")),
                "proficiency_out_of_10": max(0.0, min(10.0, proficiency)) if proficiency is not None else None,
                "category": _normalize_text_field(raw.get("category")),
                "source_document_ids": _unique_strings(_string_values(raw.get("source_document_ids"))),
            }
        )
        seen.add(name.lower())
    return normalized


def _normalize_addresses(items: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        record = {
            "label": _normalize_text_field(item.get("label") or item.get("type")),
            "country": _normalize_text_field(item.get("country")),
            "state_province": _normalize_text_field(item.get("state_province") or item.get("state") or item.get("province")),
            "city": _normalize_text_field(item.get("city")),
            "zip_code": _normalize_text_field(item.get("zip_code") or item.get("postal_code") or item.get("pincode")),
            "local_area": _normalize_text_field(item.get("local_area") or item.get("local_area_details")),
            "street_address": _normalize_text_field(item.get("street_address") or item.get("address_line")),
            "room_flat_floor": _normalize_text_field(item.get("room_flat_floor") or item.get("room_no") or item.get("flat_no") or item.get("floor_no")),
            "building_number": _normalize_text_field(item.get("building_number") or item.get("building_no")),
            "nearby_landmark": _normalize_text_field(item.get("nearby_landmark") or item.get("landmark")),
            "residence_start_date": _normalize_text_field(item.get("residence_start_date") or item.get("start_date")),
            "residence_end_date": _normalize_text_field(item.get("residence_end_date") or item.get("end_date")),
            "source_document_ids": _unique_strings(_string_values(item.get("source_document_ids"))),
        }
        if any(record.get(key) for key in ("country", "state_province", "city", "zip_code", "local_area", "street_address")):
            normalized.append(record)
    return normalized


def _normalize_photos(items: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        raw = item if isinstance(item, dict) else {"url": item}
        url = _normalize_text_field(raw.get("url") or raw.get("link"))
        file_id = _normalize_text_field(raw.get("file_id") or raw.get("file"))
        if not url and not file_id:
            continue
        key = (url or file_id or "").lower()
        if key in seen:
            continue
        normalized.append(
            {
                "label": _normalize_text_field(raw.get("label") or raw.get("title")),
                "url": url,
                "file_id": file_id,
                "source_document_ids": _unique_strings(_string_values(raw.get("source_document_ids"))),
            }
        )
        seen.add(key)
    return normalized


def _normalize_compensation(items: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        record = {
            "label": _normalize_text_field(item.get("label") or item.get("type") or "current"),
            "currency": _normalize_text_field(item.get("currency")),
            "fixed_amount": _normalize_number_field(item.get("fixed_amount") or item.get("fixed") or item.get("current_salary_fixed")),
            "variable_amount": _normalize_number_field(item.get("variable_amount") or item.get("variable") or item.get("current_salary_variable")),
            "esops": _normalize_text_field(item.get("esops") or item.get("esop") or item.get("current_salary_esops")),
            "joining_bonus": _normalize_number_field(item.get("joining_bonus")),
            "start_date": _normalize_text_field(item.get("start_date")),
            "end_date": _normalize_text_field(item.get("end_date")),
            "expected": _normalize_bool_field(item.get("expected")),
            "notes": _normalize_text_field(item.get("notes") or item.get("details")),
            "source_document_ids": _unique_strings(_string_values(item.get("source_document_ids"))),
        }
        if any(record.get(key) for key in ("currency", "fixed_amount", "variable_amount", "esops", "joining_bonus", "notes")):
            normalized.append(record)
    return normalized


def _normalize_identity(value: dict[str, Any] | None) -> dict[str, Any]:
    identity = _default_identity()
    raw = value if isinstance(value, dict) else {}
    identity["full_name"] = _normalize_text_field(raw.get("full_name"))
    identity["name"] = _normalize_identity_name(raw.get("name") if isinstance(raw.get("name"), dict) else raw)
    identity["headline"] = _normalize_text_field(raw.get("headline"))
    identity["summary"] = _normalize_text_field(raw.get("summary"))
    identity["current_position"] = _normalize_text_field(raw.get("current_position"))
    identity["target_headline"] = _normalize_text_field(raw.get("target_headline"))
    identity["date_of_birth"] = _normalize_text_field(raw.get("date_of_birth") or raw.get("dob"))
    identity["location"] = _normalize_text_field(raw.get("location"))
    email_addresses = _normalize_email_addresses([*(raw.get("emails") or []), *(raw.get("email_addresses") or [])])
    identity["email_addresses"] = email_addresses
    identity["emails"] = _unique_strings([item["email"] for item in email_addresses])
    identity["phones"] = _unique_strings(_string_values(raw.get("phones")))
    return identity


def _normalize_source_document(item: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(item, dict):
        item = {}
    return {
        "document_id": _normalize_text_field(item.get("document_id")) or "",
        "filename": _normalize_text_field(item.get("filename")) or "Unknown document",
        "created_at": _normalize_text_field(item.get("created_at")),
        "document_role": _normalize_text_field(item.get("document_role")),
        "profile_focus": _normalize_text_field(item.get("profile_focus")),
        "source_quality": float(item.get("source_quality")) if item.get("source_quality") is not None else None,
        "signals": _unique_strings(_string_values(item.get("signals"))),
    }


def _normalize_item_list(items: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        normalized_item = {
            "title": _normalize_text_field(item.get("title")),
            "organization": _normalize_text_field(item.get("organization")),
            "company_name": _normalize_text_field(item.get("company_name") or item.get("company")),
            "roles": _unique_strings(_string_values(item.get("roles"))),
            "institution": _normalize_text_field(item.get("institution")),
            "institute_name": _normalize_text_field(item.get("institute_name") or item.get("name_of_institute")),
            "university_name": _normalize_text_field(item.get("university_name") or item.get("name_of_university")),
            "degree": _normalize_text_field(item.get("degree")),
            "degree_type": _normalize_text_field(item.get("degree_type")),
            "diploma": _normalize_text_field(item.get("diploma")),
            "field_of_study": _normalize_text_field(item.get("field_of_study")),
            "specialization": _normalize_text_field(item.get("specialization")),
            "name": _normalize_text_field(item.get("name")),
            "issuer": _normalize_text_field(item.get("issuer")),
            "given_by": _normalize_text_field(item.get("given_by")),
            "link": _normalize_text_field(item.get("link") or item.get("url")),
            "location": _normalize_text_field(item.get("location")),
            "attendance_mode": _normalize_text_field(item.get("attendance_mode") or item.get("mode")),
            "start_date": _normalize_text_field(item.get("start_date")),
            "end_date": _normalize_text_field(item.get("end_date")),
            "date": _normalize_text_field(item.get("date") or item.get("date_of_achievement")),
            "valid_from": _normalize_text_field(item.get("valid_from")),
            "valid_until": _normalize_text_field(item.get("valid_until") or item.get("validity")),
            "is_current": _normalize_bool_field(item.get("is_current") or item.get("still_working_there") or item.get("still_going_on")),
            "expected_end_date": _normalize_text_field(item.get("expected_end_date") or item.get("expected_opt_date")),
            "notice_period": _normalize_text_field(item.get("notice_period")),
            "summary": _normalize_text_field(item.get("summary")),
            "description": _normalize_text_field(item.get("description") or item.get("details")),
            "details": _normalize_text_field(item.get("details") or item.get("description") or item.get("summary")),
            "credential_id": _normalize_text_field(item.get("credential_id")),
            "project_owner": _normalize_text_field(item.get("project_owner")),
            "project_owners": _unique_strings(_string_values(item.get("project_owners"))),
            "project_site": _normalize_text_field(item.get("project_site") or item.get("site") or item.get("link")),
            "is_self_owned": _normalize_bool_field(item.get("is_self_owned") or item.get("self_owned")),
            "technologies": _unique_strings(_string_values(item.get("technologies"))),
            "skills": _unique_strings(_string_values(item.get("skills"))),
            "highlights": _unique_strings(_string_values(item.get("highlights"))),
            "awards_achievements": _normalize_named_records(_as_list(item.get("awards_achievements") or item.get("awards") or item.get("achievements")), default_type="award_achievement"),
            "certificates": _normalize_named_records(_as_list(item.get("certificates")), default_type="certificate"),
            "certifications": _normalize_named_records(_as_list(item.get("certifications")), default_type="certification"),
            "images": _normalize_photos(_as_list(item.get("images") or item.get("photos"))),
            "links": _unique_strings(_string_values(item.get("links"))),
            "source_document_ids": _unique_strings(_string_values(item.get("source_document_ids"))),
            "source_page": item.get("source_page"),
            "visual_group_id": _normalize_text_field(item.get("visual_group_id")),
            "title_block_id": _normalize_text_field(item.get("title_block_id")),
            "org_block_id": _normalize_text_field(item.get("org_block_id")),
            "date_block_id": _normalize_text_field(item.get("date_block_id")),
            "bullet_block_ids": _unique_strings(_string_values(item.get("bullet_block_ids"))),
            "link_types": _unique_strings(_string_values(item.get("link_types"))),
        }

        if kind == "education":
            key_fields = [
                normalized_item["institution"] or normalized_item["institute_name"] or normalized_item["university_name"],
                normalized_item["degree"],
                normalized_item["field_of_study"] or normalized_item["specialization"] or normalized_item["diploma"],
            ]
        elif kind == "work_experience":
            key_fields = [
                normalized_item["title"],
                normalized_item["organization"] or normalized_item["company_name"],
                normalized_item["start_date"],
                normalized_item["end_date"],
            ]
        elif kind == "projects":
            key_fields = [
                normalized_item["name"],
                normalized_item["summary"] or normalized_item["description"],
            ]
        else:
            key_fields = [
                normalized_item["name"],
                normalized_item["issuer"],
                normalized_item["credential_id"],
            ]

        if not any(key_fields):
            continue
        normalized.append(normalized_item)
    return normalized


def _normalize_overview_data(value: dict[str, Any] | None) -> dict[str, Any]:
    data = _default_overview_data()
    raw = value or {}
    data["identity"] = _normalize_identity(raw.get("identity"))
    raw_skills = _as_list(raw.get("skills"))
    skill_names: list[str] = []
    for item in raw_skills:
        if isinstance(item, dict):
            name = item.get("name") or item.get("skill_name")
            if name:
                skill_names.append(str(name))
        elif item:
            skill_names.append(str(item))
    data["skills"] = _unique_strings(skill_names)
    data["skill_details"] = _normalize_skill_details([*raw_skills, *_as_list(raw.get("skill_details") or raw.get("skills_detailed"))])
    data["skills"] = _unique_strings([*data["skills"], *[item["name"] for item in data["skill_details"]]])
    data["public_profiles"] = _unique_links(_as_list(raw.get("public_profiles")))
    data["addresses"] = _normalize_addresses(_as_list(raw.get("addresses")))
    data["photos"] = _normalize_photos(_as_list(raw.get("photos") or raw.get("candidate_photos")))
    data["education"] = _normalize_item_list(_as_list(raw.get("education")), "education")
    data["work_experience"] = _normalize_item_list(_as_list(raw.get("work_experience")), "work_experience")
    data["projects"] = _normalize_item_list(_as_list(raw.get("projects")), "projects")
    data["awards_achievements"] = _normalize_named_records(_as_list(raw.get("awards_achievements") or raw.get("awards") or raw.get("achievements")), default_type="award_achievement")
    data["certificates"] = _normalize_named_records(_as_list(raw.get("certificates")), default_type="certificate")
    data["certifications"] = _normalize_item_list(_as_list(raw.get("certifications")), "certifications")
    data["courses"] = _normalize_named_records(_as_list(raw.get("courses")), default_type="course")
    data["compensation"] = _normalize_compensation(_as_list(raw.get("compensation") or raw.get("salary") or raw.get("salaries")))
    data["profile_focus"] = _normalize_text_field(raw.get("profile_focus"))
    data["profile_view"] = _normalize_text_field(raw.get("profile_view"))
    data["available_views"] = _unique_strings(_string_values(raw.get("available_views")))
    data["mode_summaries"] = {
        _normalize_text_field(key) or "default": _normalize_text_field(value) or ""
        for key, value in dict(raw.get("mode_summaries") or {}).items()
        if _normalize_text_field(value)
    }
    data["public_profiles"] = _filter_public_profile_links(data["public_profiles"], data["projects"])
    data["source_documents"] = [
        normalized
        for normalized in (_normalize_source_document(item) for item in raw.get("source_documents", []))
        if normalized["document_id"]
    ]
    data["auto_updated_at"] = _normalize_text_field(raw.get("auto_updated_at"))
    return data


def _normalize_profile_container(value: dict[str, Any] | None) -> dict[str, Any]:
    container = _default_profile_container()
    raw = value or {}
    container["auto"] = _normalize_overview_data(raw.get("auto"))
    canonical = raw.get("canonical")
    container["canonical"] = _normalize_overview_data(canonical) if isinstance(canonical, dict) else None
    container["compiled_views"] = {
        _normalize_text_field(key) or "default": _normalize_overview_data(view)
        for key, view in dict(raw.get("compiled_views") or {}).items()
        if isinstance(view, dict)
    }
    manual = raw.get("manual") or {}
    normalized_manual: dict[str, Any] = {}
    if "identity" in manual:
        normalized_manual["identity"] = _normalize_identity(manual.get("identity"))
    if "skills" in manual:
        normalized_manual["skills"] = _unique_strings(_string_values(manual.get("skills")))
    if "public_profiles" in manual:
        normalized_manual["public_profiles"] = _unique_links(_as_list(manual.get("public_profiles")))
    if "addresses" in manual:
        normalized_manual["addresses"] = _normalize_addresses(_as_list(manual.get("addresses")))
    if "compensation" in manual:
        normalized_manual["compensation"] = _normalize_compensation(_as_list(manual.get("compensation")))
    container["manual"] = normalized_manual
    return container


def _overview_has_content(value: dict[str, Any] | None) -> bool:
    if not value:
        return False
    identity = value.get("identity") or {}
    return any(
        (
            any(identity.get(field) for field in ("full_name", "headline", "summary", "emails", "phones")),
            bool(value.get("addresses")),
            bool(value.get("skills")),
            bool(value.get("work_experience")),
            bool(value.get("education")),
            bool(value.get("projects")),
            bool(value.get("awards_achievements")),
            bool(value.get("certificates")),
            bool(value.get("certifications")),
            bool(value.get("courses")),
            bool(value.get("compensation")),
        )
    )


def profile_overview_payload(
    profile: Profile,
    user: User | None = None,
    *,
    source: str = "effective",
    view: str | None = None,
) -> dict[str, Any]:
    container = _normalize_profile_container(profile.profile_data)
    auto = container["auto"]
    canonical = container.get("canonical")
    compiled_views = dict(container.get("compiled_views") or {})
    manual = container["manual"]

    if source == "auto":
        base = auto
        profile_mode = "auto"
    elif source == "canonical":
        base = canonical if _overview_has_content(canonical) else auto
        profile_mode = "canonical" if _overview_has_content(canonical) else "auto"
    else:
        base = canonical if _overview_has_content(canonical) else auto
        profile_mode = "canonical" if _overview_has_content(canonical) else "auto"

    resolved_view = _normalize_text_field(view) or _normalize_text_field(base.get("profile_view")) or _normalize_text_field(base.get("profile_focus"))
    if profile_mode == "canonical" and resolved_view and resolved_view in compiled_views:
        base = compiled_views[resolved_view]

    identity = dict(base["identity"])
    if "identity" in manual:
        manual_identity = manual["identity"]
        for key, value in manual_identity.items():
            if value is not None or key in {"emails", "phones"}:
                identity[key] = value
    if not identity["full_name"] and user is not None:
        identity["full_name"] = user.full_name

    skills = manual["skills"] if "skills" in manual else list(base["skills"])
    public_profiles = manual["public_profiles"] if "public_profiles" in manual else list(base["public_profiles"])
    addresses = manual["addresses"] if "addresses" in manual else list(base["addresses"])
    compensation = manual["compensation"] if "compensation" in manual else list(base["compensation"])

    return {
        "profile_id": profile.id,
        "profile_name": profile.name,
        "profile_mode": profile_mode,
        "profile_focus": base.get("profile_focus"),
        "profile_view": resolved_view or base.get("profile_view") or base.get("profile_focus"),
        "identity": identity,
        "skills": skills,
        "skill_details": list(base["skill_details"]),
        "public_profiles": public_profiles,
        "addresses": addresses,
        "photos": list(base["photos"]),
        "education": list(base["education"]),
        "work_experience": list(base["work_experience"]),
        "projects": list(base["projects"]),
        "awards_achievements": list(base["awards_achievements"]),
        "certificates": list(base["certificates"]),
        "certifications": list(base["certifications"]),
        "courses": list(base["courses"]),
        "compensation": compensation,
        "available_views": list(base.get("available_views") or compiled_views.keys()),
        "mode_summaries": dict(base.get("mode_summaries") or {}),
        "source_documents": list(base["source_documents"]),
        "documents_total": len(base["source_documents"]),
        "auto_updated_at": base["auto_updated_at"],
        "updated_at": profile.updated_at,
    }


def _canonical_section_heading(line: str) -> str | None:
    lowered = line.strip().lower().rstrip(":")
    if lowered in GENERIC_HEADINGS:
        for canonical, aliases in SECTION_ALIASES.items():
            if lowered in aliases:
                return canonical
    return None


def _split_resume_sections(text: str) -> tuple[list[str], dict[str, list[str]]]:
    preamble: list[str] = []
    sections: dict[str, list[str]] = defaultdict(list)
    current_section: str | None = None

    for raw_line in text.splitlines():
        line = _clean_line(raw_line)
        if not line:
            if current_section is not None:
                sections[current_section].append("")
            elif preamble:
                preamble.append("")
            continue

        canonical = None
        if SECTION_HEADING_PATTERN.match(line):
            canonical = _canonical_section_heading(line)

        if canonical:
            current_section = canonical
            continue

        if current_section is None:
            preamble.append(line)
        else:
            sections[current_section].append(line)

    return preamble, sections


def _split_blocks(lines: list[str]) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)
    return blocks


def _classify_link(url: str) -> str:
    lowered = url.lower()
    if "linkedin" in lowered:
        return "LinkedIn"
    if "github" in lowered:
        return "GitHub"
    if "huggingface" in lowered:
        return "Hugging Face"
    if "leetcode" in lowered:
        return "LeetCode"
    if "x.com" in lowered or "twitter.com" in lowered:
        return "X"
    return "Portfolio"


def _looks_like_name(line: str) -> bool:
    words = [word.strip(".,") for word in re.split(r"\s+", line) if word]
    if len(words) < 2 or len(words) > 5:
        return False
    if any(any(character.isdigit() for character in word) for word in words):
        return False
    if any("@" in word or "http" in word.lower() for word in words):
        return False
    lowered = line.lower()
    if lowered in GENERIC_HEADINGS:
        return False
    return all(
        re.fullmatch(r"[A-Za-z][A-Za-z'.-]*", word) is not None and (word.isupper() or word[:1].isupper())
        for word in words
    )


def _extract_name(lines: list[str]) -> str | None:
    for line in lines[:4]:
        for segment in _split_contact_segments(line) or [line]:
            if _looks_like_name(segment):
                return segment
    return None


def _guess_headline(lines: list[str]) -> str | None:
    candidates: list[str] = []
    for line in lines[:8]:
        candidates.extend(_split_contact_segments(line) or [line])
    for candidate in candidates:
        if not candidate:
            continue
        if EMAIL_PATTERN.search(candidate) or PHONE_PATTERN.search(candidate) or URL_PATTERN.search(candidate):
            continue
        if _looks_like_name(candidate):
            continue
        if LOCATION_PATTERN.search(candidate):
            continue
        if DATE_RANGE_PATTERN.search(candidate):
            continue
        if _canonical_section_heading(candidate):
            continue
        if len(candidate) <= 90:
            return candidate
    return None


def _guess_location(lines: list[str]) -> str | None:
    for line in lines[:6]:
        for segment in _split_contact_segments(line) or [line]:
            if LOCATION_PATTERN.search(segment):
                return segment
            if "," in segment and not EMAIL_PATTERN.search(segment) and not URL_PATTERN.search(segment):
                return segment
    return None


def _collect_urls(text: str) -> list[dict[str, str]]:
    urls = [_normalize_url(match.group(0)) for match in URL_PATTERN.finditer(text)]
    return _unique_links([{"label": _classify_link(url), "url": url} for url in urls])


def _parse_skill_section(lines: list[str], text: str) -> list[str]:
    extracted: list[str] = []
    for line in lines:
        if not line:
            continue
        for token in re.split(r"[|,/·•]+", line):
            cleaned = _clean_line(token)
            if 1 < len(cleaned) <= 32 and cleaned.lower() not in GENERIC_HEADINGS:
                extracted.append(cleaned)
    extracted.extend(extract_skills(text))
    return _unique_strings(extracted)


def _extract_summary(preamble: list[str], sections: dict[str, list[str]]) -> str | None:
    summary_lines = [line for line in sections.get("summary", []) if line]
    if summary_lines:
        return _clean_line(" ".join(summary_lines[:4]))
    for line in preamble:
        if len(line) >= 70 and not EMAIL_PATTERN.search(line):
            return line
    return None


def _parse_role_and_org(header: str, block_lines: list[str]) -> tuple[str | None, str | None]:
    candidates = [header, *block_lines[1:3]]
    role = None
    organization = None

    separators = [" | ", " - ", " @ ", " at "]
    for line in candidates:
        for separator in separators:
            if separator in line:
                left, right = [part.strip() for part in line.split(separator, 1)]
                if ROLE_PATTERN.search(left):
                    return left, right
                if ROLE_PATTERN.search(right):
                    return right, left

    for line in candidates:
        if role is None and ROLE_PATTERN.search(line):
            role = line
            continue
        if organization is None and not ROLE_PATTERN.search(line):
            organization = line
    return role, organization


def _extract_date_range(text: str) -> tuple[str | None, str | None]:
    match = DATE_RANGE_PATTERN.search(text)
    if not match:
        return None, None
    value = match.group(0)
    parts = re.split(r"\s*[-–to]+\s*", value, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return value.strip(), None


def _extract_location_from_block(block: list[str]) -> str | None:
    for line in block[:4]:
        if EMAIL_PATTERN.search(line) or URL_PATTERN.search(line):
            continue
        if LOCATION_PATTERN.search(line):
            return line
        if "," in line and not ROLE_PATTERN.search(line):
            return line
    return None


def _parse_work_experience(lines: list[str], document_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for block in _split_blocks(lines):
        joined = " ".join(block)
        if not ROLE_PATTERN.search(joined):
            continue
        if len(block[0]) > 120:
            continue
        title, organization = _parse_role_and_org(block[0], block)
        start_date, end_date = _extract_date_range(joined)
        if not title and not organization:
            continue
        if not start_date and len(block) < 2 and len(joined) < 80:
            continue
        highlights = [line.lstrip("-•* ").strip() for line in block[1:] if line and line != organization]
        items.append(
            {
                "title": title,
                "organization": organization,
                "location": _extract_location_from_block(block),
                "start_date": start_date,
                "end_date": end_date,
                "summary": _clean_line(" ".join(highlights[:2])) if highlights else None,
                "highlights": highlights,
                "source_document_ids": [document_id],
            }
        )
    return _normalize_item_list(items, "work_experience")


def _parse_education(lines: list[str], document_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for block in _split_blocks(lines):
        joined = " ".join(block)
        if not (INSTITUTION_PATTERN.search(joined) or DEGREE_PATTERN.search(joined)):
            continue
        institution = next((line for line in block if INSTITUTION_PATTERN.search(line)), block[0] if block else None)
        degree_line = next((line for line in block if DEGREE_PATTERN.search(line)), None)
        start_date, end_date = _extract_date_range(joined)
        field = None
        if degree_line:
            field_match = re.search(r"\b(?:in|with a focus on)\s+(.+)$", degree_line, flags=re.IGNORECASE)
            if field_match:
                field = _clean_line(field_match.group(1))
        items.append(
            {
                "institution": institution,
                "degree": degree_line,
                "field_of_study": field,
                "start_date": start_date,
                "end_date": end_date,
                "summary": _clean_line(" ".join(line for line in block[1:] if line not in {institution, degree_line})),
                "source_document_ids": [document_id],
            }
        )
    return _normalize_item_list(items, "education")


def _parse_projects(lines: list[str], document_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for block in _split_blocks(lines):
        if not block:
            continue
        joined = " ".join(block)
        header = block[0].lstrip("-•* ").strip()
        technologies = extract_skills(joined)
        links = [_normalize_url(match.group(0)) for match in URL_PATTERN.finditer(joined)]
        header_like_project = (
            len(header) <= 96
            and not ROLE_PATTERN.search(header)
            and not INSTITUTION_PATTERN.search(header)
            and not _canonical_section_heading(header)
        )
        if not (
            PROJECT_PATTERN.search(joined)
            or any(domain in joined.lower() for domain in ("github", "gitlab", "huggingface", "portfolio", "demo"))
            or (header_like_project and technologies and len(block) >= 2)
        ):
            continue
        summary_lines = [line.lstrip("-•* ").strip() for line in block[1:] if line]
        items.append(
            {
                "name": header,
                "summary": _clean_line(" ".join(summary_lines[:2])) if summary_lines else None,
                "technologies": technologies,
                "links": links,
                "source_document_ids": [document_id],
            }
        )
    return _normalize_item_list(items, "projects")


def _parse_certifications(lines: list[str], document_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for block in _split_blocks(lines):
        if not block:
            continue
        joined = " ".join(block)
        if not CERTIFICATION_PATTERN.search(joined):
            continue
        start_date, _ = _extract_date_range(joined)
        items.append(
            {
                "name": block[0],
                "issuer": block[1] if len(block) > 1 else None,
                "start_date": start_date,
                "credential_id": next((line for line in block if "credential" in line.lower()), None),
                "summary": _clean_line(" ".join(block[1:3])),
                "source_document_ids": [document_id],
            }
        )
    return _normalize_item_list(items, "certifications")


def heuristic_extract_profile_insights(text: str, filename: str, document_id: str) -> dict[str, Any]:
    preamble, sections = _split_resume_sections(text)
    all_lines = [line for line in (_clean_line(raw_line) for raw_line in text.splitlines()) if line]
    filename_lower = filename.lower()

    identity = _default_identity()
    preamble_non_empty = [line for line in preamble if line]
    identity["full_name"] = _extract_name(preamble_non_empty) or _extract_name(all_lines)
    identity["headline"] = _guess_headline(preamble_non_empty[1:6] or all_lines[:6])
    identity["summary"] = _extract_summary(preamble_non_empty, sections)
    identity["location"] = _guess_location(preamble_non_empty or all_lines[:6])
    identity["emails"] = _unique_strings([match.group(0) for match in EMAIL_PATTERN.finditer(text)])
    identity["phones"] = _unique_strings([_clean_line(match.group(0)) for match in PHONE_PATTERN.finditer(text)])

    skills = _parse_skill_section(sections.get("skills", []), text)
    public_profiles = _collect_urls(text)
    work_experience = _parse_work_experience(sections.get("work_experience", []) or all_lines, document_id)
    education = _parse_education(sections.get("education", []) or all_lines, document_id)
    project_lines = sections.get("projects", [])
    if not project_lines and any(token in filename_lower for token in ("project", "portfolio", "readme", "case-study", "case_study")):
        project_lines = all_lines
    projects = _parse_projects(project_lines or [], document_id)
    certification_lines = sections.get("certifications", [])
    if not certification_lines and CERTIFICATION_PATTERN.search(text):
        certification_lines = all_lines
    certifications = _parse_certifications(certification_lines or [], document_id)

    if not identity["headline"] and work_experience:
        first_role = work_experience[0]
        identity["headline"] = " · ".join(
            part for part in (first_role.get("title"), first_role.get("organization")) if part
        ) or None

    if not identity["summary"]:
        summary_candidates = [item.get("summary") for item in work_experience[:2]] + [item.get("summary") for item in projects[:2]]
        identity["summary"] = next((candidate for candidate in summary_candidates if candidate), None)

    insights = {
        "identity": identity,
        "skills": skills,
        "public_profiles": public_profiles,
        "education": education,
        "work_experience": work_experience,
        "projects": projects,
        "certifications": certifications,
    }
    return _normalize_overview_data(insights)


def llm_extract_profile_insights(text: str, filename: str, document_id: str, settings: Settings) -> dict[str, Any]:
    client = create_settings_client(settings)
    prompt_text = text[:14000]

    response = client.chat.completions.create(
        model=settings.openai_model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract structured resume/profile information from evidence. "
                    "Use only details explicitly supported by the text. "
                    "Return JSON with keys: identity, skills, skill_details, public_profiles, addresses, photos, "
                    "education, work_experience, projects, awards_achievements, certificates, certifications, courses, compensation. "
                    "identity must include full_name, name {prefix, first_name, middle_name, last_name, preferred_name}, "
                    "headline, summary, date_of_birth, location, emails, email_addresses, phones. "
                    "email_addresses items use label and email. public_profiles items use site_name, label, title, url. "
                    "addresses items use country, state_province, city, zip_code, local_area, street_address, "
                    "room_flat_floor, building_number, residence_start_date, residence_end_date, nearby_landmark. "
                    "skill_details items use name, details, proficiency_out_of_10. "
                    "For work_experience use company_name, organization, title, roles, location, start_date, end_date, "
                    "is_current, expected_end_date, notice_period, summary, description, highlights, awards_achievements, certificates, certifications. "
                    "For education use institute_name, university_name, institution, degree, degree_type, diploma, "
                    "field_of_study, specialization, attendance_mode, location, start_date, end_date, summary, awards_achievements, certificates, certifications. "
                    "For projects use name, project_owners, project_site, start_date, end_date, is_current, description, summary, "
                    "skills, technologies, links, images, awards_achievements, certificates, certifications, organization, is_self_owned. "
                    "For awards_achievements/certificates/certifications/courses use name, link, date, given_by, issuer, valid_from, valid_until, details, credential_id. "
                    "For compensation use label, currency, fixed_amount, variable_amount, esops, joining_bonus, start_date, end_date, expected, notes. "
                    "Do not invent values. Use empty arrays when absent."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "filename": filename,
                        "document_id": document_id,
                        "text": prompt_text,
                    }
                ),
            },
        ],
    )

    content = response.choices[0].message.content or "{}"
    parsed = json.loads(content)
    normalized = _normalize_overview_data(parsed)

    for key in ("education", "work_experience", "projects", "certifications"):
        for item in normalized[key]:
            item["source_document_ids"] = _unique_strings([*item.get("source_document_ids", []), document_id])

    return normalized


def extract_document_profile_insights(
    document: Document,
    settings: Settings,
    parser_backend: str | None = None,
) -> tuple[dict[str, Any], str, list[str], dict[str, Any]]:
    warnings: list[str] = []
    diagnostics: dict[str, Any] = {}
    resolved_backend = resolve_resume_parser_backend(
        settings,
        requested_backend=parser_backend,
        document=document,
    )

    try:
        insights, mode, parser_warnings, diagnostics, backend = parse_resume_with_backend(
            document,
            settings,
            requested_backend=parser_backend,
        )
        warnings.extend(parser_warnings)
        diagnostics["parser_backend"] = backend
        return _normalize_overview_data(insights), mode, warnings, diagnostics
    except ValueError:
        raise
    except Exception as exc:
        warnings.append(
            f"Structured resume parser failed with {exc.__class__.__name__}; falling back to the legacy extractor."
        )

    mode = "heuristic"

    if settings.enable_llm_extractor and client_available(settings):
        try:
            insights = llm_extract_profile_insights(
                text=document.extracted_text,
                filename=document.filename,
                document_id=document.id,
                settings=settings,
            )
            mode = "llm"
            diagnostics = {
                "parser_backend": resolved_backend,
                "layout": {"parser": document.parse_metadata.get("parser")},
                "validation": {
                    "score": 55,
                    "status": "legacy",
                    "warnings": ["Legacy document-wide LLM extraction was used as a fallback."],
                    "checks": [],
                    "detected_sections": {},
                },
            }
            return insights, mode, warnings, diagnostics
        except Exception as exc:
            warnings.append(f"Structured LLM profile extraction failed with {exc.__class__.__name__}; heuristic extraction was used instead.")

    insights = heuristic_extract_profile_insights(
        text=document.extracted_text,
        filename=document.filename,
        document_id=document.id,
    )
    diagnostics = {
        "parser_backend": resolved_backend,
        "layout": {"parser": document.parse_metadata.get("parser")},
        "validation": {
            "score": 40,
            "status": "legacy",
            "warnings": ["Legacy heuristic extraction was used as a fallback."],
            "checks": [],
            "detected_sections": {},
        },
    }
    return insights, mode, warnings, diagnostics


def _identity_score(identity: dict[str, Any]) -> int:
    score = 0
    if identity.get("full_name"):
        score += 4
    if identity.get("headline"):
        score += 3
    if identity.get("summary"):
        score += 3
    if identity.get("location"):
        score += 1
    score += min(2, len(identity.get("emails", [])))
    score += min(2, len(identity.get("phones", [])))
    return score


def _pick_identity_text(existing: str | None, candidate: str | None, *, field: str) -> str | None:
    if not candidate:
        return existing
    if not existing:
        return candidate

    def score(value: str) -> tuple[int, int]:
        normalized = _clean_line(value)
        if field == "full_name":
            return (3 if _looks_like_name(normalized) else 1, -len(normalized))
        if field == "headline":
            return (
                3 if ROLE_PATTERN.search(normalized) else 1,
                len(normalized),
            )
        if field == "summary":
            return (
                3 if len(normalized) >= 60 else 1,
                len(normalized),
            )
        if field == "location":
            return (
                3 if LOCATION_PATTERN.search(normalized) or "," in normalized else 1,
                len(normalized),
            )
        return (1, len(normalized))

    return candidate if score(candidate) > score(existing) else existing


def _pick_scored_text(values: list[tuple[str, float]]) -> str | None:
    cleaned = [(value, score) for value, score in values if _normalize_text_field(value)]
    if not cleaned:
        return None
    cleaned.sort(key=lambda item: (item[1], len(_normalize_text_field(item[0]) or "")), reverse=True)
    return _normalize_text_field(cleaned[0][0])


def _merge_identity(target: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    merged = _normalize_identity(target)
    normalized_source = _normalize_identity(source)
    for field in ("full_name", "headline", "summary", "current_position", "target_headline", "date_of_birth", "location"):
        merged[field] = _pick_identity_text(merged.get(field), normalized_source.get(field), field=field)
    merged["name"] = {
        key: _pick_identity_text(merged.get("name", {}).get(key), normalized_source.get("name", {}).get(key), field="name")
        for key in ("prefix", "first_name", "middle_name", "last_name", "preferred_name")
    }
    merged["email_addresses"] = _normalize_email_addresses([*merged.get("email_addresses", []), *normalized_source.get("email_addresses", [])])
    merged["emails"] = _unique_strings([*merged.get("emails", []), *normalized_source.get("emails", [])])
    merged["phones"] = _unique_strings([*merged.get("phones", []), *normalized_source.get("phones", [])])
    return merged


def _merge_item_dict(target: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    merged = dict(target)
    for field in (
        "title", "organization", "company_name", "institution", "institute_name", "university_name",
        "degree", "degree_type", "diploma", "field_of_study", "specialization", "name", "issuer",
        "given_by", "link", "location", "attendance_mode", "start_date", "end_date", "date",
        "valid_from", "valid_until", "expected_end_date", "notice_period", "credential_id",
        "project_owner", "project_site", "details",
    ):
        if not merged.get(field) and source.get(field):
            merged[field] = source[field]
    if source.get("location") and (
        not merged.get("location") or len(str(source["location"])) > len(str(merged.get("location") or ""))
    ):
        merged["location"] = source["location"]
    for field in ("is_current", "is_self_owned"):
        if merged.get(field) is None and source.get(field) is not None:
            merged[field] = source[field]
    if source.get("summary") and (not merged.get("summary") or len(source["summary"]) > len(merged["summary"])):
        merged["summary"] = source["summary"]
    if source.get("description") and (not merged.get("description") or len(source["description"]) > len(merged["description"])):
        merged["description"] = source["description"]
    merged["technologies"] = _unique_strings([*merged.get("technologies", []), *source.get("technologies", [])])
    merged["skills"] = _unique_strings([*merged.get("skills", []), *source.get("skills", [])])
    merged["roles"] = _unique_strings([*merged.get("roles", []), *source.get("roles", [])])
    merged["highlights"] = _unique_strings([*merged.get("highlights", []), *source.get("highlights", [])])
    merged["project_owners"] = _unique_strings([*merged.get("project_owners", []), *source.get("project_owners", [])])
    merged["awards_achievements"] = _normalize_named_records([*merged.get("awards_achievements", []), *source.get("awards_achievements", [])], default_type="award_achievement")
    merged["certificates"] = _normalize_named_records([*merged.get("certificates", []), *source.get("certificates", [])], default_type="certificate")
    merged["certifications"] = _normalize_named_records([*merged.get("certifications", []), *source.get("certifications", [])], default_type="certification")
    merged["images"] = _normalize_photos([*merged.get("images", []), *source.get("images", [])])
    merged["links"] = _unique_strings([*merged.get("links", []), *source.get("links", [])])
    merged["source_document_ids"] = _unique_strings([*merged.get("source_document_ids", []), *source.get("source_document_ids", [])])
    return merged


_MONTH_LOOKUP = {
    "jan": "01",
    "january": "01",
    "feb": "02",
    "february": "02",
    "mar": "03",
    "march": "03",
    "apr": "04",
    "april": "04",
    "may": "05",
    "jun": "06",
    "june": "06",
    "jul": "07",
    "july": "07",
    "aug": "08",
    "august": "08",
    "sep": "09",
    "sept": "09",
    "september": "09",
    "oct": "10",
    "october": "10",
    "nov": "11",
    "november": "11",
    "dec": "12",
    "december": "12",
}


def _normalized_work_text(value: Any) -> str:
    cleaned = (_normalize_text_field(value) or "").lower()
    cleaned = cleaned.replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def _normalized_work_date(value: Any) -> str:
    cleaned = (_normalize_text_field(value) or "").lower()
    if not cleaned:
        return ""
    year_match = re.search(r"(?:19|20)\d{2}", cleaned)
    if not year_match:
        return cleaned
    month_match = re.search(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b", cleaned)
    if month_match:
        return f"{year_match.group(0)}-{_MONTH_LOOKUP[month_match.group(1)[:3]]}"
    return year_match.group(0)


def _work_item_key(item: dict[str, Any]) -> str:
    key_parts = [
        _normalized_work_text(item.get("title")),
        _normalized_work_text(item.get("organization") or item.get("company_name")),
        _normalized_work_date(item.get("start_date")),
        _normalized_work_date(item.get("end_date")),
    ]
    return "|".join(part for part in key_parts if part)


def _merge_item_collection(items: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    merged_by_key: dict[str, dict[str, Any]] = {}
    for item in items:
        if kind == "education":
            key_parts = [
                item.get("institution") or item.get("institute_name") or item.get("university_name"),
                item.get("degree") or item.get("diploma"),
                item.get("field_of_study") or item.get("specialization"),
            ]
        elif kind == "work_experience":
            key_parts = []
            key = _work_item_key(item)
        elif kind == "projects":
            key_parts = [item.get("name"), item.get("summary") or item.get("description")]
        else:
            key_parts = [item.get("name"), item.get("issuer"), item.get("credential_id")]
        if kind != "work_experience":
            key = "|".join((part or "").lower() for part in key_parts if part)
        if not key:
            key = json.dumps(item, sort_keys=True).lower()
        existing = merged_by_key.get(key)
        merged_by_key[key] = _merge_item_dict(existing or {}, item) if existing else dict(item)
    return list(merged_by_key.values())


def rebuild_profile_overview(session: Session, profile: Profile, settings: Settings) -> dict[str, Any]:
    documents = list(
        session.scalars(
            select(Document)
            .where(Document.profile_id == profile.id)
            .order_by(Document.created_at.asc())
        ).all()
    )

    auto = _default_overview_data()
    collected_education: list[dict[str, Any]] = []
    collected_work: list[dict[str, Any]] = []
    collected_projects: list[dict[str, Any]] = []
    collected_awards: list[dict[str, Any]] = []
    collected_certificates: list[dict[str, Any]] = []
    collected_certifications: list[dict[str, Any]] = []
    collected_courses: list[dict[str, Any]] = []
    collected_compensation: list[dict[str, Any]] = []
    focus_scores: dict[str, float] = defaultdict(float)
    mode_summaries: dict[str, list[tuple[str, float]]] = defaultdict(list)

    merged_identity = _default_identity()

    for document in documents:
        parse_metadata = dict(document.parse_metadata or {})
        insights = parse_metadata.get("profile_insights")
        if not isinstance(insights, dict):
            insights, extraction_mode, warnings, diagnostics = extract_document_profile_insights(document, settings)
            parse_metadata["profile_insights"] = insights
            parse_metadata["profile_extraction_mode"] = extraction_mode
            parse_metadata["profile_extraction_warnings"] = warnings
            parse_metadata["profile_validation"] = diagnostics.get("validation", {})
            parse_metadata["profile_parser_diagnostics"] = diagnostics
            document.parse_metadata = parse_metadata
        normalized = _normalize_overview_data(insights)
        document_focus = _normalize_text_field(parse_metadata.get("profile_focus")) or infer_profile_focus(normalized, document.filename)
        document_role = _normalize_text_field(parse_metadata.get("document_role")) or infer_document_role(normalized, document.filename)
        source_quality = float(parse_metadata.get("source_quality") or annotate_document_profile_metadata(document, normalized)["source_quality"])
        focus_scores[document_focus] += source_quality

        merged_identity = _merge_identity(merged_identity, normalized["identity"])
        if normalized["identity"].get("summary"):
            mode_summaries[document_focus].append((normalized["identity"]["summary"], source_quality))
            mode_summaries["master"].append((normalized["identity"]["summary"], source_quality))

        auto["skills"] = _unique_strings([*auto["skills"], *normalized["skills"]])
        auto["skill_details"] = _normalize_skill_details([*auto["skill_details"], *normalized["skill_details"]])
        auto["public_profiles"] = _unique_links([*auto["public_profiles"], *normalized["public_profiles"]])
        auto["addresses"] = _normalize_addresses([*auto["addresses"], *normalized["addresses"]])
        auto["photos"] = _normalize_photos([*auto["photos"], *normalized["photos"]])
        collected_education.extend(normalized["education"])
        collected_work.extend(normalized["work_experience"])
        collected_projects.extend(normalized["projects"])
        collected_awards.extend(normalized["awards_achievements"])
        collected_certificates.extend(normalized["certificates"])
        collected_certifications.extend(normalized["certifications"])
        collected_courses.extend(normalized["courses"])
        collected_compensation.extend(normalized["compensation"])
        auto["source_documents"].append(
            {
                "document_id": document.id,
                "filename": document.filename,
                "created_at": document.created_at.isoformat() if document.created_at else None,
                "document_role": document_role,
                "profile_focus": document_focus,
                "source_quality": source_quality,
                "signals": [
                    key
                    for key in (
                        "identity", "skills", "skill_details", "public_profiles", "addresses", "photos",
                        "education", "work_experience", "projects", "awards_achievements",
                        "certificates", "certifications", "courses", "compensation",
                    )
                    if (normalized["identity"] if key == "identity" else normalized.get(key))
                    and (
                        key != "identity"
                        or any(normalized["identity"].get(field) for field in ("full_name", "headline", "summary", "emails", "phones"))
                    )
                ],
            }
        )

    auto["identity"] = merged_identity
    auto["education"] = _merge_item_collection(collected_education, "education")
    auto["work_experience"] = _merge_item_collection(collected_work, "work_experience")
    auto["projects"] = _merge_item_collection(collected_projects, "projects")
    auto["awards_achievements"] = _normalize_named_records(collected_awards, default_type="award_achievement")
    auto["certificates"] = _normalize_named_records(collected_certificates, default_type="certificate")
    auto["certifications"] = _merge_item_collection(collected_certifications, "certifications")
    auto["courses"] = _normalize_named_records(collected_courses, default_type="course")
    auto["compensation"] = _normalize_compensation(collected_compensation)
    auto["profile_focus"] = max(focus_scores.items(), key=lambda item: item[1])[0] if focus_scores else None
    auto["mode_summaries"] = {
        mode: _pick_identity_text(None, _pick_scored_text(candidates), field="summary")
        for mode, candidates in mode_summaries.items()
        if _pick_scored_text(candidates)
    }
    if auto["profile_focus"] and auto["mode_summaries"].get(auto["profile_focus"]):
        auto["identity"]["summary"] = auto["mode_summaries"][auto["profile_focus"]]
    auto["auto_updated_at"] = dt.datetime.now(dt.UTC).isoformat()

    container = _normalize_profile_container(profile.profile_data)
    container["auto"] = auto
    profile.profile_data = container
    profile.updated_at = dt.datetime.now(dt.UTC)
    session.flush()

    return profile_overview_payload(profile, profile.user)


def update_manual_profile_overrides(
    session: Session,
    profile: Profile,
    *,
    identity: dict[str, Any] | None = None,
    skills: list[str] | None = None,
    public_profiles: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    container = _normalize_profile_container(profile.profile_data)
    manual = dict(container["manual"])

    if identity is not None:
        manual["identity"] = _normalize_identity(identity)
    if skills is not None:
        manual["skills"] = _unique_strings(skills)
    if public_profiles is not None:
        manual["public_profiles"] = _unique_links(public_profiles)

    container["manual"] = manual
    profile.profile_data = container
    profile.updated_at = dt.datetime.now(dt.UTC)
    session.commit()
    session.refresh(profile)
    return profile_overview_payload(profile, profile.user)


def reset_manual_profile_overrides(session: Session, profile: Profile) -> dict[str, Any]:
    container = _normalize_profile_container(profile.profile_data)
    container["manual"] = {}
    profile.profile_data = container
    profile.updated_at = dt.datetime.now(dt.UTC)
    session.commit()
    session.refresh(profile)
    return profile_overview_payload(profile, profile.user)
