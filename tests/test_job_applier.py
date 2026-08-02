import asyncio
import base64
import json
from pathlib import Path

import httpx
import pytest

import app.main as main_module
from app.config import Settings
from app.db import session_scope
from app.main import create_app
from app.models import JobApplication, Profile
from app.services import job_applier


# --- Pure logic: answer sheet + LLM action parsing (no Playwright, no DB) ---


def test_build_answer_sheet_pulls_identity_and_sections() -> None:
    profile = Profile(
        id="profile-1",
        name="Test Profile",
        profile_data={
            "canonical": {
                "identity": {
                    "full_name": "Divyesh Vishwakarma",
                    "headline": "Backend Engineer",
                    "summary": None,
                    "current_position": None,
                    "target_headline": None,
                    "location": "Bengaluru, India",
                    "emails": ["divyesh@example.com"],
                    "phones": ["+91 98765 43210"],
                },
                "skills": ["Python", "FastAPI"],
                "public_profiles": [],
                "education": [],
                "work_experience": [{"organization": "Neuralit", "title": "Engineer"}],
                "projects": [],
                "certifications": [],
                "profile_focus": None,
                "profile_view": None,
                "available_views": [],
                "mode_summaries": {},
                "source_documents": [],
                "auto_updated_at": None,
            },
            "auto": {},
            "compiled_views": {},
            "manual": {},
        },
    )

    answer_sheet = job_applier.build_answer_sheet(profile)

    assert answer_sheet["full_name"] == "Divyesh Vishwakarma"
    assert answer_sheet["location"] == "Bengaluru, India"
    assert answer_sheet["emails"] == ["divyesh@example.com"]
    assert answer_sheet["skills"] == ["Python", "FastAPI"]
    assert len(answer_sheet["work_experience"]) == 1
    assert answer_sheet["work_experience"][0]["organization"] == "Neuralit"
    assert answer_sheet["work_experience"][0]["title"] == "Engineer"


def test_build_answer_sheet_defaults_to_empty_profile() -> None:
    profile = Profile(id="profile-2", name="Empty Profile", profile_data={})

    answer_sheet = job_applier.build_answer_sheet(profile)

    assert answer_sheet["full_name"] is None
    assert answer_sheet["skills"] == []
    assert answer_sheet["work_experience"] == []


@pytest.mark.parametrize(
    "raw_content",
    [
        '{"action": "fill", "index": 3, "value": "Divyesh Vishwakarma"}',
        '{"action": "fill_from_profile", "index": 3, "profile_field": "full_name"}',
        '{"action": "select", "index": 5, "value": "United States"}',
        '{"action": "click", "index": 8}',
        '{"action": "upload_resume", "index": 12}',
        '{"action": "need_human", "reason": "CAPTCHA on screen."}',
        '{"action": "ready_to_submit", "submit_index": 20}',
    ],
)
def test_parse_agent_action_accepts_valid_actions(raw_content: str) -> None:
    action = job_applier.parse_agent_action(raw_content)
    assert action["action"] in job_applier.ALLOWED_ACTIONS


def test_parse_agent_action_defaults_reason_when_missing() -> None:
    action = job_applier.parse_agent_action('{"action": "need_human"}')
    assert action["reason"]


def test_parse_agent_action_passes_through_reasoning_field() -> None:
    action = job_applier.parse_agent_action(
        '{"reasoning": "The email field is empty and matches the profile email.", '
        '"action": "fill", "index": 1, "value": "a@example.com"}'
    )
    assert action["reasoning"] == "The email field is empty and matches the profile email."


def test_extract_step_hint_finds_step_of_pattern() -> None:
    assert job_applier.extract_step_hint("My Information\nstep 1 of 6\nFirst Name*") == "step 1 of 6"


def test_extract_step_hint_returns_none_when_absent() -> None:
    assert job_applier.extract_step_hint("Just a plain page with no step indicator.") is None
    assert job_applier.extract_step_hint(None) is None
    assert job_applier.extract_step_hint("") is None


def test_summarize_progress_splits_required_fields_by_fill_state() -> None:
    page_state = {
        "pageTextSample": "current step 2 of 6",
        "elements": [
            {"index": 0, "tag": "input", "label": "First Name", "required": True, "value": "Divyesh"},
            {"index": 1, "tag": "input", "label": "Last Name", "required": True, "value": ""},
            {"index": 2, "tag": "input", "label": "Middle Name", "required": False, "value": ""},
        ],
    }
    progress = job_applier.summarize_progress(page_state)
    assert progress["step_hint"] == "step 2 of 6"
    assert progress["required_fields_filled"] == ["First Name"]
    assert progress["required_fields_still_empty"] == ["Last Name"]


def test_summarize_progress_ignores_step_hint_when_page_has_no_form_controls() -> None:
    # A page that's all buttons (a job listings feed, say) can still contain unrelated "step N
    # of M" text somewhere (an ad, a profile-completion nudge) - it must not be trusted as a
    # real wizard step when there's no actual form control on the page to back it up.
    page_state = {
        "pageTextSample": "Complete your profile: step 1 of 6 to unlock more features!",
        "elements": [
            {"index": 0, "tag": "button", "label": "Save", "required": False, "value": None},
            {"index": 1, "tag": "button", "label": "Share", "required": False, "value": None},
        ],
    }
    progress = job_applier.summarize_progress(page_state)
    assert progress["step_hint"] is None


def test_looks_like_a_listing_page_detects_repeated_labels() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "button", "label": "Save"},
            {"index": 1, "tag": "button", "label": "Save"},
            {"index": 2, "tag": "button", "label": "Save"},
            {"index": 3, "tag": "input", "label": "Search"},
        ]
    }
    assert job_applier.looks_like_a_listing_page(page_state) is True


def test_looks_like_a_listing_page_false_for_a_normal_form() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "input", "label": "First Name"},
            {"index": 1, "tag": "input", "label": "Last Name"},
            {"index": 2, "tag": "input", "label": "Email"},
            {"index": 3, "tag": "button", "label": "Save and Continue"},
        ]
    }
    assert job_applier.looks_like_a_listing_page(page_state) is False


def test_looks_like_a_listing_page_ignores_two_repeats() -> None:
    # Below the threshold - e.g. a form with two "Remove" buttons for two dynamic list entries
    # shouldn't be mistaken for a listings feed.
    page_state = {
        "elements": [
            {"index": 0, "tag": "button", "label": "Remove"},
            {"index": 1, "tag": "button", "label": "Remove"},
        ]
    }
    assert job_applier.looks_like_a_listing_page(page_state) is False


def test_looks_like_a_listing_page_detects_varying_per_card_labels() -> None:
    # Regression: real accessible labels embed the job title in the middle ("Dismiss Python
    # Developer job", "Dismiss Full Stack Developer job", ...), so they never match as identical
    # strings even though they're clearly the same repeated per-card action.
    page_state = {
        "elements": [
            {"index": 0, "tag": "button", "label": "Dismiss Python Developer job"},
            {"index": 1, "tag": "button", "label": "Dismiss Full Stack Developer job"},
            {"index": 2, "tag": "button", "label": "Dismiss Senior Software Engineer job"},
            {"index": 3, "tag": "input", "label": "First Name"},
        ]
    }
    assert job_applier.looks_like_a_listing_page(page_state) is True


def test_looks_like_a_listing_page_does_not_flag_a_legitimate_multi_entry_form() -> None:
    # "Remove" is not a listing/feed action verb (unlike Dismiss/Save/Apply/Share), so three
    # "Remove work experience" buttons in a real multi-entry form section must NOT trip this -
    # that's the opposite of a listings page and needs to stay actionable.
    page_state = {
        "elements": [
            {"index": 0, "tag": "button", "label": "Remove work experience 1"},
            {"index": 1, "tag": "button", "label": "Remove work experience 2"},
            {"index": 2, "tag": "button", "label": "Remove work experience 3"},
        ]
    }
    assert job_applier.looks_like_a_listing_page(page_state) is False


def test_build_agent_messages_includes_progress_and_excludes_raw_text_sample() -> None:
    page_state = {
        "url": "https://example.com",
        "pageTextSample": "step 1 of 6 " + ("x" * 4000),
        "elements": [{"index": 0, "tag": "input", "label": "Email", "required": True, "value": ""}],
    }
    messages = job_applier.build_agent_messages(
        page_state=page_state, answer_sheet={}, resume_available=True, step_log=[]
    )
    user_content = messages[1]["content"]
    assert '"step_hint": "step 1 of 6"' in user_content
    assert "xxxx" not in user_content  # the raw 4000-char sample must not be forwarded verbatim


def test_build_agent_messages_is_plain_text_without_a_screenshot() -> None:
    page_state = {"url": "https://example.com", "elements": []}
    messages = job_applier.build_agent_messages(
        page_state=page_state, answer_sheet={}, resume_available=True, step_log=[]
    )
    assert isinstance(messages[1]["content"], str)


def test_build_agent_messages_builds_multimodal_content_with_a_screenshot() -> None:
    page_state = {"url": "https://example.com", "elements": []}
    messages = job_applier.build_agent_messages(
        page_state=page_state,
        answer_sheet={},
        resume_available=True,
        step_log=[],
        screenshot_base64="ZmFrZWltYWdlYnl0ZXM=",
    )
    content = messages[1]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,ZmFrZWltYWdlYnl0ZXM="},
    }


def test_redact_messages_for_log_replaces_image_data_keeps_text() -> None:
    messages = [
        {"role": "system", "content": "You are an agent."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": '{"page": {"elements": []}}'},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + ("A" * 5000)}},
            ],
        },
    ]
    redacted = job_applier.redact_messages_for_log(messages)
    assert redacted[0] == {"role": "system", "content": "You are an agent."}
    user_content = redacted[1]["content"]
    assert user_content[0] == {"type": "text", "text": '{"page": {"elements": []}}'}
    assert "AAAA" not in json.dumps(user_content[1])
    assert user_content[1]["type"] == "image_url"


def test_redact_messages_for_log_leaves_plain_text_messages_alone() -> None:
    messages = [{"role": "system", "content": "hi"}, {"role": "user", "content": "plain text prompt"}]
    assert job_applier.redact_messages_for_log(messages) == messages


def test_record_llm_exchange_writes_one_jsonl_line_per_call(tmp_path: Path) -> None:
    log_path = tmp_path / "llm-log.jsonl"

    job_applier.record_llm_exchange(
        str(log_path),
        application_id="app-1",
        model="qwen3-vl:8b",
        messages=[{"role": "user", "content": "hello"}],
        raw_response='{"action": "click", "index": 0}',
        duration_s=1.234,
        parsed_action={"action": "click", "index": 0},
        parse_error=None,
    )
    job_applier.record_llm_exchange(
        str(log_path),
        application_id="app-1",
        model="qwen3-vl:8b",
        messages=[{"role": "user", "content": "hello again"}],
        raw_response="not json",
        duration_s=0.5,
        parsed_action=None,
        parse_error="Model response was not valid JSON",
    )

    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["application_id"] == "app-1"
    assert first["model"] == "qwen3-vl:8b"
    assert first["parsed_action"] == {"action": "click", "index": 0}
    assert first["parse_error"] is None
    second = json.loads(lines[1])
    assert second["parsed_action"] is None
    assert second["parse_error"] == "Model response was not valid JSON"


def test_record_llm_exchange_creates_parent_directories(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "dir" / "llm-log.jsonl"
    job_applier.record_llm_exchange(
        str(log_path),
        application_id="app-1",
        model="qwen3.5:latest",
        messages=[],
        raw_response="{}",
        duration_s=0.1,
        parsed_action=None,
        parse_error=None,
    )
    assert log_path.exists()


def test_with_model_reasoning_appends_when_present() -> None:
    detail = job_applier._with_model_reasoning("Clicked <button> 'Apply'", {"reasoning": "It's the only CTA."})
    assert detail == "Clicked <button> 'Apply' (reasoning: It's the only CTA.)"


def test_with_model_reasoning_leaves_detail_alone_when_absent() -> None:
    assert job_applier._with_model_reasoning("Clicked <button> 'Apply'", {}) == "Clicked <button> 'Apply'"


def test_page_signature_unchanged_for_identical_state() -> None:
    state = {
        "url": "https://example.com/apply",
        "elements": [{"tag": "button", "type": None, "name": None, "label": "Apply", "value": None}],
    }
    assert job_applier._page_signature(state) == job_applier._page_signature(state)


def test_page_signature_changes_when_a_field_value_changes() -> None:
    before = {
        "url": "https://example.com/apply",
        "elements": [{"tag": "input", "type": "text", "name": "email", "label": "Email", "value": ""}],
    }
    after = {
        "url": "https://example.com/apply",
        "elements": [
            {"tag": "input", "type": "text", "name": "email", "label": "Email", "value": "a@example.com"}
        ],
    }
    assert job_applier._page_signature(before) != job_applier._page_signature(after)


def test_find_unique_apply_button_returns_the_only_candidate() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "input", "type": "text", "label": "Email"},
            {"index": 1, "tag": "button", "type": None, "label": "Easy Apply"},
            {"index": 2, "tag": "button", "type": None, "label": "Save"},
        ]
    }
    assert job_applier.find_unique_apply_button(page_state) == 1


def test_find_unique_apply_button_ignores_already_applied_badge() -> None:
    page_state = {"elements": [{"index": 0, "tag": "button", "type": None, "label": "Applied"}]}
    assert job_applier.find_unique_apply_button(page_state) is None


def test_find_unique_apply_button_returns_none_when_ambiguous() -> None:
    # A job search results page can show one "Apply" button per listing - don't guess.
    page_state = {
        "elements": [
            {"index": 0, "tag": "button", "type": None, "label": "Apply"},
            {"index": 1, "tag": "button", "type": None, "label": "Easy Apply"},
        ]
    }
    assert job_applier.find_unique_apply_button(page_state) is None


def test_find_unique_apply_button_returns_none_when_no_match() -> None:
    page_state = {"elements": [{"index": 0, "tag": "input", "type": "text", "label": "Email"}]}
    assert job_applier.find_unique_apply_button(page_state) is None


class _FakePage:
    def __init__(self, closed: bool = False) -> None:
        self._closed = closed

    def is_closed(self) -> bool:
        return self._closed


class _FakeContext:
    def __init__(self, pages: list) -> None:
        self.pages = pages


def test_select_active_page_stays_put_when_no_new_tab() -> None:
    page = _FakePage()
    context = _FakeContext([page])
    assert job_applier._select_active_page(context, page) is page


def test_select_active_page_follows_newly_opened_tab() -> None:
    original = _FakePage()
    new_tab = _FakePage()
    context = _FakeContext([original, new_tab])
    assert job_applier._select_active_page(context, original) is new_tab


def test_select_active_page_ignores_closed_tabs() -> None:
    original = _FakePage()
    closed_tab = _FakePage(closed=True)
    context = _FakeContext([original, closed_tab])
    assert job_applier._select_active_page(context, original) is original


def test_strip_flow_exit_elements_removes_back_to_job_posting() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "a", "label": "Back to Job Posting"},
            {"index": 1, "tag": "input", "label": "First Name"},
        ]
    }
    stripped = job_applier.strip_flow_exit_elements(page_state)
    assert [el["index"] for el in stripped["elements"]] == [1]


def test_strip_flow_exit_elements_removes_exact_settings_button() -> None:
    page_state = {"elements": [{"index": 0, "tag": "button", "label": "Settings"}]}
    stripped = job_applier.strip_flow_exit_elements(page_state)
    assert stripped["elements"] == []


def test_strip_flow_exit_elements_keeps_notification_settings_field() -> None:
    # Anchored match: a real form field like "Notification Settings" must survive even though
    # it contains the word "settings" - only an exact account-settings button is excluded.
    page_state = {"elements": [{"index": 0, "tag": "select", "label": "Notification Settings"}]}
    stripped = job_applier.strip_flow_exit_elements(page_state)
    assert [el["index"] for el in stripped["elements"]] == [0]


def test_describe_element_includes_tag_and_label() -> None:
    page_state = {"elements": [{"index": 0, "tag": "button", "label": "Settings"}]}
    assert job_applier._describe_element(page_state, 0) == "<button> 'Settings'"


def test_describe_element_falls_back_when_not_found() -> None:
    assert job_applier._describe_element({"elements": []}, 5) == "element 5"
    assert job_applier._describe_element(None, 5) == "element 5"


def test_strip_flow_exit_elements_removes_workday_portal_chrome() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "a", "label": "Candidate Home"},
            {"index": 1, "tag": "a", "label": "Search for Jobs"},
            {"index": 2, "tag": "button", "label": "Sign Out"},
            {"index": 3, "tag": "input", "label": "First Name"},
        ]
    }
    stripped = job_applier.strip_flow_exit_elements(page_state)
    assert [el["index"] for el in stripped["elements"]] == [3]


def test_strip_flow_exit_elements_leaves_unrelated_elements_alone() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "input", "label": "First Name"},
            {"index": 1, "tag": "button", "label": "Save and Continue"},
        ]
    }
    stripped = job_applier.strip_flow_exit_elements(page_state)
    assert stripped is page_state  # unchanged input returned as-is when nothing matched


def test_find_known_field_to_fill_matches_email_to_empty_field() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "input", "label": "Email Address", "value": ""},
            {"index": 1, "tag": "input", "label": "First Name", "value": ""},
        ]
    }
    answer_sheet = {"emails": ["a@example.com"], "phones": [], "full_name": ""}
    assert job_applier.find_known_field_to_fill(page_state, answer_sheet) == (0, "a@example.com")


def test_find_known_field_to_fill_skips_already_filled_field() -> None:
    page_state = {"elements": [{"index": 0, "tag": "input", "label": "Email Address", "value": "existing@x.com"}]}
    answer_sheet = {"emails": ["a@example.com"], "phones": [], "full_name": ""}
    assert job_applier.find_known_field_to_fill(page_state, answer_sheet) is None


def test_find_known_field_to_fill_skips_ambiguous_matches() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "input", "label": "Email Address", "value": ""},
            {"index": 1, "tag": "input", "label": "Confirm Email Address", "value": ""},
        ]
    }
    answer_sheet = {"emails": ["a@example.com"], "phones": [], "full_name": ""}
    assert job_applier.find_known_field_to_fill(page_state, answer_sheet) is None


def test_find_known_field_to_fill_splits_full_name_for_first_and_last() -> None:
    page_state = {
        "elements": [
            {"index": 0, "tag": "input", "label": "First Name", "value": ""},
            {"index": 1, "tag": "input", "label": "Family Name", "value": ""},
        ]
    }
    answer_sheet = {"emails": [], "phones": [], "full_name": "Divyesh Vishwakarma"}
    # Only one field is matched and filled per call - first_name is checked before last_name.
    assert job_applier.find_known_field_to_fill(page_state, answer_sheet) == (0, "Divyesh")


def test_find_known_field_to_fill_matches_a_combined_full_name_field() -> None:
    page_state = {"elements": [{"index": 0, "tag": "input", "label": "Full Name", "value": ""}]}
    answer_sheet = {"emails": [], "phones": [], "full_name": "Divyesh Vishwakarma"}
    assert job_applier.find_known_field_to_fill(page_state, answer_sheet) == (0, "Divyesh Vishwakarma")


def test_build_profile_field_lookup_includes_names_and_contact_info() -> None:
    answer_sheet = {
        "full_name": "Divyesh Vishwakarma",
        "headline": "Backend Engineer",
        "emails": ["divyesh@example.com"],
        "phones": ["+91 99999 99999"],
        "location": "Mumbai, India",
        "public_profiles": [
            {"label": "LinkedIn", "url": "https://linkedin.com/in/divyesh"},
            {"label": "GitHub", "url": "https://github.com/divyesh"},
            {"label": "Portfolio", "url": "https://divyesh.dev"},
        ],
    }
    lookup = job_applier.build_profile_field_lookup(answer_sheet)
    assert lookup["full_name"] == "Divyesh Vishwakarma"
    assert lookup["first_name"] == "Divyesh"
    assert lookup["last_name"] == "Vishwakarma"
    assert lookup["headline"] == "Backend Engineer"
    assert lookup["email"] == "divyesh@example.com"
    assert lookup["phone"] == "+91 99999 99999"
    assert lookup["location"] == "Mumbai, India"
    assert lookup["linkedin_url"] == "https://linkedin.com/in/divyesh"
    assert lookup["github_url"] == "https://github.com/divyesh"
    assert lookup["portfolio_url"] == "https://divyesh.dev"


def test_build_profile_field_lookup_omits_missing_fields() -> None:
    lookup = job_applier.build_profile_field_lookup({"full_name": "", "emails": [], "phones": []})
    assert lookup == {}


def test_build_agent_messages_includes_profile_fields() -> None:
    page_state = {"url": "https://example.com", "elements": []}
    messages = job_applier.build_agent_messages(
        page_state=page_state,
        answer_sheet={"full_name": "Divyesh Vishwakarma", "emails": [], "phones": []},
        resume_available=True,
        step_log=[],
    )
    user_content = messages[1]["content"]
    assert '"full_name": "Divyesh Vishwakarma"' in user_content
    assert '"profile_fields"' in user_content


def test_reject_fill_reason_blocks_overwriting_a_different_existing_value() -> None:
    reason = job_applier.reject_fill_reason("divyesh1099@gmail.com", "123 Main St, Anytown, USA")
    assert reason is not None
    assert "already has a value" in reason


def test_reject_fill_reason_allows_refilling_with_the_same_value() -> None:
    assert job_applier.reject_fill_reason("divyesh1099@gmail.com", "divyesh1099@gmail.com") is None


def test_reject_fill_reason_allows_filling_an_empty_field() -> None:
    assert job_applier.reject_fill_reason("", "divyesh1099@gmail.com") is None
    assert job_applier.reject_fill_reason(None, "divyesh1099@gmail.com") is None


def test_reject_fill_reason_blocks_known_placeholder_values() -> None:
    assert job_applier.reject_fill_reason(None, "123 Main St, Anytown, USA") is not None
    assert job_applier.reject_fill_reason(None, "john.doe@example.com") is not None
    assert job_applier.reject_fill_reason(None, "Divyesh Vishwakarma") is None


def test_reasoning_mentions_target_detects_a_mismatch() -> None:
    reasoning = "The 'Current Address' field is empty and is marked as required."
    assert job_applier.reasoning_mentions_target(reasoning, "Email") is False


def test_reasoning_mentions_target_passes_when_label_is_referenced() -> None:
    reasoning = "The email field is empty and matches the profile's email address."
    assert job_applier.reasoning_mentions_target(reasoning, "Email Address") is True


def test_reasoning_mentions_target_does_not_block_when_data_is_missing() -> None:
    assert job_applier.reasoning_mentions_target(None, "Email") is True
    assert job_applier.reasoning_mentions_target("Filling this in.", None) is True
    assert job_applier.reasoning_mentions_target("Filling this in.", "") is True


def test_reasoning_mentions_target_ignores_generic_shared_words() -> None:
    # Regression: reasoning about clicking "Apply" and a target actually labeled
    # "Dismiss Full Stack Developer job" would previously pass this check purely because both
    # sentences contain the word "job" - a real mismatch that generic-word overlap masked.
    reasoning = (
        "Clicking the 'Apply' button is necessary to open the job application form where "
        "required fields can be filled. The current screen shows the job listing, and the "
        "'Apply' button is the entry point to the form."
    )
    assert job_applier.reasoning_mentions_target(reasoning, "Dismiss Full Stack Developer job") is False


class _FakeLocator:
    def __init__(self, info: dict) -> None:
        self._info = info

    async def evaluate(self, _script: str, timeout: int | None = None) -> dict:
        return self._info


def test_coerce_to_fillable_action_downgrades_a_plain_button() -> None:
    async def scenario() -> None:
        locator = _FakeLocator({"isFormControl": False, "isEditable": False, "role": None, "isNavigationLink": False})
        kind = await job_applier._coerce_to_fillable_action(locator, "fill")
        assert kind == "click"

    asyncio.run(scenario())


def test_coerce_to_fillable_action_leaves_real_links_alone() -> None:
    async def scenario() -> None:
        locator = _FakeLocator({"isFormControl": False, "isEditable": False, "role": None, "isNavigationLink": True})
        kind = await job_applier._coerce_to_fillable_action(locator, "fill")
        assert kind == "fill"

    asyncio.run(scenario())


def test_coerce_to_fillable_action_leaves_real_form_controls_alone() -> None:
    async def scenario() -> None:
        locator = _FakeLocator({"isFormControl": True, "isEditable": False, "role": None, "isNavigationLink": False})
        kind = await job_applier._coerce_to_fillable_action(locator, "fill")
        assert kind == "fill"

    asyncio.run(scenario())


def test_capture_page_state_survives_mid_navigation_evaluate_failure() -> None:
    class _CrashingPage:
        url = "https://example.com/mid-navigation"

        async def evaluate(self, _script: str) -> dict:
            raise RuntimeError("Execution context was destroyed, most likely because of a navigation.")

    async def scenario() -> None:
        page_state = await job_applier._capture_page_state(_CrashingPage())
        assert page_state["elements"] == []
        assert page_state["url"] == "https://example.com/mid-navigation"
        assert "capture_error" in page_state

    asyncio.run(scenario())


def test_capture_screenshot_returns_base64_on_success() -> None:
    class _ScreenshotPage:
        async def screenshot(self, type: str, quality: int) -> bytes:  # noqa: A002
            assert type == "jpeg"
            return b"fake-jpeg-bytes"

    async def scenario() -> None:
        result = await job_applier._capture_screenshot(_ScreenshotPage())
        assert result == base64.b64encode(b"fake-jpeg-bytes").decode("ascii")

    asyncio.run(scenario())


def test_capture_screenshot_returns_none_on_failure() -> None:
    class _FailingScreenshotPage:
        async def screenshot(self, **_kwargs) -> bytes:
            raise RuntimeError("Target closed")

    async def scenario() -> None:
        assert await job_applier._capture_screenshot(_FailingScreenshotPage()) is None

    asyncio.run(scenario())


def test_page_signature_unchanged_for_a_no_op_click() -> None:
    # Same URL, same set of elements, nobody's value changed - this is exactly the "clicked
    # something inert" case the signature check exists to catch.
    before = {
        "url": "https://example.com/apply",
        "elements": [{"tag": "button", "type": None, "name": None, "label": "Apply", "value": None}],
    }
    after = {
        "url": "https://example.com/apply",
        "elements": [{"tag": "button", "type": None, "name": None, "label": "Apply", "value": None}],
    }
    assert job_applier._page_signature(before) == job_applier._page_signature(after)


@pytest.mark.parametrize(
    "raw_content",
    [
        "not json at all",
        "[]",
        '{"action": "dance"}',
        '{"action": "fill", "value": "missing index"}',
        '{"action": "fill_from_profile", "index": 3}',
        '{"action": "fill_from_profile", "profile_field": "full_name"}',
        '{"action": "click"}',
        '{"action": "ready_to_submit"}',
    ],
)
def test_parse_agent_action_rejects_invalid_actions(raw_content: str) -> None:
    with pytest.raises(job_applier.InvalidAgentActionError):
        job_applier.parse_agent_action(raw_content)


def test_resolve_resume_document_prefers_explicit_id_then_most_recent(tmp_path: Path) -> None:
    from app.db import init_db, init_engine
    from app.models import Document

    settings = Settings(database_url=f"sqlite:///{tmp_path / 'resume-doc.db'}")
    init_engine(settings.database_url)
    init_db()

    with session_scope() as session:
        profile = Profile(id="profile-3", name="Doc Profile")
        session.add(profile)
        session.flush()

        older = Document(
            id="doc-old",
            profile_id=profile.id,
            filename="old.pdf",
            storage_path="/tmp/old.pdf",
            checksum="a",
            extracted_text="",
        )
        newer = Document(
            id="doc-new",
            profile_id=profile.id,
            filename="new.pdf",
            storage_path="/tmp/new.pdf",
            checksum="b",
            extracted_text="",
        )
        session.add_all([older, newer])
        session.flush()

        # Force a deterministic creation order regardless of clock resolution.
        import datetime as dt

        older.created_at = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
        newer.created_at = dt.datetime(2024, 1, 2, tzinfo=dt.UTC)
        session.commit()

        most_recent = job_applier.resolve_resume_document(session, profile)
        assert most_recent is not None
        assert most_recent.id == "doc-new"

        explicit = job_applier.resolve_resume_document(session, profile, document_id="doc-old")
        assert explicit is not None
        assert explicit.id == "doc-old"

        wrong_profile = Profile(id="profile-4", name="Other Profile")
        session.add(wrong_profile)
        session.flush()
        assert job_applier.resolve_resume_document(session, wrong_profile, document_id="doc-old") is None


# --- Route wiring: start/status/resume/confirm-submit/cancel against a stubbed session ---


async def _register_and_create_profile(client: httpx.AsyncClient) -> str:
    register_response = await client.post(
        "/auth/register",
        json={"full_name": "Applier Tester", "email": "applier@example.com", "password": "supersecure123"},
    )
    assert register_response.status_code == 200
    profile_response = await client.post("/profiles", json={"name": "Primary Profile"})
    assert profile_response.status_code == 200
    return profile_response.json()["id"]


def test_job_applier_routes_404_when_disabled(tmp_path: Path) -> None:
    async def scenario() -> None:
        settings = Settings(
            database_url=f"sqlite:///{tmp_path / 'disabled.db'}",
            uploads_dir=str(tmp_path / "uploads"),
            enable_job_applier=False,
        )
        app = create_app(settings)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            await _register_and_create_profile(client)
            response = await client.post("/job-applications/start", json={"job_url": "https://example.com/job"})
            assert response.status_code == 404

    asyncio.run(scenario())


def test_job_applier_start_status_resume_confirm_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_start_application(db_session, settings, profile, job_url, document_id=None):
        application = JobApplication(profile_id=profile.id, job_url=job_url, status="pending")
        db_session.add(application)
        db_session.commit()
        db_session.refresh(application)
        return application

    def fake_resume_after_human(application_id: str) -> None:
        return None

    def fake_confirm_submit(application_id: str) -> None:
        return None

    monkeypatch.setattr(main_module, "start_application", fake_start_application)
    monkeypatch.setattr(main_module, "resume_after_human", fake_resume_after_human)
    monkeypatch.setattr(main_module, "confirm_submit", fake_confirm_submit)

    async def scenario() -> None:
        settings = Settings(
            database_url=f"sqlite:///{tmp_path / 'enabled.db'}",
            uploads_dir=str(tmp_path / "uploads"),
            enable_job_applier=True,
        )
        app = create_app(settings)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            await _register_and_create_profile(client)

            start_response = await client.post(
                "/job-applications/start", json={"job_url": "https://boards.greenhouse.io/example/jobs/1"}
            )
            assert start_response.status_code == 200
            application = start_response.json()
            assert application["status"] == "pending"
            application_id = application["id"]

            status_response = await client.get(f"/job-applications/{application_id}/status")
            assert status_response.status_code == 200
            assert status_response.json()["status"] == "pending"

            # Resume is only valid once the application is actually awaiting a human.
            premature_resume = await client.post(f"/job-applications/{application_id}/resume")
            assert premature_resume.status_code == 409

            with session_scope() as session:
                row = session.get(JobApplication, application_id)
                row.status = "awaiting_human"
                session.commit()

            resume_response = await client.post(f"/job-applications/{application_id}/resume")
            assert resume_response.status_code == 200

            with session_scope() as session:
                row = session.get(JobApplication, application_id)
                row.status = "awaiting_submit_confirmation"
                session.commit()

            confirm_response = await client.post(f"/job-applications/{application_id}/confirm-submit")
            assert confirm_response.status_code == 200

            cancel_response = await client.post(f"/job-applications/{application_id}/cancel")
            assert cancel_response.status_code == 200
            assert cancel_response.json()["status"] == "cancelled"

            history_response = await client.get("/job-applications")
            assert history_response.status_code == 200
            history = history_response.json()
            assert len(history) == 1
            assert history[0]["id"] == application_id

    asyncio.run(scenario())


def test_job_application_not_visible_to_other_users(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_start_application(db_session, settings, profile, job_url, document_id=None):
        application = JobApplication(profile_id=profile.id, job_url=job_url, status="pending")
        db_session.add(application)
        db_session.commit()
        db_session.refresh(application)
        return application

    monkeypatch.setattr(main_module, "start_application", fake_start_application)

    async def scenario() -> None:
        settings = Settings(
            database_url=f"sqlite:///{tmp_path / 'isolation.db'}",
            uploads_dir=str(tmp_path / "uploads"),
            enable_job_applier=True,
        )
        app = create_app(settings)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as owner_client:
            await _register_and_create_profile(owner_client)
            start_response = await owner_client.post(
                "/job-applications/start", json={"job_url": "https://boards.greenhouse.io/example/jobs/1"}
            )
            application_id = start_response.json()["id"]

        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as intruder_client:
            register_response = await intruder_client.post(
                "/auth/register",
                json={"full_name": "Someone Else", "email": "intruder@example.com", "password": "supersecure123"},
            )
            assert register_response.status_code == 200
            response = await intruder_client.get(f"/job-applications/{application_id}/status")
            assert response.status_code == 404

    asyncio.run(scenario())


def test_reconcile_stale_applications_marks_active_rows_failed(tmp_path: Path) -> None:
    from app.db import init_db, init_engine

    settings = Settings(database_url=f"sqlite:///{tmp_path / 'reconcile.db'}")
    init_engine(settings.database_url)
    init_db()

    with session_scope() as session:
        profile = Profile(id="profile-reconcile", name="Reconcile Profile")
        session.add(profile)
        session.flush()
        session.add(
            JobApplication(
                id="app-running", profile_id=profile.id, job_url="https://example.com/a", status="running"
            )
        )
        session.add(
            JobApplication(
                id="app-awaiting", profile_id=profile.id, job_url="https://example.com/b", status="awaiting_human"
            )
        )
        session.add(
            JobApplication(
                id="app-done", profile_id=profile.id, job_url="https://example.com/c", status="submitted"
            )
        )
        session.commit()

        reconciled_count = job_applier.reconcile_stale_applications(session)
        session.commit()

    assert reconciled_count == 2
    with session_scope() as session:
        assert session.get(JobApplication, "app-running").status == "failed"
        assert session.get(JobApplication, "app-awaiting").status == "failed"
        assert session.get(JobApplication, "app-done").status == "submitted"


def test_create_app_startup_unblocks_profile_stuck_behind_a_ghost_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_start_application(db_session, settings, profile, job_url, document_id=None):
        application = JobApplication(profile_id=profile.id, job_url=job_url, status="pending")
        db_session.add(application)
        db_session.commit()
        db_session.refresh(application)
        return application

    monkeypatch.setattr(main_module, "start_application", fake_start_application)

    async def scenario() -> None:
        db_path = tmp_path / "restart.db"
        settings = Settings(
            database_url=f"sqlite:///{db_path}",
            uploads_dir=str(tmp_path / "uploads"),
            enable_job_applier=True,
        )

        # First process: register, create a profile, and simulate a session left running
        # when the (dev-reload) server restarted mid-application.
        first_app = create_app(settings)
        first_transport = httpx.ASGITransport(app=first_app)
        async with httpx.AsyncClient(transport=first_transport, base_url="http://testserver") as client:
            profile_id = await _register_and_create_profile(client)
            with session_scope() as session:
                session.add(
                    JobApplication(
                        profile_id=profile_id, job_url="https://example.com/stuck", status="awaiting_human"
                    )
                )
                session.commit()

        # New process (what `uvicorn --reload` does on a code change): create_app() runs
        # its startup reconciliation again against the same database.
        second_app = create_app(settings)
        second_transport = httpx.ASGITransport(app=second_app)
        async with httpx.AsyncClient(transport=second_transport, base_url="http://testserver") as client:
            login_response = await client.post(
                "/auth/login", json={"email": "applier@example.com", "password": "supersecure123"}
            )
            assert login_response.status_code == 200

            start_response = await client.post(
                "/job-applications/start", json={"job_url": "https://example.com/new"}
            )
            assert start_response.status_code == 200

            history_response = await client.get("/job-applications")
            assert history_response.status_code == 200
            statuses = {item["job_url"]: item["status"] for item in history_response.json()}
            assert statuses["https://example.com/stuck"] == "failed"
            assert statuses["https://example.com/new"] == "pending"

    asyncio.run(scenario())


def test_job_application_cascade_deletes_with_profile(tmp_path: Path) -> None:
    from app.db import init_db, init_engine

    settings = Settings(database_url=f"sqlite:///{tmp_path / 'cascade.db'}")
    init_engine(settings.database_url)
    init_db()

    with session_scope() as session:
        profile = Profile(id="profile-cascade", name="Cascade Profile")
        session.add(profile)
        session.flush()
        session.add(JobApplication(profile_id=profile.id, job_url="https://example.com/job", status="pending"))
        session.commit()

    with session_scope() as session:
        assert session.query(JobApplication).filter_by(profile_id="profile-cascade").count() == 1
        profile = session.get(Profile, "profile-cascade")
        session.delete(profile)
        session.commit()

    with session_scope() as session:
        assert session.query(JobApplication).filter_by(profile_id="profile-cascade").count() == 0


def test_delete_resume_document_detaches_job_application_reference(tmp_path: Path) -> None:
    from app.db import init_db, init_engine
    from app.models import Document
    from app.services.documents import delete_document_evidence

    settings = Settings(database_url=f"sqlite:///{tmp_path / 'delete-document.db'}")
    init_engine(settings.database_url)
    init_db()

    with session_scope() as session:
        profile = Profile(id="profile-doc-delete", name="Document Delete Profile")
        session.add(profile)
        session.flush()
        document = Document(
            id="doc-delete",
            profile_id=profile.id,
            filename="resume.pdf",
            storage_path=str(tmp_path / "resume.pdf"),
            checksum="checksum",
            extracted_text="Resume text",
        )
        session.add(document)
        session.flush()
        session.add(
            JobApplication(
                id="application-with-doc",
                profile_id=profile.id,
                document_id=document.id,
                job_url="https://example.com/job",
                status="pending",
            )
        )
        session.commit()

    with session_scope() as session:
        document = session.get(Document, "doc-delete")
        assert document is not None
        delete_document_evidence(session, document)
        session.commit()

    with session_scope() as session:
        assert session.get(Document, "doc-delete") is None
        application = session.get(JobApplication, "application-with-doc")
        assert application is not None
        assert application.document_id is None
