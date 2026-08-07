"""Job Applier: a Playwright-driven browser agent that fills job application forms
from profile data, pausing for a human whenever login/CAPTCHA blocks progress and
before the final submit click.

Session state (the running asyncio task, the Playwright context, and the pause
events) lives only in the module-level `_SESSIONS` dict — it does not survive a
server restart. This mirrors the app's other local-dev-tool assumptions; it is not
meant to run behind multiple workers.
"""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import hashlib
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import session_scope
from app.models import Document, JobApplication, Profile, User
from app.services.openai_compat import create_settings_client
from app.services.profile_memory import profile_overview_payload

LOGGER = logging.getLogger("ragume.job_applier")

ACTIVE_STATUSES = {"pending", "running", "awaiting_human", "awaiting_submit_confirmation"}
ALLOWED_ACTIONS = {"fill", "fill_from_profile", "select", "click", "upload_resume", "need_human", "ready_to_submit"}
SUBMIT_CONFIRMATION_TTL_S = 300.0

SYSTEM_PROMPT = (
    "You are a careful job-application form-filling agent operating a real browser on behalf of "
    "a job applicant. You are given a JSON description of the current page's interactive elements "
    "(each with a stable 'index'), the applicant's profile data, and a 'progress' summary. If a "
    "screenshot of the current viewport is also attached, use it to confirm what you're choosing - "
    "it shows real layout and icons that the text-only element list can miss (e.g. which of several "
    "icon-only buttons is actually 'Apply', or which visible label really belongs to which input). "
    "The 'index' values only exist in the text data, not the image - always act using an index from "
    "the element list, never describe a screen position instead. Decide exactly ONE next action.\n"
    "\n"
    "Always think before you act. Every response MUST start with a \"reasoning\" field: 1-2 short "
    "sentences naming which element you're choosing (by its label) and why. Deciding silently leads "
    "to picking plausible-looking but wrong elements - reasoning it out first measurably helps.\n"
    "\n"
    "Use 'progress.required_fields_still_empty' as your to-do list - prioritize filling those over "
    "anything optional. Use 'progress.step_hint' (e.g. 'step 1 of 6') to know your place in a "
    "multi-step wizard; once every required field on the current step is filled, look for a "
    "Save/Continue/Next button to advance rather than re-checking fields you've already filled. Only "
    "trust step_hint and required_fields as far as they match what's actually in the element list "
    "below - if progress mentions something (e.g. a 'Continue' button) that you can't actually find "
    "among the elements, don't act on it; re-read the real element list instead.\n"
    "\n"
    "Some fields are NOT plain <input>/<select> elements - they're custom dropdown/combobox/"
    "multi-select widgets (e.g. one showing '0 items selected'). You cannot 'fill' or 'select' those "
    "directly. Instead click the widget to open it; the options it reveals will appear as new "
    "elements on your NEXT turn for you to click. Expect this to take two turns: one click to open, "
    "one click to choose - don't treat the first click as a failure just because nothing was filled "
    "yet.\n"
    "\n"
    "For any field that needs a known fact about the applicant (name, email, phone, headline, "
    "current title, location, LinkedIn/GitHub/portfolio URL), check 'profile_fields' first - it's a "
    "small lookup table of the applicant's real data, keyed by name. If the field you're filling "
    "matches one of those keys, respond with "
    '{"action": "fill_from_profile", "index": <int>, "profile_field": "<key from profile_fields>"} '
    "and the exact real value will be filled in for you - do NOT type the value out yourself, even "
    "if you're confident you remember it correctly. You are much more reliable at picking the right "
    "key from a short list than at retyping exact personal facts from memory, and getting a name or "
    "email even slightly wrong on a real application is a serious mistake. Only use the plain 'fill' "
    "action (with a value you write yourself) for things that are genuinely NOT in profile_fields - "
    "answering a custom question, picking a dropdown option, or similar.\n"
    "\n"
    "Never invent facts that are not present in the profile data - leave optional fields blank rather "
    "than guess. This applies even to REQUIRED fields: if a required field needs information that "
    "genuinely isn't anywhere in the profile data or profile_fields (e.g. a mailing address when the "
    "profile only has a city), do NOT type a placeholder or example value into it (things like "
    "'123 Main St', 'john.doe@example.com', or any other made-up-sounding text are never acceptable). "
    'Respond with {"action": "need_human", "reason": "..."} naming exactly what information is '
    "missing instead, so a person can supply the real value themselves. A blank required field is far "
    "better than a fabricated one.\n"
    "Before filling a field, check its current 'value' in the element list - if it's already non-empty, "
    "leave it alone unless you have a clear, good reason to change it (e.g. it's genuinely wrong); "
    "don't re-fill fields you've already completed on an earlier turn.\n"
    "The element list has already had the site's own navigation bar, search box, and other page chrome "
    "removed - every element you see belongs to the job application itself. If nothing in the list looks "
    "like a real form field to fill (for example the page hasn't loaded an application form/modal yet), "
    'respond with {"action": "click", "index": <int>} on whatever opens or advances the application '
    "(e.g. an Apply/Easy Apply/Continue button) rather than guessing at an unrelated element.\n"
    "If the page shows a login wall, CAPTCHA, or a 2FA challenge you cannot complete yourself, respond "
    'with {"action": "need_human", "reason": "..."}.\n'
    "If the form is fully and correctly filled and the only remaining step is clicking the final "
    'submit/apply button, respond with {"action": "ready_to_submit", "submit_index": <int>} and do '
    "NOT click it yourself - a human must confirm first.\n"
    "Otherwise respond with exactly one of:\n"
    '{"reasoning": "...", "action": "fill_from_profile", "index": <int>, "profile_field": "<key>"}\n'
    '{"reasoning": "...", "action": "fill", "index": <int>, "value": "..."}\n'
    '{"reasoning": "...", "action": "select", "index": <int>, "value": "..."}\n'
    '{"reasoning": "...", "action": "click", "index": <int>}\n'
    '{"reasoning": "...", "action": "upload_resume", "index": <int>}\n'
    "Respond with a single JSON object only - no text outside the JSON - but always include that "
    "\"reasoning\" field inside it."
)

_CAPTURE_SCRIPT = """
() => {
  // Heavy SPAs (Workday especially) do full page reloads between application steps. There's a
  // brief window right after navigation where document.body doesn't exist yet - bail out with
  // an empty snapshot instead of crashing on a null dereference.
  if (!document.body) {
    return { url: window.location.href, title: document.title, elements: [] };
  }

  // Clear markers from the previous capture across the WHOLE document first. Without this,
  // an element that had data-ja-idx="0" last round but falls out of this round's query (e.g.
  // the root scope switched from the full page to a newly-opened modal) keeps its stale
  // marker while a different element also gets assigned "0" - two elements then answer to
  // the same locator and Playwright refuses to act on the ambiguous match.
  for (const marked of document.querySelectorAll("[data-ja-idx]")) {
    marked.removeAttribute("data-ja-idx");
  }

  // Site chrome (global nav, search bars, headers/footers) is excluded so the model never
  // mistakes it for part of the application form - this is a common failure mode on SPAs
  // where the nav search box is always first in DOM order.
  const chromeSelector = [
    "nav", "header", "footer",
    "[role='navigation']", "[role='banner']", "[role='search']", "[role='contentinfo']",
    "[class*='global-nav' i]", "[id*='global-nav' i]",
    "[class*='typeahead' i]", "[aria-label*='search' i]",
  ].join(", ");
  const openDialog = document.querySelector(
    "[role='dialog']:not([aria-hidden='true']), [aria-modal='true']:not([aria-hidden='true'])"
  );

  // Many portal/candidate-site top bars (Workday's own account/nav bar included) aren't marked
  // up with semantic <header>/<nav> at all - just plain divs - so the selector-based chrome
  // filter above misses them. They're almost always position:fixed or position:sticky, though,
  // since that's how you keep a bar pinned while the page scrolls. Walk up from each element and
  // treat it as chrome if any ancestor is fixed/sticky.
  const hasFixedAncestor = (el) => {
    let node = el;
    while (node && node !== document.body) {
      const position = window.getComputedStyle(node).position;
      if (position === "fixed" || position === "sticky") return true;
      node = node.parentElement;
    }
    return false;
  };

  // Many custom-built form controls (Workday, LinkedIn, most component-library-based SPAs)
  // don't wire a label up programmatically at all - the visible text sits in a sibling or
  // ancestor element instead. Falling back to just placeholder/innerText misses these
  // entirely, which starves the model of the one signal it actually needs to pick correctly.
  const resolveLabel = (el) => {
    if (el.labels && el.labels.length) {
      const text = el.labels[0].innerText.trim();
      if (text) return text;
    }
    const labelledBy = el.getAttribute("aria-labelledby");
    if (labelledBy) {
      const text = labelledBy.split(/\\s+/)
        .map((id) => { const ref = document.getElementById(id); return ref ? ref.innerText.trim() : ""; })
        .filter(Boolean).join(" ");
      if (text) return text;
    }
    const ariaLabel = el.getAttribute("aria-label");
    if (ariaLabel && ariaLabel.trim()) return ariaLabel.trim();

    const wrappingLabel = el.closest("label");
    if (wrappingLabel) {
      const text = wrappingLabel.innerText.trim();
      if (text) return text;
    }

    // Last resort: walk a few ancestor levels looking for a preceding sibling that's plain
    // text content, not another input - the common "field wrapper" DOM shape is
    // <div><div class="field-label">Text</div><input/></div>.
    let node = el;
    for (let depth = 0; depth < 4 && node && node !== document.body; depth++) {
      let sibling = node.previousElementSibling;
      while (sibling) {
        const text = (sibling.innerText || "").trim();
        if (text && text.length < 200 && !sibling.querySelector("input, select, textarea, button")) {
          return text;
        }
        sibling = sibling.previousElementSibling;
      }
      node = node.parentElement;
    }

    const placeholder = el.getAttribute("placeholder");
    if (placeholder && placeholder.trim()) return placeholder.trim();

    if (el.tagName.toLowerCase() !== "input") {
      const text = (el.innerText || "").trim().slice(0, 120);
      if (text) return text;
    }
    return null;
  };

  const root = openDialog || document.body;
  const selector = "input, select, textarea, button, a[role='button'], [role='button']";
  const nodes = Array.from(root.querySelectorAll(selector));
  const elements = [];
  let idx = 0;
  for (const el of nodes) {
    if (!openDialog && el.closest(chromeSelector)) continue;
    if (!openDialog && hasFixedAncestor(el)) continue;
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    const visible = rect.width > 0 && rect.height > 0 && style.visibility !== "hidden"
      && style.display !== "none" && style.opacity !== "0";
    if (!visible) continue;
    el.setAttribute("data-ja-idx", String(idx));
    elements.push({
      index: idx,
      tag: el.tagName.toLowerCase(),
      type: el.getAttribute("type"),
      effectiveType: "type" in el ? el.type : null,
      name: el.getAttribute("name"),
      label: resolveLabel(el) || ((el.type === "submit" || el.type === "button") ? el.value : null),
      value: "value" in el ? el.value : null,
      href: el.href || null,
      accept: el.getAttribute("accept"),
      required: !!el.required,
      insideForm: !!el.closest("form"),
      isSubmitControl: !!el.form && (
        (el.tagName.toLowerCase() === "button" && el.type === "submit")
        || (el.tagName.toLowerCase() === "input" && ["submit", "image"].includes(el.type))
      ),
      options: el.tagName.toLowerCase() === "select"
        ? Array.from(el.options).map((o) => o.textContent.trim())
        : null,
    });
    idx += 1;
  }
  const pageTextSample = (document.body.innerText || "").slice(0, 4000);
  return { url: window.location.href, title: document.title, elements, pageTextSample };
}
"""


class JobApplierUnavailableError(RuntimeError):
    """Raised when the optional Playwright dependency isn't installed."""


class InvalidAgentActionError(ValueError):
    """Raised when the LLM's response can't be parsed into a valid action."""


class ActionExecutionError(RuntimeError):
    """Raised when a Playwright action against a resolved element index fails - e.g. the
    element referenced by the LLM went stale because the page re-rendered (common on
    JS-heavy SPAs like LinkedIn) between the page snapshot and the action running."""


class UnsafeJobURLError(ValueError):
    """Raised when a job/application URL could reach anything other than a public web host."""


ACTION_TIMEOUT_MS = 8000
MAX_CONSECUTIVE_FAILURES = 3
LOOP_HISTORY_LIMIT = 6
# A hung or overloaded local model must not block the session indefinitely - a real response
# (even from a large model doing CPU-offloaded inference) should land well under this; anything
# longer is treated as a failure so the stuck-detection/retry logic can kick in instead of the
# session just sitting there with no feedback for minutes at a time.
LLM_REQUEST_TIMEOUT_S = 120.0


# --- Pure helpers (no Playwright/network involved - directly unit-testable) ---


AddressResolver = Callable[..., list[tuple[Any, ...]]]


def _public_ip_or_raise(raw_address: str, *, hostname: str) -> None:
    """Reject every non-global address class, including IPv6 zone-qualified link-local IPs."""
    candidate = raw_address.split("%", 1)[0]
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError as exc:
        raise UnsafeJobURLError(f"Job URL host {hostname!r} resolved to an invalid IP address.") from exc
    if (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
        or not address.is_global
    ):
        raise UnsafeJobURLError("Job URLs must resolve only to public internet addresses.")


def validate_job_url(
    value: str,
    *,
    resolve_dns: bool = True,
    resolver: AddressResolver | None = None,
) -> str:
    """Validate a user- or browser-supplied navigation target.

    Structural checks are intentionally available without DNS resolution for the request schema.
    The service boundary and browser navigation guard both run the complete DNS/IP check. Rejecting
    *any* non-public answer prevents mixed public/private DNS responses from becoming an SSRF bypass.
    """
    url = (value or "").strip()
    if not url or any(ord(character) < 0x20 for character in url) or "\\" in url:
        raise UnsafeJobURLError("Job URL is invalid.")
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise UnsafeJobURLError("Job URL is invalid.") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise UnsafeJobURLError("Job URL must use http or https.")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeJobURLError("Job URL must not contain embedded credentials.")
    if not parsed.hostname:
        raise UnsafeJobURLError("Job URL must include a hostname.")
    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        hostname = parsed.hostname.rstrip(".").encode("idna").decode("ascii").lower()
    except (UnicodeError, ValueError) as exc:
        raise UnsafeJobURLError("Job URL has an invalid hostname or port.") from exc
    if not hostname or hostname == "localhost" or hostname.endswith(".localhost"):
        raise UnsafeJobURLError("Job URL must resolve to a public internet host.")

    try:
        literal_address = ipaddress.ip_address(hostname.split("%", 1)[0])
    except ValueError:
        literal_address = None
    if literal_address is not None:
        _public_ip_or_raise(str(literal_address), hostname=hostname)
        return url
    if not resolve_dns:
        return url

    resolver_fn = resolver or socket.getaddrinfo
    try:
        address_info = resolver_fn(hostname, port, type=socket.SOCK_STREAM)
    except (OSError, socket.gaierror) as exc:
        raise UnsafeJobURLError("Job URL hostname could not be resolved safely.") from exc
    if not address_info:
        raise UnsafeJobURLError("Job URL hostname did not resolve to an address.")
    for result in address_info:
        try:
            resolved_address = result[4][0]
        except (IndexError, TypeError) as exc:
            raise UnsafeJobURLError("Job URL hostname returned an invalid DNS result.") from exc
        _public_ip_or_raise(str(resolved_address), hostname=hostname)
    return url


def redact_url_for_log(value: str | None) -> str:
    """Keep only the origin plus a path fingerprint; drop credentials, query, and fragment."""
    if not value:
        return "<unknown>"
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname or "<invalid-host>"
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        port = parsed.port
        default_port = 443 if parsed.scheme.lower() == "https" else 80
        netloc = f"{hostname}:{port}" if port and port != default_port else hostname
        path = parsed.path or "/"
        if path != "/":
            path_digest = hashlib.sha256(path.encode("utf-8", errors="replace")).hexdigest()[:12]
            path = f"/<path-redacted-{path_digest}>"
        return urlunsplit((parsed.scheme.lower(), netloc, path, "", ""))
    except ValueError:
        return "<invalid-url>"


def build_answer_sheet(profile: Profile, user: User | None = None) -> dict[str, Any]:
    overview = profile_overview_payload(profile, user)
    identity = overview.get("identity") or {}
    return {
        "full_name": identity.get("full_name"),
        "headline": identity.get("headline"),
        "summary": identity.get("summary"),
        "current_position": identity.get("current_position"),
        "date_of_birth": identity.get("date_of_birth"),
        "name": identity.get("name") or {},
        "location": identity.get("location"),
        "emails": identity.get("emails") or [],
        "email_addresses": identity.get("email_addresses") or [],
        "phones": identity.get("phones") or [],
        "skills": overview.get("skills") or [],
        "skill_details": overview.get("skill_details") or [],
        "public_profiles": overview.get("public_profiles") or [],
        "addresses": overview.get("addresses") or [],
        "photos": overview.get("photos") or [],
        "education": overview.get("education") or [],
        "work_experience": overview.get("work_experience") or [],
        "projects": overview.get("projects") or [],
        "awards_achievements": overview.get("awards_achievements") or [],
        "certificates": overview.get("certificates") or [],
        "certifications": overview.get("certifications") or [],
        "courses": overview.get("courses") or [],
        "compensation": overview.get("compensation") or [],
    }


def resolve_resume_document(session: Session, profile: Profile, document_id: str | None = None) -> Document | None:
    if document_id:
        document = session.get(Document, document_id)
        if document is None or document.profile_id != profile.id:
            return None
        return document
    return session.scalar(
        select(Document).where(Document.profile_id == profile.id).order_by(Document.created_at.desc())
    )


_STEP_HINT_RE = re.compile(r"step\s+(\d+)\s+of\s+(\d+)", re.IGNORECASE)


def extract_step_hint(page_text_sample: str | None) -> str | None:
    """Best-effort detection of a multi-step wizard's current position (e.g. Workday's
    'step 1 of 6') from the page's visible text, so the model has a sense of place instead of
    re-deriving the page's whole purpose from scratch on every single turn."""
    if not page_text_sample:
        return None
    match = _STEP_HINT_RE.search(page_text_sample)
    if not match:
        return None
    return f"step {match.group(1)} of {match.group(2)}"


def summarize_progress(page_state: dict[str, Any]) -> dict[str, Any]:
    """A compact to-do-list view of the current page: which required fields are still empty vs.
    already filled, and where we are in a multi-step flow if detectable. Handing the model this
    summary directly - instead of making it re-scan the whole element list to figure out what's
    left - keeps it focused on outstanding work instead of re-inspecting fields it already
    filled or wandering off into optional ones."""
    elements = page_state.get("elements") or []
    still_empty = [
        element.get("label") or f"element {element.get('index')}"
        for element in elements
        if element.get("required") and not (element.get("value") or "").strip()
    ]
    filled = [
        element.get("label") or f"element {element.get('index')}"
        for element in elements
        if element.get("required") and (element.get("value") or "").strip()
    ]
    # Trust the "step N of M" text only when the page actually has a real form control on it.
    # The raw page text is scanned unscoped for that pattern (see extract_step_hint), so on a
    # page that's all buttons - a job listings feed, say - it can latch onto totally unrelated
    # text elsewhere (a profile-completion nudge, an ad, anything) and hand the model a false
    # "you're in a wizard" signal it then hallucinates a matching Continue button to go with.
    has_form_control = any(element.get("tag") in {"input", "select", "textarea"} for element in elements)
    step_hint = extract_step_hint(page_state.get("pageTextSample")) if has_form_control else None
    return {
        "step_hint": step_hint,
        "required_fields_still_empty": still_empty,
        "required_fields_filled": filled,
    }


def build_agent_messages(
    *,
    page_state: dict[str, Any],
    answer_sheet: dict[str, Any],
    resume_available: bool,
    step_log: list[dict[str, Any]],
    screenshot_base64: str | None = None,
) -> list[dict[str, Any]]:
    # The raw text sample was only captured to detect a step hint from - forwarding it wholesale
    # would bloat the prompt with mostly-irrelevant page text for no benefit.
    page_for_prompt = {key: value for key, value in page_state.items() if key != "pageTextSample"}
    user_payload = {
        "page": page_for_prompt,
        "progress": summarize_progress(page_state),
        "profile": answer_sheet,
        "profile_fields": build_profile_field_lookup(answer_sheet),
        "resume_file_available": resume_available,
        "recent_steps": step_log[-8:],
    }
    text_content = json.dumps(user_payload, ensure_ascii=True, default=str)

    if screenshot_base64:
        # Standard OpenAI-compatible multimodal content: a list of typed parts instead of a
        # plain string. Ollama's OpenAI-compat endpoint accepts this for vision-capable models.
        user_content: Any = [
            {"type": "text", "text": text_content},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{screenshot_base64}"}},
        ]
    else:
        user_content = text_content

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def redact_messages_for_log(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return diagnostic message metadata without persisting applicant or page-form PII."""
    redacted: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        role = message.get("role")
        # The system prompt is static source code and contains no applicant data. User/assistant
        # text may contain the entire profile or live form values and is never written verbatim.
        if role == "system" and isinstance(content, str):
            redacted.append({**message, "content": content})
            continue
        if isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    new_parts.append(
                        {"type": "image_url", "image_url": {"url": _redacted_text_summary(url, "image")}}
                    )
                elif isinstance(part, dict) and part.get("type") == "text":
                    new_parts.append(
                        {
                            "type": "text",
                            "text": _redacted_text_summary(str(part.get("text") or ""), "user prompt"),
                        }
                    )
                else:
                    new_parts.append({"type": "redacted", "content": "<unsupported message part redacted>"})
            redacted.append({**message, "content": new_parts})
        else:
            redacted.append({**message, "content": _redacted_text_summary(str(content or ""), f"{role or 'message'}")})
    return redacted


def _redacted_text_summary(value: str, label: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"<{label} redacted; chars={len(value)}; sha256={digest}>"


def _redact_action_for_log(action: dict[str, Any] | None) -> dict[str, Any] | None:
    if action is None:
        return None
    safe_keys = {"action", "index", "submit_index", "profile_field"}
    redacted = {key: value for key, value in action.items() if key in safe_keys}
    for sensitive_key in ("value", "reason", "reasoning"):
        if action.get(sensitive_key) not in (None, ""):
            redacted[f"has_{sensitive_key}"] = True
    return redacted


def record_llm_exchange(
    log_path: str,
    *,
    application_id: str,
    model: str,
    messages: list[dict[str, Any]],
    raw_response: str,
    duration_s: float,
    parsed_action: dict[str, Any] | None,
    parse_error: str | None,
) -> None:
    """Append PII-minimized request/response metadata to a local, owner-readable JSONL log."""
    entry = {
        "ts": dt.datetime.now(dt.UTC).isoformat(),
        "application_id": application_id,
        "model": model,
        "duration_s": round(duration_s, 2),
        "messages": redact_messages_for_log(messages),
        "raw_response": _redacted_text_summary(raw_response, "model response"),
        "parsed_action": _redact_action_for_log(parsed_action),
        "parse_error": _redacted_text_summary(parse_error, "parse error") if parse_error else None,
    }
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=True, default=str) + "\n")
    except OSError as exc:  # noqa: BLE001 - logging must never break the actual session
        LOGGER.warning("job_applier_llm_log_write_failed error=%s", exc)


def parse_agent_action(raw_content: str) -> dict[str, Any]:
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise InvalidAgentActionError(f"Model response was not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise InvalidAgentActionError("Model response must be a JSON object.")

    action = payload.get("action")
    if action not in ALLOWED_ACTIONS:
        raise InvalidAgentActionError(f"Unknown or missing action: {action!r}")

    if action in {"fill", "select"}:
        if not isinstance(payload.get("index"), int) or "value" not in payload:
            raise InvalidAgentActionError(f"'{action}' action requires an integer 'index' and a 'value'.")
    elif action == "fill_from_profile":
        if not isinstance(payload.get("index"), int) or not payload.get("profile_field"):
            raise InvalidAgentActionError("'fill_from_profile' action requires an integer 'index' and a 'profile_field'.")
    elif action in {"click", "upload_resume"}:
        if not isinstance(payload.get("index"), int):
            raise InvalidAgentActionError(f"'{action}' action requires an integer 'index'.")
    elif action == "ready_to_submit":
        if not isinstance(payload.get("submit_index"), int):
            raise InvalidAgentActionError("'ready_to_submit' action requires an integer 'submit_index'.")
    elif action == "need_human" and not payload.get("reason"):
        payload["reason"] = "Model requested human intervention."

    return payload


_APPLY_LABEL_RE = re.compile(r"\bapply\b", re.IGNORECASE)
_ALREADY_APPLIED_RE = re.compile(r"\bapplied\b", re.IGNORECASE)
_FINAL_SUBMIT_LABEL_RE = re.compile(
    r"\bsubmit\b|\bsend\s+(?:my\s+)?application\b|\b(?:complete|finish|finali[sz]e)\s+(?:my\s+)?application\b",
    re.IGNORECASE,
)


def is_submit_like_element(element: dict[str, Any] | None, page_state: dict[str, Any] | None = None) -> bool:
    """Conservatively identify controls that can perform the final form submission.

    Captured DOM semantics take priority. Labels are a backstop for custom ATS widgets whose
    JavaScript submits a form without exposing native button semantics.
    """
    if not element:
        return False
    tag = str(element.get("tag") or "").lower()
    element_type = str(element.get("effectiveType") or element.get("type") or "").lower()
    label = str(element.get("label") or "").strip()
    name = str(element.get("name") or "").strip().lower()
    if element.get("isSubmitControl"):
        return True
    if (
        tag in {"button", "input"}
        and element_type in {"submit", "image"}
        and (element.get("insideForm") or element.get("isSubmitControl"))
    ):
        return True
    if name == "submit" or _FINAL_SUBMIT_LABEL_RE.search(label):
        return True
    has_form_fields = any(
        candidate.get("tag") in {"input", "select", "textarea"}
        for candidate in (page_state or {}).get("elements") or []
    )
    return bool(
        _APPLY_LABEL_RE.search(label)
        and (element.get("insideForm") or has_form_fields)
    )


def _element_fingerprint(element: dict[str, Any] | None) -> str:
    if not element:
        return ""
    keys = (
        "index",
        "tag",
        "type",
        "effectiveType",
        "name",
        "label",
        "href",
        "insideForm",
        "isSubmitControl",
    )
    return json.dumps([element.get(key) for key in keys], ensure_ascii=True, default=str)


def find_unique_apply_button(page_state: dict[str, Any]) -> int | None:
    """Return a unique *non-submit* Apply entry CTA that is safe to click automatically.

    An Apply control on a page containing a form is potentially the final submit control and must
    go through the confirmation state machine. This shortcut is therefore limited to a unique CTA
    outside an application form, such as the button that opens the form from a job detail page.
    """
    candidates = [
        element
        for element in page_state.get("elements") or []
        if element.get("tag") in {"button", "a"}
        and (label := (element.get("label") or "").strip())
        and _APPLY_LABEL_RE.search(label)
        and not _ALREADY_APPLIED_RE.search(label)
        and not is_submit_like_element(element, page_state)
    ]
    if len(candidates) == 1:
        return candidates[0].get("index")
    return None


_FLOW_EXIT_LABEL_RE = re.compile(
    r"\bback to (job|search|career)|return to (search|career)|"
    r"\b(exit|discard|cancel|abandon)\b.*\bapplication\b|"
    r"\bcandidate home\b|\bsearch (for )?jobs?\b|\bmy applications\b|\bsign out\b|\blog ?out\b|"
    r"^(my |account )?settings$",  # anchored: an exact account-settings button, not e.g. "Notification Settings"
    re.IGNORECASE,
)


def strip_flow_exit_elements(page_state: dict[str, Any]) -> dict[str, Any]:
    """Remove obvious 'leave the whole application' links/buttons (e.g. Workday's ubiquitous
    'Back to Job Posting' breadcrumb) from the candidate list before the model ever sees them.

    These read as perfectly plausible, often low-index, top-of-page elements - exactly the kind
    of thing a small model latches onto when confused. Clicking one doesn't error, it silently
    discards all progress and returns to the start, which is indistinguishable from real forward
    progress to the no-op/loop detectors. There's essentially never a legitimate reason for the
    agent itself to choose one of these, so they're hidden outright rather than left as a trap.
    """
    elements = page_state.get("elements") or []
    kept = [element for element in elements if not _FLOW_EXIT_LABEL_RE.search((element.get("label") or ""))]
    if len(kept) == len(elements):
        return page_state
    return {**page_state, "elements": kept}


LISTING_PAGE_LABEL_REPEAT_THRESHOLD = 3


_LISTING_ACTION_VERBS = frozenset(
    {"dismiss", "save", "unsave", "apply", "share", "view", "follow", "message", "connect", "hide", "report"}
)


def _label_pattern_key(label: str) -> tuple[str, str] | None:
    """First and last word of a label, used to spot a repeated *pattern* even when the exact
    text differs per card - e.g. accessible labels like 'Dismiss Python Developer job' and
    'Dismiss Full Stack Developer job' share the shape 'Dismiss ... job' but never match as
    identical strings, since the job title in the middle is different every time.

    Only fires when the first word is a known listing/feed action verb (Dismiss, Save, Apply,
    Share, ...) - deliberately conservative, since an unconstrained 'any repeated first+last
    word' rule would also catch a legitimate multi-entry form section (e.g. three 'Remove work
    experience' buttons for three real jobs on the applicant's own resume), which is exactly the
    opposite of a listings page and must stay actionable.
    """
    words = re.findall(r"[a-z]+", label.lower())
    if len(words) < 2 or words[0] not in _LISTING_ACTION_VERBS:
        return None
    return (words[0], words[-1])


def looks_like_a_listing_page(page_state: dict[str, Any]) -> bool:
    """Detects a page that's structurally a feed of many similar cards (a job search results
    page, say) rather than a single application form - regardless of what site it is or what
    words it uses. The tell is repetition: a real form essentially never has three or more
    controls sharing the exact same label (or the same 'first word ... last word' shape, for
    per-card labels like 'Dismiss <job title> job' that embed a varying title), but a feed of
    job/listing cards does (one 'Save' / 'Share' / 'Dismiss ... job' per card). This is what let
    the agent silently click a *different* job card's button each time it revisited the page,
    believing each click was forward progress.
    """
    elements = page_state.get("elements") or []
    label_counts: dict[str, int] = {}
    pattern_counts: dict[tuple[str, str], int] = {}
    for element in elements:
        label = (element.get("label") or "").strip().lower()
        if not label:
            continue
        label_counts[label] = label_counts.get(label, 0) + 1
        pattern_key = _label_pattern_key(label)
        if pattern_key is not None:
            pattern_counts[pattern_key] = pattern_counts.get(pattern_key, 0) + 1
    return any(count >= LISTING_PAGE_LABEL_REPEAT_THRESHOLD for count in label_counts.values()) or any(
        count >= LISTING_PAGE_LABEL_REPEAT_THRESHOLD for count in pattern_counts.values()
    )


_IDENTITY_FIELD_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("email", re.compile(r"e-?mail", re.IGNORECASE)),
    ("phone", re.compile(r"phone\s*number|mobile\s*number", re.IGNORECASE)),
    ("full_name", re.compile(r"full\s*(legal\s*)?name|your\s*name|applicant\s*name", re.IGNORECASE)),
    ("first_name", re.compile(r"first\s*name|given\s*name", re.IGNORECASE)),
    ("last_name", re.compile(r"(family|last|sur)\s*name", re.IGNORECASE)),
)


def _identity_field_values(answer_sheet: dict[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    emails = answer_sheet.get("emails") or []
    phones = answer_sheet.get("phones") or []
    if emails and emails[0]:
        values["email"] = str(emails[0])
    if phones and phones[0]:
        values["phone"] = str(phones[0])
    full_name = (answer_sheet.get("full_name") or "").strip()
    if full_name:
        values["full_name"] = full_name
    name_parts = full_name.split()
    if name_parts:
        values["first_name"] = name_parts[0]
    if len(name_parts) > 1:
        values["last_name"] = name_parts[-1]
    return values


def find_known_field_to_fill(page_state: dict[str, Any], answer_sheet: dict[str, Any]) -> tuple[int, str] | None:
    """Deterministically fill a field we have unambiguous profile data for and that's clearly
    still empty, skipping the model for this one decision - same reasoning as the Apply-button
    shortcut. Only fires when exactly one still-empty field on the page matches, so it never
    guesses between several similarly-labeled fields (e.g. a billing vs. shipping address)."""
    field_values = _identity_field_values(answer_sheet)
    elements = page_state.get("elements") or []
    for field_name, pattern in _IDENTITY_FIELD_PATTERNS:
        value = field_values.get(field_name)
        if not value:
            continue
        matches = [
            element
            for element in elements
            if element.get("tag") in {"input", "textarea"}
            and not (element.get("value") or "").strip()
            and pattern.search((element.get("label") or ""))
        ]
        if len(matches) == 1:
            return matches[0].get("index"), value
    return None


def build_profile_field_lookup(answer_sheet: dict[str, Any]) -> dict[str, str]:
    """A flat, scalar view of known profile facts, keyed for the model to reference by name
    instead of having to retype any of them itself.

    This is the fix for a real failure mode: asked to fill a field with a factual value, a small
    local model doesn't reliably transcribe it - it paraphrases, truncates, or invents a
    plausible-looking substitute (observed in practice: a 'Full name' field filled with a
    fabricated surname that doesn't appear anywhere in the profile). The model is much more
    reliable at *picking the right item from a short list* than at *recalling exact text*, so for
    any field that maps to one of these known facts, the model should choose the key via the
    'fill_from_profile' action and let the code substitute the real, exact value - never asked to
    type it out itself.
    """
    lookup: dict[str, str] = {}
    full_name = (answer_sheet.get("full_name") or "").strip()
    if full_name:
        lookup["full_name"] = full_name
        name_parts = full_name.split()
        if name_parts:
            lookup["first_name"] = name_parts[0]
        if len(name_parts) > 1:
            lookup["last_name"] = name_parts[-1]
    name = answer_sheet.get("name") or {}
    if isinstance(name, dict):
        for key in ("prefix", "first_name", "middle_name", "last_name", "preferred_name"):
            value = (name.get(key) or "").strip()
            if value:
                lookup[key] = value
    if answer_sheet.get("headline"):
        lookup["headline"] = str(answer_sheet["headline"])
    if answer_sheet.get("summary"):
        lookup["summary"] = str(answer_sheet["summary"])
    if answer_sheet.get("current_position"):
        lookup["current_position"] = str(answer_sheet["current_position"])
    if answer_sheet.get("date_of_birth"):
        lookup["date_of_birth"] = str(answer_sheet["date_of_birth"])
    if answer_sheet.get("location"):
        lookup["location"] = str(answer_sheet["location"])
    emails = answer_sheet.get("emails") or []
    if emails and emails[0]:
        lookup["email"] = str(emails[0])
    phones = answer_sheet.get("phones") or []
    if phones and phones[0]:
        lookup["phone"] = str(phones[0])
    addresses = [item for item in answer_sheet.get("addresses") or [] if isinstance(item, dict)]
    if addresses:
        address = addresses[0]
        address_parts = [
            address.get("room_flat_floor"),
            address.get("building_number"),
            address.get("street_address"),
            address.get("local_area"),
            address.get("city"),
            address.get("state_province"),
            address.get("zip_code"),
            address.get("country"),
        ]
        lookup["address"] = ", ".join(str(part).strip() for part in address_parts if part)
        for key in ("country", "state_province", "city", "zip_code", "local_area", "street_address", "nearby_landmark"):
            value = (address.get(key) or "").strip()
            if value:
                lookup[key] = value
    for compensation in answer_sheet.get("compensation") or []:
        if not isinstance(compensation, dict):
            continue
        prefix = "expected_salary" if compensation.get("expected") else "current_salary"
        for key in ("currency", "fixed_amount", "variable_amount", "esops", "joining_bonus", "start_date", "end_date"):
            value = compensation.get(key)
            if value not in (None, ""):
                lookup.setdefault(f"{prefix}_{key}", str(value))
                if key.endswith("_amount"):
                    lookup.setdefault(f"{prefix}_{key.removesuffix('_amount')}", str(value))
        if compensation.get("notes"):
            lookup.setdefault(f"{prefix}_notes", str(compensation["notes"]))
    for link in answer_sheet.get("public_profiles") or []:
        if not isinstance(link, dict):
            continue
        url = (link.get("url") or "").strip()
        label = (link.get("label") or "").strip().lower()
        if not url:
            continue
        if "linkedin" in url.lower() or "linkedin" in label:
            lookup.setdefault("linkedin_url", url)
        elif "github" in url.lower() or "github" in label:
            lookup.setdefault("github_url", url)
        else:
            lookup.setdefault("portfolio_url", url)
    return lookup


# --- Session registry and orchestration (Playwright imported lazily so the app
# still runs without the optional dependency installed) ---


@dataclass
class SubmitAuthorization:
    application_id: str
    token: str
    page_url: str
    page_signature: str
    element_index: int
    element_fingerprint: str
    expires_at_monotonic: float
    used: bool = False


@dataclass
class ApplierSession:
    application_id: str
    task: asyncio.Task | None = None
    context: Any = None
    human_event: asyncio.Event = field(default_factory=asyncio.Event)
    submit_event: asyncio.Event = field(default_factory=asyncio.Event)
    pending_submit: SubmitAuthorization | None = None
    confirmed_submit_token: str | None = None
    cancelled: bool = False


_SESSIONS: dict[str, ApplierSession] = {}


def get_active_session(application_id: str) -> ApplierSession | None:
    return _SESSIONS.get(application_id)


def _issue_submit_confirmation(
    applier_session: ApplierSession,
    page_state: dict[str, Any],
    submit_index: int,
    *,
    ttl_seconds: float = SUBMIT_CONFIRMATION_TTL_S,
) -> SubmitAuthorization:
    element = _find_element(page_state, submit_index)
    if not is_submit_like_element(element, page_state):
        raise ActionExecutionError("Refused to request confirmation for a control that is not a submit control.")
    authorization = SubmitAuthorization(
        application_id=applier_session.application_id,
        token=secrets.token_urlsafe(32),
        page_url=str(page_state.get("url") or ""),
        page_signature=_page_signature(page_state),
        element_index=submit_index,
        element_fingerprint=_element_fingerprint(element),
        expires_at_monotonic=time.monotonic() + ttl_seconds,
    )
    applier_session.pending_submit = authorization
    applier_session.confirmed_submit_token = None
    return authorization


def _consume_submit_confirmation(
    applier_session: ApplierSession,
    page_state: dict[str, Any],
    submit_index: int,
) -> SubmitAuthorization:
    authorization = applier_session.pending_submit
    confirmed_token = applier_session.confirmed_submit_token
    # Consume server-side state before the browser click. A failed/stale click must be confirmed
    # again instead of reusing an approval for a potentially changed DOM.
    applier_session.pending_submit = None
    applier_session.confirmed_submit_token = None
    if authorization is None or confirmed_token is None:
        raise ActionExecutionError("Submit click requires a fresh human confirmation.")
    if not secrets.compare_digest(authorization.token, confirmed_token):
        raise ActionExecutionError("Submit confirmation token did not match the pending submission.")
    if time.monotonic() > authorization.expires_at_monotonic:
        raise ActionExecutionError("Submit confirmation expired before it could be used.")
    element = _find_element(page_state, submit_index)
    if (
        authorization.application_id != applier_session.application_id
        or authorization.element_index != submit_index
        or authorization.page_url != str(page_state.get("url") or "")
        or authorization.page_signature != _page_signature(page_state)
        or authorization.element_fingerprint != _element_fingerprint(element)
        or not is_submit_like_element(element, page_state)
    ):
        raise ActionExecutionError("The page or submit control changed after confirmation; confirmation is required again.")
    return authorization


def browser_profile_path(settings: Settings, *, user_id: str | None, profile_id: str) -> Path:
    """Return an owner-isolated persistent Chromium profile path without exposing IDs on disk."""
    principal = f"user:{user_id}" if user_id else f"profile:{profile_id}"
    principal_hash = hashlib.sha256(principal.encode("utf-8")).hexdigest()[:24]
    return Path(settings.job_applier_user_data_dir) / f"principal-{principal_hash}"


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _log_step(db_session: Session, application: JobApplication, action: str, detail: str) -> None:
    entry = {"ts": _now().isoformat(), "action": action, "detail": detail}
    application.step_log = [*application.step_log, entry]
    application.current_step = detail
    application.updated_at = _now()
    db_session.commit()


def _set_status(db_session: Session, application: JobApplication, status: str, *, error_message: str | None = None) -> None:
    application.status = status
    if error_message is not None:
        application.error_message = error_message
    application.updated_at = _now()
    db_session.commit()


def _set_thinking_hint(db_session: Session, application: JobApplication, note: str) -> None:
    """Updates the transient current_step field (what the UI shows in the status card) without
    appending a new step_log entry. Used to signal 'actively working, not stuck' between one
    logged step and the next - a slow model call can otherwise leave the UI showing whatever the
    *previous* step said for a long time, indistinguishable from the session having hung."""
    application.current_step = note
    application.updated_at = _now()
    db_session.commit()


def reconcile_stale_applications(db_session: Session) -> int:
    """Fail out any JobApplication left in an active status from a previous process.

    Session state (the running task, the pause events, the Playwright context) only ever
    lives in the module-level `_SESSIONS` dict, which starts empty every time the process
    boots. Any DB row still claiming to be pending/running/awaiting-* at startup is therefore
    a ghost from a crash or restart (e.g. `uvicorn --reload` picking up a code change) - left
    alone it would permanently block that profile from starting a new application, since
    `start_application` refuses to start a second one while an active row exists.
    """
    stale = list(
        db_session.scalars(select(JobApplication).where(JobApplication.status.in_(ACTIVE_STATUSES)))
    )
    for application in stale:
        _set_status(
            db_session,
            application,
            "failed",
            error_message="Interrupted by a server restart. Start a new application if needed.",
        )
    return len(stale)


def start_application(
    db_session: Session,
    settings: Settings,
    profile: Profile,
    job_url: str,
    document_id: str | None = None,
) -> JobApplication:
    validated_job_url = validate_job_url(job_url)
    try:
        import playwright  # noqa: F401
    except ImportError as exc:
        raise JobApplierUnavailableError(
            'Playwright is not installed. Run `pip install -e ".[job-applier]"` then `playwright install chromium`.'
        ) from exc

    if profile.user_id:
        existing_query = (
            select(JobApplication)
            .join(Profile, JobApplication.profile_id == Profile.id)
            .where(Profile.user_id == profile.user_id, JobApplication.status.in_(ACTIVE_STATUSES))
        )
    else:
        existing_query = select(JobApplication).where(
            JobApplication.profile_id == profile.id,
            JobApplication.status.in_(ACTIVE_STATUSES),
        )
    existing = db_session.scalar(existing_query)
    if existing is not None:
        raise ValueError("This user already has a job application in progress.")

    resume_document = resolve_resume_document(db_session, profile, document_id)

    application = JobApplication(
        profile_id=profile.id,
        document_id=resume_document.id if resume_document else None,
        job_url=validated_job_url,
        status="pending",
    )
    db_session.add(application)
    db_session.commit()
    db_session.refresh(application)

    applier_session = ApplierSession(application_id=application.id)
    _SESSIONS[application.id] = applier_session
    applier_session.task = asyncio.create_task(
        _run_session(
            applier_session,
            settings,
            application_id=application.id,
            profile_id=profile.id,
            job_url=validated_job_url,
            resume_path=resume_document.storage_path if resume_document else None,
        )
    )
    return application


def resume_after_human(application_id: str) -> None:
    applier_session = _SESSIONS.get(application_id)
    if applier_session is None:
        raise ValueError("No active browser session for this application.")
    applier_session.human_event.set()


def confirm_submit(application_id: str) -> None:
    applier_session = _SESSIONS.get(application_id)
    if applier_session is None:
        raise ValueError("No active browser session for this application.")
    authorization = applier_session.pending_submit
    if authorization is None:
        raise ValueError("No submit control is currently awaiting confirmation.")
    if time.monotonic() > authorization.expires_at_monotonic:
        applier_session.pending_submit = None
        applier_session.confirmed_submit_token = None
        raise ValueError("Submit confirmation expired; inspect the current page and try again.")
    if applier_session.confirmed_submit_token is not None:
        raise ValueError("This submit action has already been confirmed.")
    applier_session.confirmed_submit_token = authorization.token
    applier_session.submit_event.set()


def cancel_application(db_session: Session, application: JobApplication) -> None:
    applier_session = _SESSIONS.get(application.id)
    if applier_session is not None:
        applier_session.cancelled = True
        applier_session.pending_submit = None
        applier_session.confirmed_submit_token = None
        applier_session.human_event.set()
        applier_session.submit_event.set()
        if applier_session.task is not None:
            applier_session.task.cancel()
    _set_status(db_session, application, "cancelled")


async def _validate_navigation_destination(url: str) -> str:
    if url == "about:blank":
        return url
    return await asyncio.to_thread(validate_job_url, url)


async def _install_navigation_guard(context: Any) -> None:
    """Block unsafe navigation, redirect, and subresource destinations before they are fetched."""
    validated_asset_origins: dict[tuple[str, str, int | None], float] = {}

    async def guard(route: Any, request: Any) -> None:
        try:
            request_url = str(request.url)
            if request_url != "about:blank":
                # Cheap checks (scheme, credentials, literal private IPs) are never cached.
                validate_job_url(request_url, resolve_dns=False)
            navigation_marker = getattr(request, "is_navigation_request", False)
            is_navigation = navigation_marker() if callable(navigation_marker) else bool(navigation_marker)
            parsed = urlsplit(request_url)
            origin_key = (parsed.scheme.lower(), parsed.hostname or "", parsed.port)
            if not is_navigation and validated_asset_origins.get(origin_key, 0.0) > time.monotonic():
                await route.continue_()
                return
            await _validate_navigation_destination(request.url)
            if not is_navigation:
                # Avoid a DNS lookup per image/script while keeping every navigation and redirect
                # freshly resolved. Structural/literal-IP validation still runs on every request.
                validated_asset_origins[origin_key] = time.monotonic() + 30.0
        except UnsafeJobURLError as exc:
            LOGGER.warning(
                "job_applier_navigation_blocked url=%s reason=%s",
                redact_url_for_log(request.url),
                exc,
            )
            await route.abort("blockedbyclient")
            return
        await route.continue_()

    await context.route("**/*", guard)


async def _capture_page_state(page: Any) -> dict[str, Any]:
    try:
        return await page.evaluate(_CAPTURE_SCRIPT)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - e.g. "execution context was destroyed" mid-navigation
        LOGGER.debug("job_applier_capture_failed error_type=%s", exc.__class__.__name__)
        return {
            "url": getattr(page, "url", None),
            "title": None,
            "elements": [],
            "capture_error": f"Page capture failed ({exc.__class__.__name__}).",
        }


async def _capture_screenshot(page: Any) -> str | None:
    """Base64-encoded JPEG of the current viewport (not the full scrollable page - that would
    balloon both the payload and the model's job), for feeding to a vision-capable model
    alongside the DOM element list. Best-effort: screenshotting can fail for the same
    mid-navigation reasons _capture_page_state can, and a missing screenshot should degrade to
    text-only rather than take down the session."""
    try:
        screenshot_bytes = await page.screenshot(type="jpeg", quality=60)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - non-fatal, vision is a bonus signal not a dependency
        LOGGER.debug("job_applier_screenshot_failed error_type=%s", exc.__class__.__name__)
        return None
    return base64.b64encode(screenshot_bytes).decode("ascii")


def _select_active_page(context: Any, tracked_page: Any) -> Any:
    """Many ATS flows (and LinkedIn's own 'Apply' / 'Apply on company site' links) open the
    real application in a new browser tab (target="_blank") rather than the current one.
    Playwright doesn't follow that automatically - a page we opened stays the page we're
    talking to even after the user's focus (and the real form) has moved to a new tab. Follow
    the most recently opened tab in this context so the agent doesn't keep acting on one nobody
    is looking at anymore."""
    open_pages = [p for p in context.pages if not p.is_closed()]
    if not open_pages:
        return tracked_page
    newest = open_pages[-1]
    if tracked_page in open_pages and newest is tracked_page:
        return tracked_page
    return newest


def _page_signature(page_state: dict[str, Any]) -> str:
    """A fingerprint of 'what the page looks like right now', used to detect when an action
    had no observable effect (e.g. a click that lands on something inert). Includes each
    element's value so a successful fill still counts as a change even if nothing else moved."""
    elements = page_state.get("elements") or []
    fingerprint = [
        (el.get("tag"), el.get("type"), el.get("name"), el.get("label"), el.get("value"))
        for el in elements
    ]
    return json.dumps([page_state.get("url"), fingerprint], sort_keys=True, default=str)


_ELEMENT_KIND_SCRIPT = (
    "el => ({"
    "isFormControl: ['input', 'textarea', 'select'].includes(el.tagName.toLowerCase()), "
    "isEditable: el.isContentEditable, "
    "role: el.getAttribute('role'), "
    "isNavigationLink: el.tagName.toLowerCase() === 'a' && !!el.getAttribute('href')"
    "})"
)
_SUBMIT_KIND_SCRIPT = (
    "el => ({"
    "tag: el.tagName.toLowerCase(), "
    "type: el.getAttribute('type'), "
    "effectiveType: 'type' in el ? el.type : null, "
    "name: el.getAttribute('name'), "
    "insideForm: !!el.closest('form'), "
    "isSubmitControl: !!el.form && ("
    "(el.tagName.toLowerCase() === 'button' && el.type === 'submit') || "
    "(el.tagName.toLowerCase() === 'input' && ['submit', 'image'].includes(el.type))"
    ")"
    "})"
)
_EDITABLE_ROLES = {"textbox", "combobox", "searchbox", "spinbutton", "listbox"}


async def _coerce_to_fillable_action(locator: Any, requested_kind: str) -> str:
    """Small local models sometimes pick the right element but the wrong verb - e.g. asking
    to 'fill' a <button>. Downgrade fill/select to a click in that case rather than failing
    outright, since the target is almost always still meaningful (e.g. a custom dropdown that
    opens on click, or a button being mistaken for a field).

    Real hyperlinks (<a href>) are deliberately excluded from this: clicking a link navigates
    away, and a wrong guess there is far more damaging than a failed fill - it can bounce the
    whole session back to an earlier step (e.g. a site logo or "sign in" link mistaken for a
    field) while looking like legitimate forward progress. A link only gets clicked when the
    model explicitly asks for a click."""
    if requested_kind not in {"fill", "select"}:
        return requested_kind
    try:
        info = await locator.evaluate(_ELEMENT_KIND_SCRIPT, timeout=ACTION_TIMEOUT_MS)
    except Exception:  # noqa: BLE001 - let the real action raise its own descriptive error
        return requested_kind
    if info.get("isFormControl") or info.get("isEditable") or info.get("role") in _EDITABLE_ROLES:
        return requested_kind
    if info.get("isNavigationLink"):
        return requested_kind
    return "click"


def _find_element(page_state: dict[str, Any] | None, index: int | None) -> dict[str, Any] | None:
    if page_state is None or index is None:
        return None
    for element in page_state.get("elements") or []:
        if element.get("index") == index:
            return element
    return None


def _describe_element(page_state: dict[str, Any] | None, index: int | None) -> str:
    """A human-readable identifier for a captured element, used in step-log messages so a
    stuck/looping session can actually be diagnosed from the log (tag + label) instead of just
    an opaque index that means nothing without re-inspecting the live page."""
    element = _find_element(page_state, index)
    if element is not None:
        tag = element.get("tag") or "element"
        label = (element.get("label") or "").strip()
        return f"<{tag}> {label!r}" if label else f"<{tag}> #{index}"
    return f"element {index}"


_PLACEHOLDER_VALUE_RE = re.compile(
    r"123 main st|anytown|\bexample\.com\b|john\.?doe|jane\.?doe|555-0100|000-000-0000|lorem ipsum",
    re.IGNORECASE,
)


def reject_fill_reason(existing_value: str | None, new_value: str) -> str | None:
    """Returns a reason to refuse a fill/select, or None if it's fine to proceed. Two
    independent guardrails aimed at the same failure mode: a confused model overwriting good
    data with fabricated data.

    1. Never silently replace an already-filled value with a *different* one. A field that
       already has a real answer (e.g. auto-filled from the profile) should never get clobbered
       without a human's say-so - in practice this is exactly how a correctly auto-filled email
       address got overwritten with a fabricated street address.
    2. Refuse values that match textbook LLM placeholder patterns ("123 Main St, Anytown, USA",
       "john.doe@example.com", etc.). A model asked to fill a required field it has no real data
       for will sometimes invent a plausible-looking placeholder instead of admitting it doesn't
       know, despite being explicitly told not to - this is a last-resort backstop, not a
       replacement for the model behaving correctly.
    """
    existing = (existing_value or "").strip()
    new = (new_value or "").strip()
    if existing and new and existing != new:
        return "it already has a different non-empty value"
    if new and _PLACEHOLDER_VALUE_RE.search(new):
        return "the requested value looks like a fabricated placeholder, not real profile data"
    return None


_GENERIC_OVERLAP_WORDS = frozenset(
    {
        # Common English stopwords/connectors - carry no field-identifying information.
        "the", "and", "for", "with", "this", "that", "from", "into", "your", "you", "are", "was",
        "were", "have", "has", "will", "can", "should", "would", "could", "not", "but", "its",
        # Domain-generic nouns/verbs that show up in almost every label or reasoning sentence in
        # this app regardless of which specific element is meant - real words, but useless for
        # telling two different elements apart (e.g. both "Apply" and "Dismiss ... job" mention
        # "job", which would otherwise look like a match).
        "job", "form", "field", "button", "application", "screen", "page", "element", "click",
        "fill", "select", "enter", "value", "required", "current", "next", "step",
    }
)


def reasoning_mentions_target(reasoning: str | None, element_label: str | None) -> bool:
    """Cheap sanity check: does the model's stated reasoning actually reference the element
    it's targeting? The prompt explicitly asks it to name the element by label before acting -
    if the reasoning talks about one field (e.g. 'Current Address') while the index it actually
    submits points at a completely different one (e.g. 'Email'), that's exactly the reasoning/
    action mismatch that let a real email address get overwritten with a fabricated one. This
    doesn't require the model to be smarter, just makes that specific failure mode catchable
    regardless of which model is running.

    Generic connector/domain words (see _GENERIC_OVERLAP_WORDS) are excluded from the overlap
    check - without that, reasoning about clicking 'Apply' and a target actually labeled
    'Dismiss ... job' would count as a match purely because both sentences contain the word
    'job', letting exactly the kind of wrong click this check exists to catch slip through.
    """
    if not reasoning or not element_label:
        return True  # nothing concrete to check against - don't block on missing data
    reasoning_words = set(re.findall(r"[a-z]{3,}", reasoning.lower())) - _GENERIC_OVERLAP_WORDS
    label_words = set(re.findall(r"[a-z]{3,}", element_label.lower())) - _GENERIC_OVERLAP_WORDS
    if not label_words:
        return True
    return bool(reasoning_words & label_words)


def _with_model_reasoning(detail: str, action: dict[str, Any]) -> str:
    """Record that reasoning existed without persisting content that may repeat applicant PII."""
    reasoning = (action.get("reasoning") or "").strip()
    return f"{detail} (model supplied reasoning)" if reasoning else detail


async def _live_submit_semantics(locator: Any) -> dict[str, Any]:
    try:
        result = await locator.evaluate(_SUBMIT_KIND_SCRIPT, timeout=ACTION_TIMEOUT_MS)
    except Exception:  # noqa: BLE001 - captured DOM metadata remains a conservative fallback
        return {}
    return result if isinstance(result, dict) else {}


def _authorize_submit_click(
    authorization: SubmitAuthorization | None,
    page_state: dict[str, Any] | None,
    index: int | None,
) -> None:
    if authorization is None:
        raise ActionExecutionError("Refused to click a submit control without fresh human confirmation.")
    if authorization.used:
        raise ActionExecutionError("Refused to reuse a submit confirmation.")
    if time.monotonic() > authorization.expires_at_monotonic:
        raise ActionExecutionError("Submit confirmation expired before the click.")
    element = _find_element(page_state, index)
    if (
        index is None
        or authorization.element_index != index
        or authorization.page_url != str((page_state or {}).get("url") or "")
        or authorization.page_signature != _page_signature(page_state or {})
        or authorization.element_fingerprint != _element_fingerprint(element)
    ):
        raise ActionExecutionError("Refused submit because the confirmed page or control changed.")
    authorization.used = True


async def _execute_action(
    page: Any,
    action: dict[str, Any],
    resume_path: str | None,
    page_state: dict[str, Any] | None = None,
    *,
    submit_authorization: SubmitAuthorization | None = None,
) -> str:
    index = action.get("index")
    locator = page.locator(f'[data-ja-idx="{index}"]')
    requested_kind = action["action"]
    description = _describe_element(page_state, index)

    if requested_kind not in {"fill", "select", "click", "upload_resume"}:
        raise InvalidAgentActionError(f"Cannot execute action: {requested_kind}")

    target_label = (_find_element(page_state, index) or {}).get("label")
    if not reasoning_mentions_target(action.get("reasoning"), target_label):
        raise ActionExecutionError(
            f"Refused to {requested_kind} {description}: the stated reasoning doesn't seem to be "
            "about this element."
        )

    if requested_kind in {"fill", "select"}:
        existing_value = (_find_element(page_state, index) or {}).get("value")
        reject_reason = reject_fill_reason(existing_value, str(action.get("value") or ""))
        if reject_reason is not None:
            raise ActionExecutionError(f"Refused to {requested_kind} {description}: {reject_reason}")

    try:
        kind = await _coerce_to_fillable_action(locator, requested_kind)
        corrected_note = "" if kind == requested_kind else f" (was asked to {requested_kind}, clicked instead)"

        if kind == "click":
            captured_element = _find_element(page_state, index) or {}
            live_element = {**captured_element, **(await _live_submit_semantics(locator))}
            if is_submit_like_element(live_element, page_state):
                _authorize_submit_click(submit_authorization, page_state, index)
            href = captured_element.get("href")
            if href:
                await _validate_navigation_destination(str(href))

        if kind == "fill":
            await locator.fill(str(action.get("value") or ""), timeout=ACTION_TIMEOUT_MS)
            return f"Filled {description} with an approved value"
        if kind == "select":
            await locator.select_option(label=str(action.get("value") or ""), timeout=ACTION_TIMEOUT_MS)
            return f"Selected an approved option on {description}"
        if kind == "click":
            await locator.click(timeout=ACTION_TIMEOUT_MS)
            return f"Clicked {description}{corrected_note}"
        if not resume_path:
            return "No resume file was available to upload."
        await locator.set_input_files(resume_path, timeout=ACTION_TIMEOUT_MS)
        return f"Uploaded resume to {description}"
    except asyncio.CancelledError:
        raise
    except ActionExecutionError:
        # Policy refusals (including submit-token checks) are deliberate and
        # safe to surface to the control loop. Do not erase their reason under
        # the generic browser/DOM failure wrapper below.
        raise
    except UnsafeJobURLError as exc:
        # Preserve the controlled SSRF refusal while keeping the executor's
        # public exception contract consistent.
        raise ActionExecutionError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - stale/missing element, detached frame, etc.
        LOGGER.debug(
            "job_applier_action_failed action=%s error_type=%s",
            requested_kind,
            exc.__class__.__name__,
        )
        raise ActionExecutionError(
            f"Could not {requested_kind} {description} ({exc.__class__.__name__})."
        ) from exc


async def _execute_with_progress_check(
    page: Any,
    action: dict[str, Any],
    resume_path: str | None,
    before_state: dict[str, Any],
    *,
    submit_authorization: SubmitAuthorization | None = None,
) -> tuple[str, bool]:
    """Runs the action and reports whether the page visibly changed afterward. Raises
    ActionExecutionError exactly as _execute_action does - the caller handles that."""
    detail = await _execute_action(
        page,
        action,
        resume_path,
        before_state,
        submit_authorization=submit_authorization,
    )
    after_state = await _capture_page_state(page)
    changed = _page_signature(after_state) != _page_signature(before_state)
    return detail, changed


async def _await_human(applier_session: ApplierSession, application_id: str, reason: str) -> bool:
    """Pause the session until a human resumes it. Returns True if the session was cancelled
    while waiting (caller should stop the loop), False if it should continue."""
    with session_scope() as db_session:
        application = db_session.get(JobApplication, application_id)
        _log_step(db_session, application, "need_human", reason)
        _set_status(db_session, application, "awaiting_human")
    applier_session.human_event.clear()
    await applier_session.human_event.wait()
    if applier_session.cancelled:
        return True
    with session_scope() as db_session:
        application = db_session.get(JobApplication, application_id)
        _set_status(db_session, application, "running")
    return False


async def _run_session(
    applier_session: ApplierSession,
    settings: Settings,
    *,
    application_id: str,
    profile_id: str,
    job_url: str,
    resume_path: str | None,
) -> None:
    from playwright.async_api import async_playwright

    with session_scope() as db_session:
        application = db_session.get(JobApplication, application_id)
        profile = db_session.get(Profile, profile_id)
        if application is None or profile is None:
            return
        answer_sheet = build_answer_sheet(profile)
        profile_owner_id = profile.user_id
        _set_status(db_session, application, "running")

    profile_field_lookup = build_profile_field_lookup(answer_sheet)
    client = create_settings_client(settings)
    # A vision model has to be the one interpreting the image, so it takes priority whenever set.
    model = settings.job_applier_vision_model or settings.job_applier_model or settings.openai_model
    vision_enabled = bool(settings.job_applier_vision_model)
    chromium_profile_dir = browser_profile_path(
        settings,
        user_id=profile_owner_id,
        profile_id=profile_id,
    )
    chromium_profile_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        chromium_profile_dir.chmod(0o700)
    except OSError:
        pass

    try:
        async with async_playwright() as playwright_instance:
            context = await playwright_instance.chromium.launch_persistent_context(
                str(chromium_profile_dir),
                headless=settings.job_applier_headless,
            )
            applier_session.context = context
            try:
                await _install_navigation_guard(context)
                page = await context.new_page()
                await _validate_navigation_destination(job_url)
                await page.goto(job_url)
                await _validate_navigation_destination(str(page.url))

                consecutive_failures = 0
                recent_signatures: list[str] = []

                for _ in range(settings.job_applier_max_steps):
                    if applier_session.cancelled:
                        break

                    active_page = _select_active_page(context, page)
                    if active_page is not page:
                        page = active_page
                        try:
                            await page.wait_for_load_state("domcontentloaded", timeout=5000)
                        except Exception:  # noqa: BLE001 - best-effort settle before reading it
                            pass
                        await _validate_navigation_destination(str(page.url))
                        with session_scope() as db_session:
                            application = db_session.get(JobApplication, application_id)
                            _log_step(
                                db_session,
                                application,
                                "tab_switch",
                                f"Following new tab: {redact_url_for_log(str(page.url))}",
                            )
                        consecutive_failures = 0
                        recent_signatures.clear()

                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        cancelled = await _await_human(
                            applier_session,
                            application_id,
                            f"Stuck after {consecutive_failures} failed attempts in a row - the agent may be "
                            "confused by this page. Check the browser: complete the stuck step yourself if you "
                            "can, or just click Resume to let it try again from the current state.",
                        )
                        if cancelled:
                            break
                        consecutive_failures = 0
                        recent_signatures.clear()
                        continue

                    await _validate_navigation_destination(str(page.url))
                    page_state = await _capture_page_state(page)
                    if page_state.get("capture_error"):
                        # The page is almost certainly mid-navigation (common between Workday's
                        # application steps) - wait a beat and re-read it rather than burning an
                        # LLM call, and don't count this against the stuck counter since it isn't
                        # a decision the agent got wrong.
                        await asyncio.sleep(0.5)
                        continue
                    page_state = strip_flow_exit_elements(page_state)

                    # A "successful" action can still be a step backwards (e.g. a click that
                    # bounces the flow back to an earlier screen) - that looks like progress to
                    # the no-op check above since the page DID change, so it never trips the
                    # stuck counter and can cycle forever. Catch it by noticing we've landed back
                    # on a page we've already seen recently.
                    current_signature = _page_signature(page_state)
                    if current_signature in recent_signatures:
                        cancelled = await _await_human(
                            applier_session,
                            application_id,
                            "The agent seems to be going in circles - this page has already been seen a "
                            "few steps ago, so something is bouncing it back to an earlier step. Check the "
                            "browser and continue manually if you can, or click Resume to let it try again.",
                        )
                        if cancelled:
                            break
                        consecutive_failures = 0
                        recent_signatures.clear()
                        continue
                    recent_signatures.append(current_signature)
                    if len(recent_signatures) > LOOP_HISTORY_LIMIT:
                        recent_signatures.pop(0)

                    apply_index = find_unique_apply_button(page_state)
                    if apply_index is not None:
                        # Skip the model entirely for this one decision - there's exactly one
                        # element on the page unambiguously labeled "Apply", so there's no
                        # judgment call to make.
                        try:
                            detail, changed = await _execute_with_progress_check(
                                page, {"action": "click", "index": apply_index}, resume_path, page_state
                            )
                        except ActionExecutionError as exc:
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(db_session, application, "error", str(exc))
                            consecutive_failures += 1
                            continue
                        consecutive_failures = 0 if changed else consecutive_failures + 1
                        if not changed:
                            detail = f"{detail} - but the page didn't change, so this may not have worked."
                        with session_scope() as db_session:
                            application = db_session.get(JobApplication, application_id)
                            _log_step(db_session, application, "click", f"Auto-clicked Apply button: {detail}")
                        continue

                    field_match = find_known_field_to_fill(page_state, answer_sheet)
                    if field_match is not None:
                        # Same reasoning as the Apply-button shortcut: name/email/phone matched
                        # to a single, still-empty field is a mechanical lookup, not a judgment
                        # call - skip the model for it entirely.
                        field_index, field_value = field_match
                        try:
                            detail, changed = await _execute_with_progress_check(
                                page,
                                {"action": "fill", "index": field_index, "value": field_value},
                                resume_path,
                                page_state,
                            )
                        except ActionExecutionError as exc:
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(db_session, application, "error", str(exc))
                            consecutive_failures += 1
                            continue
                        consecutive_failures = 0 if changed else consecutive_failures + 1
                        if not changed:
                            detail = f"{detail} - but the page didn't change, so this may not have worked."
                        with session_scope() as db_session:
                            application = db_session.get(JobApplication, application_id)
                            _log_step(db_session, application, "fill", f"Auto-filled known field: {detail}")
                        continue

                    if looks_like_a_listing_page(page_state):
                        # Neither deterministic shortcut fired above (both require a *unique*
                        # match, so they're safe even here), which means this page is nothing
                        # but repeated card actions - there's no well-defined "right" choice for
                        # the model to make, only different job cards to accidentally click into.
                        cancelled = await _await_human(
                            applier_session,
                            application_id,
                            "This looks like a job search results/listings page - several elements "
                            "share identical labels (e.g. separate Save/Share/Dismiss buttons per "
                            "card), not a single application form. Open the specific job posting "
                            "yourself, then click Resume.",
                        )
                        if cancelled:
                            break
                        consecutive_failures = 0
                        recent_signatures.clear()
                        continue

                    with session_scope() as db_session:
                        application = db_session.get(JobApplication, application_id)
                        step_log = list(application.step_log)

                    screenshot_base64 = await _capture_screenshot(page) if vision_enabled else None
                    messages = build_agent_messages(
                        page_state=page_state,
                        answer_sheet=answer_sheet,
                        resume_available=bool(resume_path),
                        step_log=step_log,
                        screenshot_base64=screenshot_base64,
                    )

                    LOGGER.info(
                        "job_applier_llm_request application_id=%s model=%s url=%s elements=%d "
                        "screenshot=%s",
                        application_id,
                        model,
                        redact_url_for_log(str(page_state.get("url") or "")),
                        len(page_state.get("elements") or []),
                        bool(screenshot_base64),
                    )
                    with session_scope() as db_session:
                        application = db_session.get(JobApplication, application_id)
                        _set_thinking_hint(
                            db_session,
                            application,
                            f"Thinking... waiting on {model} to decide the next action "
                            f"(started {_now().strftime('%H:%M:%S')} UTC).",
                        )

                    llm_started_at = time.monotonic()
                    try:
                        response = await asyncio.to_thread(
                            client.chat.completions.create,
                            model=model,
                            temperature=0,
                            response_format={"type": "json_object"},
                            messages=messages,
                            timeout=LLM_REQUEST_TIMEOUT_S,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - a hung/failed request must not block forever
                        llm_duration_s = time.monotonic() - llm_started_at
                        LOGGER.warning(
                            "job_applier_llm_request_failed application_id=%s duration_s=%.1f error_type=%s",
                            application_id,
                            llm_duration_s,
                            exc.__class__.__name__,
                        )
                        record_llm_exchange(
                            settings.job_applier_llm_log_path,
                            application_id=application_id,
                            model=model,
                            messages=messages,
                            raw_response="",
                            duration_s=llm_duration_s,
                            parsed_action=None,
                            parse_error=f"request failed: {exc.__class__.__name__}",
                        )
                        with session_scope() as db_session:
                            application = db_session.get(JobApplication, application_id)
                            _log_step(
                                db_session,
                                application,
                                "error",
                                f"Model request failed or timed out after {llm_duration_s:.0f}s "
                                f"({exc.__class__.__name__}).",
                            )
                        consecutive_failures += 1
                        continue
                    llm_duration_s = time.monotonic() - llm_started_at
                    content = response.choices[0].message.content or "{}"

                    LOGGER.info(
                        "job_applier_llm_response application_id=%s duration_s=%.1f chars=%d sha256=%s",
                        application_id,
                        llm_duration_s,
                        len(content),
                        hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16],
                    )

                    action: dict[str, Any] | None
                    parse_error_text: str | None
                    try:
                        action = parse_agent_action(content)
                        parse_error_text = None
                    except InvalidAgentActionError as exc:
                        action = None
                        parse_error_text = str(exc)

                    # Store only sizes/hashes and non-sensitive action metadata. The prompt and
                    # raw model content can contain the applicant's full profile and form values.
                    record_llm_exchange(
                        settings.job_applier_llm_log_path,
                        application_id=application_id,
                        model=model,
                        messages=messages,
                        raw_response=content,
                        duration_s=llm_duration_s,
                        parsed_action=action,
                        parse_error=parse_error_text,
                    )

                    if action is None:
                        LOGGER.warning(
                            "job_applier_action_parse_failed application_id=%s error=%s response_sha256=%s",
                            application_id,
                            parse_error_text,
                            hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16],
                        )
                        with session_scope() as db_session:
                            application = db_session.get(JobApplication, application_id)
                            _log_step(
                                db_session, application, "error", f"Could not parse model action: {parse_error_text}"
                            )
                        consecutive_failures += 1
                        continue

                    if action["action"] == "fill_from_profile":
                        # Substitute the real, exact value ourselves rather than trusting
                        # anything the model typed - this is the whole point of the action:
                        # the model picks a KEY, the code supplies the ground-truth VALUE.
                        field_key = action.get("profile_field")
                        resolved_value = profile_field_lookup.get(field_key) if isinstance(field_key, str) else None
                        if resolved_value is None:
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(
                                    db_session,
                                    application,
                                    "error",
                                    f"Model asked to fill from profile_field {field_key!r}, which "
                                    "isn't a known profile field.",
                                )
                            consecutive_failures += 1
                            continue
                        action = {**action, "action": "fill", "value": resolved_value}

                    if action["action"] == "need_human":
                        cancelled = await _await_human(applier_session, application_id, action["reason"])
                        if cancelled:
                            break
                        consecutive_failures = 0
                        continue

                    if action["action"] == "ready_to_submit":
                        # Don't just trust the model's self-assessment - it has claimed a form
                        # was complete while fields the app already knows are required (and
                        # still empty) were sitting unfilled. Check the same required_fields
                        # list the model was given before ever asking a human to confirm a
                        # submission that would fail anyway.
                        still_empty = summarize_progress(page_state)["required_fields_still_empty"]
                        if still_empty:
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(
                                    db_session,
                                    application,
                                    "error",
                                    "Model claimed the form was ready to submit, but these "
                                    f"required fields are still empty: {', '.join(still_empty)}. "
                                    "Refusing to ask for submit confirmation until they're "
                                    "actually filled.",
                                )
                            consecutive_failures += 1
                            continue

                        applier_session.submit_event.clear()
                        try:
                            pending_submit = _issue_submit_confirmation(
                                applier_session,
                                page_state,
                                action["submit_index"],
                                ttl_seconds=float(settings.job_applier_submit_confirmation_ttl_seconds),
                            )
                        except ActionExecutionError as exc:
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(db_session, application, "error", str(exc))
                            consecutive_failures += 1
                            continue

                        with session_scope() as db_session:
                            application = db_session.get(JobApplication, application_id)
                            _log_step(
                                db_session,
                                application,
                                "ready_to_submit",
                                _with_model_reasoning(
                                    "Form looks complete. Waiting for human confirmation before submitting.",
                                    action,
                                ),
                            )
                            _set_status(db_session, application, "awaiting_submit_confirmation")
                        try:
                            remaining_seconds = max(0.0, pending_submit.expires_at_monotonic - time.monotonic())
                            await asyncio.wait_for(applier_session.submit_event.wait(), timeout=remaining_seconds)
                        except TimeoutError:
                            applier_session.pending_submit = None
                            applier_session.confirmed_submit_token = None
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(
                                    db_session,
                                    application,
                                    "confirmation_expired",
                                    "Submit confirmation expired; the current page must be reviewed again.",
                                )
                                _set_status(db_session, application, "running")
                            consecutive_failures += 1
                            continue
                        if applier_session.cancelled:
                            break
                        try:
                            await _validate_navigation_destination(str(page.url))
                            fresh_page_state = strip_flow_exit_elements(await _capture_page_state(page))
                            if fresh_page_state.get("capture_error"):
                                raise ActionExecutionError(
                                    "Could not recapture the page after confirmation; confirmation is required again."
                                )
                            submit_authorization = _consume_submit_confirmation(
                                applier_session,
                                fresh_page_state,
                                action["submit_index"],
                            )
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(db_session, application, "submit_confirmed", "Human approved submission.")
                            detail, changed = await _execute_with_progress_check(
                                page,
                                {"action": "click", "index": action["submit_index"]},
                                resume_path,
                                fresh_page_state,
                                submit_authorization=submit_authorization,
                            )
                        except ActionExecutionError as exc:
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(db_session, application, "error", str(exc))
                                _set_status(db_session, application, "running")
                            consecutive_failures += 1
                            continue
                        if not changed:
                            # The click "succeeded" but nothing on the page actually changed -
                            # almost certainly a validation error or a missed target, not a real
                            # submission. Don't lie to the user that it went through.
                            with session_scope() as db_session:
                                application = db_session.get(JobApplication, application_id)
                                _log_step(
                                    db_session,
                                    application,
                                    "error",
                                    f"Clicked submit (element {action['submit_index']}) but the page didn't "
                                    "change - it likely wasn't a real submit. Not marking this as submitted.",
                                )
                                _set_status(db_session, application, "running")
                            consecutive_failures += 1
                            continue
                        with session_scope() as db_session:
                            application = db_session.get(JobApplication, application_id)
                            _log_step(db_session, application, "submit", detail)
                            _set_status(db_session, application, "submitted")
                        break

                    try:
                        detail, changed = await _execute_with_progress_check(page, action, resume_path, page_state)
                    except ActionExecutionError as exc:
                        with session_scope() as db_session:
                            application = db_session.get(JobApplication, application_id)
                            _log_step(db_session, application, "error", str(exc))
                        consecutive_failures += 1
                        continue

                    consecutive_failures = 0 if changed else consecutive_failures + 1
                    if not changed:
                        detail = f"{detail} - but the page didn't change, so this may not have worked."
                    detail = _with_model_reasoning(detail, action)
                    with session_scope() as db_session:
                        application = db_session.get(JobApplication, application_id)
                        _log_step(db_session, application, action["action"], detail)
                else:
                    with session_scope() as db_session:
                        application = db_session.get(JobApplication, application_id)
                        _set_status(
                            db_session,
                            application,
                            "failed",
                            error_message=f"Stopped after reaching the {settings.job_applier_max_steps}-step limit.",
                        )
            finally:
                await context.close()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface any automation failure to the UI
        LOGGER.exception("job_applier_session_failed application_id=%s", application_id)
        with session_scope() as db_session:
            application = db_session.get(JobApplication, application_id)
            if application is not None and application.status not in {"cancelled", "submitted"}:
                _set_status(
                    db_session,
                    application,
                    "failed",
                    error_message="The browser automation session failed. Start a new application.",
                )
    finally:
        applier_session.pending_submit = None
        applier_session.confirmed_submit_token = None
        _SESSIONS.pop(application_id, None)
