import json
import os
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest


APP_JS = Path(__file__).resolve().parents[1] / "app" / "static" / "app.js"


NODE_RENDER_SCRIPT = r"""
import { readFileSync } from "node:fs";

class FakeClassList {
  add() {}
  remove() {}
  toggle() {}
  contains() { return false; }
}

class FakeNode {
  constructor() {
    this._innerHTML = "";
    this._textContent = "";
    this.children = [];
    this.dataset = {};
    this.attributes = {};
    this.classList = new FakeClassList();
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.style = {};
  }
  set innerHTML(value) { this._innerHTML = String(value ?? ""); }
  get innerHTML() { return this._innerHTML; }
  set textContent(value) { this._textContent = String(value ?? ""); this.children = []; }
  get textContent() { return this._textContent; }
  addEventListener() {}
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren(...children) { this.children = [...children]; this._textContent = ""; }
  querySelectorAll() { return []; }
  querySelector() { return null; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  focus() {}
  select() {}
}

const selectors = [
  "#profile-selector-grid",
  "#document-list",
  "#selected-document-summary",
  "#claim-list",
  "#profile-identity-card",
  "#profile-contact-card",
  "#profile-skills",
  "#profile-experience-list",
  "#profile-education-list",
  "#profile-project-list",
  "#profile-source-list",
  "#benchmark-summary-grid",
  "#benchmark-field-metrics",
  "#benchmark-case-results",
  "#job-applier-history",
  "#job-applier-log",
];
const nodes = Object.fromEntries(selectors.map((selector) => [selector, new FakeNode()]));

globalThis.document = {
  body: { dataset: { page: "login" }, classList: new FakeClassList() },
  activeElement: null,
  querySelector: (selector) => nodes[selector] || null,
  querySelectorAll: () => [],
  getElementById: (id) => nodes[`#${id}`] || null,
  createElement: () => new FakeNode(),
  addEventListener() {},
  removeEventListener() {},
};

const storage = new Map();
globalThis.window = {
  localStorage: {
    getItem: (key) => storage.get(key) ?? null,
    setItem: (key, value) => storage.set(key, String(value)),
    removeItem: (key) => storage.delete(key),
  },
  location: { origin: "https://ragume.test", href: "https://ragume.test/login" },
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
};

globalThis.fetch = async () => ({
  ok: false,
  status: 401,
  headers: { get: () => "application/json" },
  text: async () => JSON.stringify({ detail: "Unauthorized" }),
});

let source = readFileSync(process.env.RAGUME_APP_JS, "utf8");
source = source.replace(
  "export {\n  apiFetch,",
  "export {\n  state,\n  renderProfileSelector,\n  renderDocuments,\n  renderClaims,\n  renderProfileOverviewSnapshot,\n  renderBenchmarkReport,\n  renderJobApplierHistory,\n  renderJobApplierLog,\n  apiFetch,",
);
const moduleUrl = `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
const app = await import(moduleUrl);
await new Promise((resolve) => setTimeout(resolve, 0));

const hostile = '\"><img src=x onerror="globalThis.pwned=true"><script>globalThis.pwned=true</script><svg onload="globalThis.pwned=true">';
const timestamp = "2026-08-08T10:00:00Z";

app.state.profiles = [{
  id: hostile,
  name: hostile,
  document_count: 1,
  sections_ready: 1,
  skills_total: 1,
}];
app.state.selectedProfileId = hostile;
app.renderProfileSelector();

app.state.documents = [{
  id: hostile,
  filename: hostile,
  mime_type: hostile,
  created_at: timestamp,
  parse_metadata: {
    parser: hostile,
    profile_parser_backend: hostile,
    profile_extraction_mode: hostile,
    embedding_status: hostile,
  },
}];
app.state.selectedDocumentId = hostile;
app.renderDocuments();

app.state.claims = [{
  id: hostile,
  status: "pending",
  category: hostile,
  confidence: 0.8,
  text: hostile,
  document_filename: hostile,
  skills: [hostile],
  rationale: hostile,
  evidence_assessment: { label: hostile, overclaim_risk: hostile, support_chunk_count: 1 },
  supporting_chunks: [{
    chunk_id: hostile,
    start_char: hostile,
    end_char: hostile,
    text: hostile,
  }],
}];
app.renderClaims();

app.state.profileOverview = {
  identity: {
    full_name: hostile,
    headline: hostile,
    current_position: hostile,
    target_headline: hostile,
    summary: hostile,
    location: hostile,
    emails: [hostile],
    phones: [hostile],
  },
  public_profiles: [{ label: hostile, url: hostile }],
  skills: [hostile],
  work_experience: [{ title: hostile, organization: hostile, summary: hostile }],
  education: [{ degree: hostile, institution: hostile, field_of_study: hostile }],
  projects: [{ name: hostile, technologies: [hostile], summary: hostile }],
  source_documents: [{ filename: hostile, signals: [hostile] }],
};
app.renderProfileOverviewSnapshot();

app.state.benchmarkReport = {
  processed_cases: 1,
  success_cases: 1,
  failed_cases: 0,
  overall_score: 0.5,
  parser_backend: hostile,
  dataset_dir: hostile,
  categories: [hostile],
  limit: 1,
  generated_at: timestamp,
  duration_seconds: 1,
  saved_report_path: hostile,
  field_metrics: [{
    label: hostile,
    average_score: 0.5,
    scored_cases: 1,
    match_cases: 0,
    close_cases: 1,
    miss_cases: 0,
    skipped_cases: 0,
  }],
  cases: [{
    status: "ok",
    filename: hostile,
    category: hostile,
    resume_id: hostile,
    parser_backend: hostile,
    extraction_mode: hostile,
    overall_score: 0.5,
    warnings: [hostile],
    extracted_snapshot: { full_name: hostile, headline: hostile, location: hostile },
    diagnostics: { document_role: hostile, profile_focus: hostile, layout_parser: hostile },
    field_scores: [{
      label: hostile,
      status: hostile,
      score: 0.5,
      gold_count: 1,
      extracted_count: 1,
      matched_count: 0,
      gold_preview: [hostile],
      extracted_preview: [hostile],
      notes: [hostile],
    }],
  }],
};
app.renderBenchmarkReport();

app.state.jobApplierHistory = [{
  id: hostile,
  status: hostile,
  job_url: hostile,
  updated_at: timestamp,
}];
app.renderJobApplierHistory();
app.renderJobApplierLog({
  step_log: [{ action: hostile, detail: hostile, ts: timestamp }],
});

console.log(JSON.stringify({
  profile_selector: nodes["#profile-selector-grid"].innerHTML,
  document_list: nodes["#document-list"].innerHTML,
  document_summary: nodes["#selected-document-summary"].innerHTML,
  claims: nodes["#claim-list"].innerHTML,
  profile_overview: [
    "#profile-identity-card",
    "#profile-contact-card",
    "#profile-skills",
    "#profile-experience-list",
    "#profile-education-list",
    "#profile-project-list",
    "#profile-source-list",
  ].map((selector) => nodes[selector].innerHTML).join(""),
  benchmark: [
    nodes["#benchmark-summary-grid"].innerHTML,
    nodes["#benchmark-field-metrics"].innerHTML,
    nodes["#benchmark-case-results"].innerHTML,
  ].join(""),
  job_application: [
    nodes["#job-applier-history"].innerHTML,
    nodes["#job-applier-log"].innerHTML,
  ].join(""),
}));
"""


class _MarkupAuditParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str | None]] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        self.tags.append(tag.lower())
        self.attributes.extend((name.lower(), value) for name, value in attrs)

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        self.handle_starttag(tag, attrs)


def test_api_and_user_strings_cannot_inject_executable_frontend_markup() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the frontend regression test.")

    result = subprocess.run(
        [node, "--input-type=module", "--eval", NODE_RENDER_SCRIPT],
        env={**os.environ, "RAGUME_APP_JS": str(APP_JS)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, (
        f"Node regression failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    fragments = json.loads(result.stdout.strip().splitlines()[-1])
    assert set(fragments) == {
        "profile_selector",
        "document_list",
        "document_summary",
        "claims",
        "profile_overview",
        "benchmark",
        "job_application",
    }

    for renderer, markup in fragments.items():
        assert "&lt;script&gt;" in markup, f"{renderer} did not render the hostile value as encoded text"
        assert "<script" not in markup.lower(), f"{renderer} emitted a script element"
        assert "<img" not in markup.lower(), f"{renderer} emitted an image element"
        assert "<svg" not in markup.lower(), f"{renderer} emitted an SVG element"

        parser = _MarkupAuditParser()
        parser.feed(markup)
        assert not {"script", "img", "svg", "iframe", "object", "embed"}.intersection(parser.tags)
        assert all(not name.startswith("on") for name, _ in parser.attributes)
        assert all(name != "srcdoc" for name, _ in parser.attributes)
        for name, value in parser.attributes:
            if name in {"href", "src", "xlink:href", "formaction"} and value:
                assert not value.strip().lower().startswith(("javascript:", "data:", "vbscript:"))


def test_api_identifiers_are_escaped_before_html_attribute_interpolation() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    assert 'data-pcard-wrap="${profile.id}"' not in source
    assert 'data-open-profile="${profile.id}"' not in source
    assert 'id="pdrop-${profile.id}"' not in source
    assert 'data-document-id="${document.id}"' not in source
    assert 'data-claim-id="${claim.id}"' not in source
    assert 'data-track-application="${item.id}"' not in source
    assert 'data-cancel-application="${item.id}"' not in source
