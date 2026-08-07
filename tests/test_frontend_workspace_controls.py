import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "app" / "static" / "app.js"
RESUME_HTML = ROOT / "app" / "static" / "resume.html"
PROFILES_HTML = ROOT / "app" / "static" / "profiles.html"
STYLES_CSS = ROOT / "app" / "static" / "styles.css"


NODE_WORKSPACE_SCRIPT = r"""
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

class FakeClassList {
  constructor() { this.values = new Set(); }
  add(value) { this.values.add(value); }
  remove(value) { this.values.delete(value); }
  contains(value) { return this.values.has(value); }
  toggle(value, force) {
    if (force === true) this.values.add(value);
    else if (force === false) this.values.delete(value);
    else if (this.values.has(value)) this.values.delete(value);
    else this.values.add(value);
  }
}

class FakeNode {
  constructor(text = "") {
    this.textContent = text;
    this.value = "";
    this.dataset = {};
    this.disabled = false;
    this.hidden = false;
    this.attributes = {};
    this.classList = new FakeClassList();
  }
  addEventListener() {}
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  focus() {}
}

const storage = new Map([
  ["resume_workspace_profile_id", "profile-secret"],
  ["resume_workspace_profile_view", "private-view"],
  ["resume_workspace_parser_backend", "remote-parser"],
  ["resume_workspace_jd", "confidential job description"],
  ["unrelated_theme", "dark"],
]);
const logoutButton = new FakeNode("Sign Out");
const resumeEditor = new FakeNode();
const printView = new FakeNode();
printView.hidden = true;
const printTitle = new FakeNode();
const printContent = new FakeNode();
const nodes = {
  "#logout-button": logoutButton,
  "#resume-content": resumeEditor,
  "#document-print-view": printView,
  "#document-print-title": printTitle,
  "#document-print-content": printContent,
};

globalThis.document = {
  title: "RAGume · Resume & CV",
  body: { dataset: { page: "resume" }, classList: new FakeClassList() },
  querySelector: (selector) => nodes[selector] || null,
  querySelectorAll: () => [],
  getElementById: (id) => nodes[`#${id}`] || null,
  createElement: () => new FakeNode(),
  addEventListener: () => {},
};

globalThis.window = {
  localStorage: {
    getItem: (key) => storage.get(key) ?? null,
    setItem: (key, value) => storage.set(key, String(value)),
    removeItem: (key) => storage.delete(key),
  },
  location: { origin: "https://ragume.test", href: "https://ragume.test/resume" },
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
};

const unauthorizedResponse = {
  ok: false,
  status: 401,
  headers: { get: () => "application/json" },
  text: async () => JSON.stringify({ detail: "Session expired" }),
};
globalThis.fetch = async () => unauthorizedResponse;

const source = readFileSync(process.env.RAGUME_APP_JS, "utf8");
const moduleUrl = `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
const { logout, printResumeDocument } = await import(moduleUrl);
await new Promise((resolve) => setTimeout(resolve, 0));

assert.equal(window.location.href, "/login", "a 401 on a protected page must redirect centrally");
for (const key of [
  "resume_workspace_profile_id",
  "resume_workspace_profile_view",
  "resume_workspace_parser_backend",
  "resume_workspace_jd",
]) {
  assert.equal(storage.has(key), false, `${key} survived centralized 401 cleanup`);
}
assert.equal(storage.get("unrelated_theme"), "dark", "cleanup removed unrelated preferences");

for (const [key, value] of [
  ["resume_workspace_profile_id", "profile-secret-2"],
  ["resume_workspace_profile_view", "private-view-2"],
  ["resume_workspace_parser_backend", "parser-2"],
  ["resume_workspace_jd", "another confidential JD"],
]) storage.set(key, value);

let logoutRequest = null;
globalThis.fetch = async (url, options) => {
  logoutRequest = { url, options };
  return {
    ok: true,
    status: 204,
    headers: { get: () => "" },
    text: async () => "",
  };
};
await logout();
assert.equal(logoutRequest.url, "/auth/logout");
assert.equal(logoutRequest.options.method, "POST");
for (const key of [
  "resume_workspace_profile_id",
  "resume_workspace_profile_view",
  "resume_workspace_parser_backend",
  "resume_workspace_jd",
]) assert.equal(storage.has(key), false, `${key} survived successful logout`);

resumeEditor.value = "Candidate Name\n\nProduction engineering experience";
let printCalls = 0;
window.print = () => {
  printCalls += 1;
  assert.equal(document.body.classList.contains("is-document-printing"), true);
  assert.equal(printTitle.textContent, "Resume");
  assert.equal(printContent.textContent, resumeEditor.value);
};
printResumeDocument("resume");
assert.equal(printCalls, 1, "the export control did not invoke the browser print flow");
assert.equal(printView.hidden, true);
assert.equal(document.body.classList.contains("is-document-printing"), false);
assert.equal(document.title, "RAGume · Resume & CV");
"""


def test_auth_cleanup_and_print_flow_execute_in_the_real_module() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the frontend regression test.")

    result = subprocess.run(
        [node, "--input-type=module", "--eval", NODE_WORKSPACE_SCRIPT],
        env={**os.environ, "RAGUME_APP_JS": str(APP_JS)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, (
        f"Node regression failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_resume_and_job_applier_bind_shared_account_actions() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    for function_name in ("bindResumePage", "bindJobApplierPage"):
        match = re.search(
            rf"function {function_name}\(\) \{{(?P<body>.*?)\n\}}",
            source,
            flags=re.DOTALL,
        )
        assert match is not None
        assert "bindSharedWorkspaceActions();" in match.group("body")


def test_public_capabilities_control_optional_navigation() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    assert 'apiFetch("/capabilities")' in source
    assert 'document.querySelectorAll(".sidenav-dev")' in source
    assert "document.querySelectorAll('a[href=\"/job-applier\"]')" in source
    assert 'state.capabilities?.job_applier === false' in source


def test_markup_exposes_real_export_and_keyboard_semantics() -> None:
    resume = RESUME_HTML.read_text(encoding="utf-8")
    profiles = PROFILES_HTML.read_text(encoding="utf-8")
    styles = STYLES_CSS.read_text(encoding="utf-8")

    assert resume.count("Print / Save PDF") >= 2
    assert 'id="document-print-view"' in resume
    assert 'aria-controls="resume-pane"' in resume
    assert 'aria-controls="cv-pane"' in resume
    assert 'role="tabpanel"' in resume
    assert "Download PDF" not in resume
    assert 'role="dialog"' in profiles
    assert 'aria-modal="true"' in profiles
    assert ".pcard:focus-visible" in styles
    assert ".resume-tab:focus-visible" in styles
    assert ".sidebar-foot { display: none; }" not in styles
