import os
import shutil
import subprocess
from pathlib import Path

import pytest


APP_JS = Path(__file__).resolve().parents[1] / "app" / "static" / "app.js"


NODE_REGRESSION_SCRIPT = r"""
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

class FakeNode {
  constructor(tagName = "div") {
    this.tagName = tagName.toUpperCase();
    this.children = [];
    this._textContent = "";
    this.className = "";
    this.hidden = false;
    this.href = "";
    this.target = "";
    this.rel = "";
    this.dataset = {};
    this.disabled = false;
    this.value = "";
  }

  set textContent(value) {
    this._textContent = String(value ?? "");
    this.children = [];
  }

  get textContent() {
    return this._textContent + this.children.map((child) => child.textContent).join("");
  }

  set innerHTML(_value) {
    throw new Error("Research rendering must not assign innerHTML");
  }

  appendChild(child) {
    this.children.push(child);
    return child;
  }

  replaceChildren(...children) {
    this._textContent = "";
    this.children = [...children];
  }

  addEventListener() {}
}

const researchSelectors = [
  "#jd-research-panel",
  "#jd-research-heading",
  "#jd-research-status",
  "#jd-research-source-chip",
  "#jd-company-card",
  "#jd-company-name-display",
  "#jd-company-badges",
  "#jd-company-details",
  "#jd-job-card",
  "#jd-job-badges",
  "#jd-job-details",
  "#jd-salary-card",
  "#jd-salary-badges",
  "#jd-salary-range",
  "#jd-salary-details",
  "#jd-company-input",
  "#jd-input",
  "#jd-research-button",
];
const nodes = Object.fromEntries(researchSelectors.map((selector) => [selector, new FakeNode()]));

globalThis.document = {
  body: { dataset: { page: "login" } },
  querySelector: (selector) => nodes[selector] || null,
  querySelectorAll: () => [],
  getElementById: () => null,
  createElement: (tagName) => new FakeNode(tagName),
  addEventListener: () => {},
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

const source = readFileSync(process.env.RAGUME_APP_JS, "utf8");
const moduleUrl = `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
const { normalizeResearchHttpUrl, renderResearchResults, researchCompanyAndJob } = await import(moduleUrl);
await new Promise((resolve) => setTimeout(resolve, 0));

assert.equal(normalizeResearchHttpUrl("javascript:alert(1)"), null);
assert.equal(normalizeResearchHttpUrl("data:text/html,<script>alert(1)</script>"), null);
assert.equal(normalizeResearchHttpUrl("file:///etc/passwd"), null);
assert.equal(normalizeResearchHttpUrl("//example.com/path"), null);
assert.match(normalizeResearchHttpUrl("HTTPS://Example.com/jobs/1"), /^https:\/\/example\.com\/jobs\/1$/);

renderResearchResults({
  _web_search: true,
  company: {
    full_name: '<img src=x onerror="globalThis.pwned=true">',
    is_real: true,
    is_reliable: false,
    industry: "</span><script>globalThis.pwned=true</script>",
    size: '<svg onload="globalThis.pwned=true">',
    founded: "2020 & <b>new</b>",
    headquarters: 'HQ\"><img src=x onerror=alert(1)>',
    website: "javascript:alert(document.domain)",
    reliability_notes: "<iframe srcdoc='<script>alert(1)</script>'>",
  },
  job: {
    is_verified: true,
    location: '<img src=x onerror="alert(1)">',
    found_on: ["<script>alert(1)</script>", "Example Jobs"],
    notes: "</span><img src=x onerror=alert(1)>",
    job_urls: [
      "javascript:alert(1)",
      "data:text/html,<script>alert(1)</script>",
      "file:///etc/passwd",
      "https://jobs.example.com/opening?q=<hostile>",
    ],
  },
  salary: {
    low: 100000,
    mid: 150000,
    high: 200000,
    currency: '\"><img src=x onerror=alert(1)>',
    experience_level: "<script>alert(1)</script>",
    notes: '<img src=x onerror="alert(1)">',
  },
});

const descendants = (root) => root.children.flatMap((child) => [child, ...descendants(child)]);
const renderedNodes = Object.values(nodes).flatMap((node) => [node, ...descendants(node)]);
const anchors = renderedNodes.filter((node) => node.tagName === "A");

assert.equal(globalThis.pwned, undefined);
assert.equal(anchors.length, 1, "only the valid HTTPS job URL should become a link");
assert.match(anchors[0].href, /^https:\/\/jobs\.example\.com\/opening/);
assert.equal(anchors[0].target, "_blank");
assert.equal(anchors[0].rel, "noopener noreferrer");
assert.ok(renderedNodes.every((node) => !/^(SCRIPT|IMG|SVG|IFRAME)$/.test(node.tagName)));
assert.match(nodes["#jd-company-details"].textContent, /<script>globalThis\.pwned=true<\/script>/);
assert.match(nodes["#jd-company-details"].textContent, /javascript:alert\(document\.domain\)/);
assert.equal(nodes["#jd-company-card"].hidden, false);
assert.equal(nodes["#jd-job-card"].hidden, false);
assert.equal(nodes["#jd-salary-card"].hidden, false);

renderResearchResults({ error: '<img src=x onerror="alert(1)">', company: {}, job: {}, salary: {} });

assert.equal(nodes["#jd-company-card"].hidden, true);
assert.equal(nodes["#jd-job-card"].hidden, true);
assert.equal(nodes["#jd-salary-card"].hidden, true);
assert.equal(nodes["#jd-research-source-chip"].hidden, true);
for (const selector of [
  "#jd-company-badges",
  "#jd-company-details",
  "#jd-job-badges",
  "#jd-job-details",
  "#jd-salary-badges",
  "#jd-salary-range",
  "#jd-salary-details",
]) {
  assert.equal(nodes[selector].children.length, 0, `${selector} retained stale children`);
}
assert.equal(nodes["#jd-research-status"].textContent, '<img src=x onerror="alert(1)">');

const pendingResearch = [];
globalThis.fetch = (url, options) => new Promise((resolve) => {
  pendingResearch.push({ url, options, resolve });
});
const jsonResponse = (payload) => ({
  ok: true,
  status: 200,
  headers: { get: () => "application/json" },
  text: async () => JSON.stringify(payload),
});

nodes["#jd-input"].value = "Alpha role description";
nodes["#jd-company-input"].value = "Alpha";
const firstResearch = researchCompanyAndJob();
assert.equal(pendingResearch.length, 1);

nodes["#jd-input"].value = "Beta role description";
nodes["#jd-company-input"].value = "Beta";
const secondResearch = researchCompanyAndJob();
assert.equal(pendingResearch.length, 2);
assert.equal(pendingResearch[0].options.signal.aborted, true);

pendingResearch[1].resolve(jsonResponse({ company: { full_name: "Beta" } }));
await secondResearch;
assert.equal(nodes["#jd-company-name-display"].textContent, "Beta");

pendingResearch[0].resolve(jsonResponse({ company: { full_name: "Stale Alpha" } }));
await firstResearch;
assert.equal(nodes["#jd-company-name-display"].textContent, "Beta");
"""


def test_research_renderer_treats_hostile_model_output_as_text() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the frontend regression test.")

    result = subprocess.run(
        [node, "--input-type=module", "--eval", NODE_REGRESSION_SCRIPT],
        env={**os.environ, "RAGUME_APP_JS": str(APP_JS)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, f"Node regression failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def test_research_request_is_scoped_to_the_active_profile() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    assert 'apiFetch(withProfileQuery("/job-description/research"), {' in source


def test_live_research_requires_the_explicit_button_action() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    assert 'jdResearchButton?.addEventListener("click", researchCompanyAndJob)' in source
    assert "await researchCompanyAndJob()" not in source
    assert "autoResearch" not in source
    assert "autoProcessJD" not in source
    assert source.count("extractCompanyFromJD") == 2  # definition and explicit button binding
