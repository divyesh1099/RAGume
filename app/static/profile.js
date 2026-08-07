const PROFILE_KEY = "resume_workspace_profile_id";

const state = {
  user: null,
  profileId: window.localStorage.getItem(PROFILE_KEY),
  profiles: [],
  review: null,
};

function showToast(message, type = "success") {
  const region = document.getElementById("toast-region");
  if (!region) return;
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = String(message || "Something went wrong.");
  region.replaceChildren(toast);
  window.setTimeout(() => toast.remove(), 5000);
}

async function apiFetch(path, options = {}) {
  const response = await fetch(path, {
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json") ? await response.json() : null;
  if (response.status === 401) {
    window.location.href = "/login";
    throw new Error("Your session expired.");
  }
  if (!response.ok) {
    const detail = payload?.detail;
    const message = typeof detail === "string" ? detail : `Request failed (${response.status}).`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return payload;
}

function profileQuery(path) {
  const separator = path.includes("?") ? "&" : "?";
  return `${path}${separator}profile_id=${encodeURIComponent(state.profileId)}`;
}

function setBusy(button, busy, label) {
  if (!button) return;
  if (!button.dataset.originalLabel) button.dataset.originalLabel = button.textContent;
  button.disabled = busy;
  button.textContent = busy ? label : button.dataset.originalLabel;
}

function claimDisplayValue(claim) {
  const value = claim.value_json || {};
  if (typeof value.value === "string") return value.value;
  if (typeof value.name === "string") return value.name;
  if (typeof value.title === "string") return value.title;
  return claim.value_text || JSON.stringify(value);
}

function actionButton(label, className, handler) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = className;
  button.textContent = label;
  button.addEventListener("click", handler);
  return button;
}

async function updateClaim(claim, payload, button, busyLabel) {
  try {
    setBusy(button, true, busyLabel);
    await apiFetch(profileQuery(`/profile/studio/claims/${encodeURIComponent(claim.id)}`), {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
    await loadReview();
    showToast("Claim review saved.");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setBusy(button, false, busyLabel);
  }
}

function renderClaim(claim) {
  const card = document.createElement("article");
  card.className = `claim-item ${claim.status === "accepted" || claim.status === "edited" ? "approved" : claim.status}`;

  const header = document.createElement("div");
  header.className = "inline-row wrap";
  const value = document.createElement("strong");
  value.className = "claim-text";
  value.textContent = claimDisplayValue(claim);
  const status = document.createElement("span");
  status.className = `studio-badge ${claim.status}`;
  status.textContent = claim.status;
  header.append(value, status);

  const source = document.createElement("p");
  source.className = "claim-evidence";
  source.textContent = claim.source_text
    ? `Source: ${claim.source_text}`
    : `Source location unavailable · ${claim.document_filename || "uploaded evidence"}`;

  const editor = document.createElement("textarea");
  editor.className = "studio-claim-editor";
  editor.rows = 4;
  editor.value = JSON.stringify(claim.value_json || {}, null, 2);
  editor.setAttribute("aria-label", `Edit ${claim.field_name || claim.section} JSON value`);

  const actions = document.createElement("div");
  actions.className = "claim-actions";
  const accept = actionButton("Accept", "secondary-button", () =>
    updateClaim(claim, { status: "accepted" }, accept, "Accepting…")
  );
  const reject = actionButton("Reject", "secondary-button danger-button", () =>
    updateClaim(claim, { status: "rejected" }, reject, "Rejecting…")
  );
  const saveEdit = actionButton("Save edit", "primary-button", async () => {
    let parsed;
    try {
      parsed = JSON.parse(editor.value);
    } catch {
      showToast("The edited value must be valid JSON.", "error");
      return;
    }
    await updateClaim(
      claim,
      { status: "edited", section: claim.section, value_json: parsed },
      saveEdit,
      "Saving…",
    );
  });
  actions.append(accept, reject, saveEdit);
  card.append(header, source, editor, actions);
  return card;
}

function renderCanonical() {
  const preview = document.getElementById("studio-canonical-preview");
  if (!preview) return;
  const canonical = state.review?.canonical_profile;
  if (!canonical || canonical.profile_mode !== "canonical") {
    preview.textContent = "No canonical profile has been saved yet.";
    return;
  }
  const safePreview = {
    identity: canonical.identity,
    skills: canonical.skills,
    work_experience: canonical.work_experience,
    education: canonical.education,
    projects: canonical.projects,
    certifications: canonical.certifications,
  };
  preview.textContent = JSON.stringify(safePreview, null, 2);
}

function renderReview() {
  const review = state.review;
  if (!review) return;
  document.getElementById("studio-total").textContent = String(review.claims_total);
  document.getElementById("studio-pending").textContent = String(review.pending_total);
  document.getElementById("studio-accepted").textContent = String(review.accepted_total + review.edited_total);
  document.getElementById("studio-rejected").textContent = String(review.rejected_total);
  document.getElementById("studio-message").textContent = review.claims_total
    ? `${review.pending_total} claim${review.pending_total === 1 ? "" : "s"} still require a decision.`
    : "Upload evidence before reviewing profile claims.";

  const container = document.getElementById("studio-sections");
  container.replaceChildren();
  for (const section of review.sections) {
    if (!section.claims.length) continue;
    const wrapper = document.createElement("section");
    wrapper.className = "studio-section";
    const heading = document.createElement("h3");
    heading.textContent = `${section.label} (${section.claims.length})`;
    wrapper.append(heading, ...section.claims.map(renderClaim));
    container.append(wrapper);
  }
  if (!container.childElementCount) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No extracted claims are available for review.";
    container.append(empty);
  }
  renderCanonical();
}

async function loadReview() {
  state.review = await apiFetch(profileQuery("/profile/studio/review"));
  renderReview();
}

async function acceptAll() {
  if (!window.confirm("Accept every eligible claim that has traceable source evidence? Review individual claims when unsure.")) {
    return;
  }
  const button = document.getElementById("studio-accept-all");
  try {
    setBusy(button, true, "Accepting…");
    const result = await apiFetch(profileQuery("/profile/studio/claims/accept-all"), { method: "POST" });
    await loadReview();
    showToast(`${result.updated} eligible claim${result.updated === 1 ? "" : "s"} accepted.`);
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setBusy(button, false, "Accepting…");
  }
}

async function saveCanonical() {
  const button = document.getElementById("studio-save");
  try {
    setBusy(button, true, "Saving…");
    await apiFetch(profileQuery("/profile/studio/save"), { method: "POST" });
    await loadReview();
    showToast("Canonical profile saved. Resume generation is now enabled.");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setBusy(button, false, "Saving…");
  }
}

async function clearCanonical() {
  if (!window.confirm("Clear the saved canonical profile and generated resume/CV?")) return;
  const button = document.getElementById("studio-reset");
  try {
    setBusy(button, true, "Clearing…");
    await apiFetch(profileQuery("/profile/studio/canonical"), { method: "DELETE" });
    await loadReview();
    showToast("Canonical profile cleared.");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setBusy(button, false, "Clearing…");
  }
}

async function init() {
  try {
    const [session, profiles] = await Promise.all([apiFetch("/auth/session"), apiFetch("/profiles")]);
    state.user = session.user;
    state.profiles = profiles;
    if (!state.profileId || !profiles.some((profile) => profile.id === state.profileId)) {
      window.location.href = "/profiles/select";
      return;
    }
    const profile = profiles.find((item) => item.id === state.profileId);
    document.getElementById("auth-user-pill").textContent = state.user.full_name;
    document.getElementById("current-profile-name").textContent = profile.name;
    document.getElementById("current-profile-meta").textContent = `${profile.document_count} source${profile.document_count === 1 ? "" : "s"}`;
    await loadReview();
  } catch (error) {
    showToast(error.message, "error");
  }
}

document.getElementById("studio-accept-all")?.addEventListener("click", acceptAll);
document.getElementById("studio-save")?.addEventListener("click", saveCanonical);
document.getElementById("studio-reset")?.addEventListener("click", clearCanonical);
document.getElementById("switch-profile-button")?.addEventListener("click", () => {
  window.location.href = "/profiles/select";
});
document.getElementById("logout-button")?.addEventListener("click", async () => {
  try {
    await apiFetch("/auth/logout", { method: "POST" });
    window.localStorage.removeItem(PROFILE_KEY);
    window.location.href = "/login";
  } catch (error) {
    showToast(`Sign out failed: ${error.message}`, "error");
  }
});

init();
