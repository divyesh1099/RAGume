const tabs = Array.from(document.querySelectorAll(".resume-tab"));

function selectTab(selected) {
  for (const tab of tabs) {
    const active = tab === selected;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  const selectedName = selected?.dataset.tab || "resume";
  const resumePane = document.getElementById("resume-pane");
  const cvPane = document.getElementById("cv-pane");
  if (resumePane) resumePane.hidden = selectedName !== "resume";
  if (cvPane) cvPane.hidden = selectedName !== "cv";
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    const direction = event.key === 'ArrowRight' ? 1 : -1;
    const next = tabs[(index + direction + tabs.length) % tabs.length];
    next.focus();
    selectTab(next);
  });
}

function announce(message, type = "success") {
  const region = document.getElementById("toast-region");
  if (!region) return;
  region.textContent = message;
  region.dataset.type = type;
}

async function copyContent(contentId) {
  const text = document.getElementById(contentId)?.value || "";
  if (!text.trim()) return;
  try {
    await navigator.clipboard.writeText(text);
    announce("Copied to clipboard.");
  } catch {
    announce("Clipboard access was denied by the browser.", "error");
  }
}

document.getElementById("copy-resume-button")?.addEventListener("click", () => copyContent("resume-content"));
document.getElementById("copy-cv-button")?.addEventListener("click", () => copyContent("cv-content"));

for (const id of ["resume-content", "cv-content"]) {
  const area = document.getElementById(id);
  const button = document.getElementById(id === "resume-content" ? "copy-resume-button" : "copy-cv-button");
  area?.addEventListener("input", () => {
    if (button) button.disabled = !area.value.trim();
  });
}

if (tabs.length) selectTab(tabs.find((tab) => tab.classList.contains("is-active")) || tabs[0]);
