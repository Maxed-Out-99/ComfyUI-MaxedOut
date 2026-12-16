import { api } from "../../../scripts/api.js";
import { MxdDialog } from "./mxd_dialog.js";
import { injectCss } from "./mxd_shared_utils.js";

const LABELS = new Map([
  ["modelspec.title", "Title"],
  ["modelspec.description", "Description"],
  ["modelspec.architecture", "Architecture"],
  ["modelspec.trigger_phrase", "Trigger phrase"],
  ["trigger_words", "Trigger words"],
  ["trainedWords", "Trained words"],
]);

export async function showLoraMetadata(filename) {
  await injectCss(new URL("./mxd_dialog_base.css", import.meta.url).href);
  const title = document.createElement("h2");
  title.textContent = "LoRA info";
  const file = document.createElement("p");
  file.textContent = filename;
  file.style.overflowWrap = "anywhere";
  const status = document.createElement("p");
  status.setAttribute("role", "status");
  status.textContent = "Reading embedded metadata…";
  const content = document.createElement("div");
  content.append(file, status);

  const controller = new AbortController();
  const dialog = new MxdDialog({ title, content });
  dialog.addEventListener("close", () => controller.abort(), { once: true });
  dialog.show();

  try {
    const query = new URLSearchParams({ filename });
    const response = await api.fetchApi(`/view_metadata/loras?${query}`, { signal: controller.signal });
    if (response.status === 404) {
      status.textContent = "No embedded metadata is available for this file.";
      return;
    }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const metadata = await response.json();
    if (controller.signal.aborted) return;
    if (!metadata || typeof metadata !== "object" || Array.isArray(metadata)) {
      throw new Error("Invalid metadata response");
    }
    const fields = Object.entries(metadata);
    if (!fields.length) {
      status.textContent = "No embedded metadata is available for this file.";
      return;
    }

    const list = document.createElement("dl");
    for (const [key, label] of LABELS) {
      if (!Object.hasOwn(metadata, key)) continue;
      const term = document.createElement("dt");
      term.textContent = label;
      const value = document.createElement("dd");
      value.textContent = typeof metadata[key] === "string" ? metadata[key] : JSON.stringify(metadata[key]);
      value.style.whiteSpace = "pre-wrap";
      value.style.overflowWrap = "anywhere";
      list.append(term, value);
    }
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "All embedded metadata";
    const raw = document.createElement("pre");
    raw.style.whiteSpace = "pre-wrap";
    raw.style.overflowWrap = "anywhere";
    raw.textContent = JSON.stringify(metadata, null, 2);
    details.append(summary, raw);
    content.append(list, details);
    status.remove();
  } catch (error) {
    if (controller.signal.aborted) return;
    status.textContent = "Could not read LoRA metadata.";
    console.warn("[Maxed Out] Could not read LoRA metadata.", error);
  }
}
