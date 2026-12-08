import { app } from "../../../scripts/app.js";
import { MxdLabel } from "./mxd_label.js";
import { NODE_HELP } from "./node_help_content.js";

const BUTTON_NAME = "mxd-node-help";
const BUTTON_LABEL = "Maxed Out node help";
const BUTTON_WIDTH = 40;
const HEADER = ".lg-node-header";
const LABEL_TYPE = "Label (rgthree)";
let panel;
let observedCanvas;
let headerObserver;

function createPanel() {
    const help = document.createElement("section");
    help.setAttribute("popover", "manual");
    help.style.cssText = `
        position: fixed; inset: auto; margin: 0; box-sizing: border-box;
        width: min(308px, calc(100vw - 16px)); max-height: calc(100vh - 16px);
        padding: 13px 15px; overflow: auto; z-index: 1000;
        color: var(--input-text, #eee); background: var(--comfy-menu-bg, #252525);
        border: 1px solid var(--border-color, #595959); border-radius: 8px;
        box-shadow: 0 5px 18px #0005; font: 13px/1.45 system-ui, sans-serif;
    `;

    const heading = document.createElement("div");
    heading.style.cssText = "display: flex; align-items: center; justify-content: space-between; gap: 12px;";
    const title = document.createElement("strong");
    const close = document.createElement("button");
    close.type = "button";
    close.textContent = "×";
    close.setAttribute("aria-label", "Close node help");
    close.style.cssText = "border: 0; background: transparent; color: inherit; font: 18px/1 system-ui; cursor: pointer;";
    heading.append(title, close);
    const details = document.createElement("div");
    help.append(heading, details);

    const hide = () => {
        if (help.hidePopover) help.hidePopover();
        else help.hidden = true;
    };
    close.addEventListener("click", hide);
    document.addEventListener("pointerdown", event => {
        if (!help.contains(event.target)) hide();
    }, true);
    document.addEventListener("keydown", event => {
        if (event.key === "Escape") hide();
    }, true);
    document.body.append(help);
    return { help, title, details };
}

function showHelp([titleText, ...paragraphs], { left, right, top }) {
    panel ??= createPanel();
    const { help, title, details } = panel;
    title.textContent = titleText;
    help.setAttribute("aria-label", `About ${titleText}`);
    details.replaceChildren(...paragraphs.map(text => {
        const paragraph = document.createElement("p");
        paragraph.textContent = text;
        paragraph.style.margin = "8px 0 0";
        return paragraph;
    }));
    if (help.showPopover) help.showPopover();
    else help.hidden = false;

    const gap = 10;
    const gutter = 8;
    const { offsetWidth: width, offsetHeight: height } = help;
    const x = right + gap + width <= window.innerWidth - gutter ? right + gap : left - gap - width;
    help.style.left = `${Math.max(gutter, Math.min(x, window.innerWidth - width - gutter))}px`;
    help.style.top = `${Math.max(gutter, Math.min(top, window.innerHeight - height - gutter))}px`;
}

function classicNodeBounds(node, canvas, hasTitle = true) {
    const { left, top } = canvas.canvas.getBoundingClientRect();
    const [x, y] = node.pos;
    const titleHeight = hasTitle ? (globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30) : 0;
    const [nodeLeft, nodeTop] = canvas.convertOffsetToCanvas([x, y - titleHeight]);
    const [nodeRight] = canvas.convertOffsetToCanvas([x + node.size[0], y]);
    return { left: left + nodeLeft, right: left + nodeRight, top: top + nodeTop };
}

function nodeTypeKey(node) {
    return node?.comfyClass ?? node?.constructor?.comfyClass ?? node?.type;
}

function addModernButton(header) {
    const nodeElement = header.closest("[data-node-id]");
    const nodeId = nodeElement?.dataset.nodeId;
    const graph = app.canvas?.graph ?? app.graph;
    const node = nodeId == null ? null : graph?.getNodeById(nodeId);
    const type = nodeTypeKey(node);
    if (type === LABEL_TYPE) return;
    const content = NODE_HELP.get(type);
    if (!content || !header.firstElementChild) return;
    // Some frontends only paint title buttons on the classic canvas.
    const existing = header.querySelector(`[data-${BUTTON_NAME}]`);
    const native = header.querySelector(`:is([aria-label="${BUTTON_LABEL}"], [title="${BUTTON_LABEL}"]):not([data-${BUTTON_NAME}])`);
    if (native) {
        existing?.remove();
        return;
    }
    if (existing) return;

    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "?";
    button.setAttribute("aria-label", BUTTON_LABEL);
    button.setAttribute(`data-${BUTTON_NAME}`, "");
    button.style.cssText = `
        position: relative; z-index: 2; flex: 0 0 30px; height: 22px; margin-right: 4px;
        padding: 0; border: 0; border-radius: 4px; color: inherit;
        background: transparent; font: 600 14px/22px system-ui, sans-serif; cursor: pointer;
    `;
    for (const eventName of ["pointerdown", "dblclick"]) {
        button.addEventListener(eventName, event => event.stopPropagation());
    }
    button.addEventListener("click", event => {
        event.stopPropagation();
        showHelp(content, nodeElement.getBoundingClientRect());
    });
    header.firstElementChild.append(button);
}

function observeModernHeaders() {
    const container = document.getElementById("graph-canvas-container");
    if (!container) return;
    if (container !== observedCanvas) {
        headerObserver?.disconnect();
        observedCanvas = container;
        headerObserver = new MutationObserver(records => {
            const headers = new Set();
            for (const record of records) {
                const parentHeader = record.target.closest?.(HEADER);
                if (parentHeader) headers.add(parentHeader);
                for (const child of record.addedNodes) {
                    if (child.matches?.(HEADER)) headers.add(child);
                    child.querySelectorAll?.(HEADER).forEach(header => headers.add(header));
                }
            }
            for (const header of headers) if (header.isConnected) addModernButton(header);
        });
        headerObserver.observe(container, { childList: true, subtree: true });
    }
    container.querySelectorAll(HEADER).forEach(addModernButton);
}

export function attachNodeHelp(node, type) {
    const content = NODE_HELP.get(type);
    if (!content || !node.addTitleButton || node.title_buttons?.some(button => button.name === BUTTON_NAME)) return;

    const helpButton = node.addTitleButton({
        name: BUTTON_NAME, text: "?", label: BUTTON_LABEL,
        iconClass: "icon-[lucide--circle-help]", fontSize: 14, height: 24,
    });
    // The classic renderer uses this width for drawing, hit-testing and title truncation.
    if (helpButton) helpButton.getWidth = () => BUTTON_WIDTH;

    const onTitleButtonClick = node.onTitleButtonClick;
    node.onTitleButtonClick = function (button, canvas) {
        if (button.name !== BUTTON_NAME) return onTitleButtonClick?.apply(this, arguments);
        const active = document.activeElement;
        const nodeElement = active?.getAttribute("aria-label") === BUTTON_LABEL
            ? active.closest("[data-node-id]") : null;
        if (nodeElement) return showHelp(content, nodeElement.getBoundingClientRect());
        const view = canvas ?? app.canvas;
        if (view?.canvas && view.convertOffsetToCanvas) showHelp(content, classicNodeBounds(this, view));
    };
}

app.registerExtension({
    name: "ComfyUI-MaxedOut.NodeHelp",
    setup: observeModernHeaders,
    afterConfigureGraph: observeModernHeaders,

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === LABEL_TYPE || !NODE_HELP.has(nodeData.name)) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = onNodeCreated?.apply(this, args);
            attachNodeHelp(this, nodeData.name);
            return result;
        };
    },

    // The Label is titleless canvas text, so its help goes in its node menu.
    getNodeMenuItems(node) {
        if (!(node instanceof MxdLabel)) return [];
        return [{
            content: "About Label",
            callback: () => {
                const view = app.canvas;
                if (view?.canvas && view.convertOffsetToCanvas) {
                    showHelp(NODE_HELP.get(LABEL_TYPE), classicNodeBounds(node, view, false));
                }
            },
        }];
    },
});
