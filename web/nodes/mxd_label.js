// Compatible with rgthree-comfy's Label. See THIRD_PARTY_LICENSES.md.
import { app } from "../../../scripts/app.js";

const LABEL_KEY = "Label (rgthree)";
const TRANSPARENT = "transparent";

export class MxdLabel extends LGraphNode {
    static title = LABEL_KEY;
    static desc = "Floating workflow text. Use the Title for text and \\n for line breaks.";
    static title_mode = LiteGraph.NO_TITLE;
    static collapsable = false;
    static "@textAlign" = { type: "combo", values: ["left", "center", "right"] };

    constructor(title = LABEL_KEY) {
        super(title);
        this.isVirtualNode = true;
        this.resizable = false;
        this.color = TRANSPARENT;
        this.bgcolor = TRANSPARENT;
        Object.assign(this.properties, {
            fontSize: 24,
            fontFamily: "Arial",
            fontColor: "",
            textAlign: "left",
            backgroundColor: TRANSPARENT,
            padding: 0,
            borderRadius: 0,
            angle: 0,
        });
    }

    onConfigure(data) {
        // Older labels can omit these fields. Match rgthree's defaults for them.
        if (!Object.hasOwn(data.properties ?? {}, "fontSize")) this.properties.fontSize = 12;
        if (!Object.hasOwn(data.properties ?? {}, "fontColor")) this.properties.fontColor = "#ffffff";

        // Only the missing-node placeholder needs a visible node body.
        this.color = TRANSPARENT;
        this.bgcolor = TRANSPARENT;
    }

    serialize() {
        const data = super.serialize();
        data.title = this.title;
        data.color = "#34383e";
        data.bgcolor = "#282b30";
        return data;
    }

    onDblClick(_event, _position, canvas) {
        canvas?.showShowNodePanel?.(this);
    }

    onShowCustomPanelInfo(panel) {
        panel.querySelector('[data-property="Mode"]')?.remove();
        panel.querySelector('[data-property="Color"]')?.remove();
    }

    drawLabel(ctx) {
        const { fontSize, fontFamily, fontColor, textAlign, backgroundColor, padding, borderRadius, angle } = this.properties;
        const size = Math.max(1, Number(fontSize) || 12);
        const inset = Math.max(0, Number(padding) || 0);
        const lines = this.title.replace(/\\n/g, "\n").replace(/\r\n?/g, "\n").replace(/\n+$/, "").split("\n");

        ctx.save();
        ctx.font = `${size}px Arial`;
        ctx.font = `${size}px ${fontFamily || "Arial"}`;
        const textWidth = lines.reduce((width, line) => Math.max(width, ctx.measureText(line).width), 0);
        const width = Math.max(1, textWidth) + inset * 2;
        const height = lines.length * size + inset * 2;
        if (this.size[0] !== width || this.size[1] !== height) {
            this.setSize([width, height]);
        }

        const rotation = Number(angle) || 0;
        if (rotation) {
            ctx.translate(width / 2, height / 2);
            ctx.rotate(rotation * Math.PI / 180);
            ctx.translate(-width / 2, -height / 2);
        }

        if (backgroundColor && backgroundColor !== TRANSPARENT) {
            ctx.fillStyle = TRANSPARENT;
            ctx.fillStyle = backgroundColor;
            ctx.beginPath();
            ctx.roundRect(0, 0, width, height, Math.max(0, Number(borderRadius) || 0));
            ctx.fill();
        }

        const alignment = ["center", "right"].includes(textAlign) ? textAlign : "left";
        const textX = { left: inset, center: width / 2, right: width - inset }[alignment];
        ctx.textAlign = alignment;
        ctx.textBaseline = "top";
        ctx.fillStyle = LiteGraph.NODE_TEXT_COLOR || "#aaa";
        if (fontColor) ctx.fillStyle = fontColor;
        lines.forEach((line, index) => ctx.fillText(line, textX, inset + index * size));
        ctx.restore();
    }

    inResizeCorner() {
        return false;
    }
}

app.registerExtension({
    name: "MXD.LabelFallback",
    async registerCustomNodes() {
        // rgthree registers synchronously in the same lifecycle hook.
        await Promise.resolve();
        if (LiteGraph.registered_node_types[LABEL_KEY]) return;

        await LiteGraph.registerNodeType(LABEL_KEY, MxdLabel);
        MxdLabel.category = "MXD/Utilities";

        // Nodes 2.0 skips node foreground hooks. Both renderers call drawNode
        // with the canvas already translated to the node's position.
        const drawNode = LGraphCanvas.prototype.drawNode;
        LGraphCanvas.prototype.drawNode = function (node, ctx, ...args) {
            if (!(node instanceof MxdLabel)) return drawNode.call(this, node, ctx, ...args);
            if (node.color !== TRANSPARENT) node.color = TRANSPARENT;
            if (node.bgcolor !== TRANSPARENT) node.bgcolor = TRANSPARENT;
            const result = drawNode.call(this, node, ctx, ...args);
            node.drawLabel(ctx);
            return result;
        };
    },
});
