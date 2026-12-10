import { app } from "../../../scripts/app.js";
import { SETTING_ENABLED, syncPreviewAvailability } from "./live_preview_panel.js";

const SETTING_KEEP_STANDARD = "MXD.VideoPreviewKeepStandard";

// Adds a global "preview any sampler as it renders" toggle, backed by
// system/live_preview.py's general get_previewer hook. Writes its own
// MXD_latentpreview / MXD_latentpreviewrate workflow-extra keys, deliberately
// separate from VHS's own VHS_latentpreview/VHS_latentpreviewrate keys, so
// this toggle and VideoHelperSuite's identically-named setting don't fight
// over the same flag -- each hook only wraps the previewer when ITS OWN flag
// is on. The actual rendering (web/nodes/live_preview_panel.js) is a global
// floating panel, not a per-node widget, so it isn't affected by which
// workflow tab is open.
app.registerExtension({
    name: "ComfyUI-MaxedOut.VideoPreview",

    setup() {
        app.ui.settings.addSetting({
            id: SETTING_ENABLED,
            category: ["MXD", "Sampling", "Latent Previews"],
            name: "Display animated previews when sampling",
            tooltip: "Opt in to a live, playable preview for any sampler (Wan, LTX, images, etc.). Finished previews are saved to output/live_previews. Leave off to avoid all MXD preview decoding and saving overhead.",
            type: "boolean",
            defaultValue: false,
            onChange: syncPreviewAvailability,
        });

        app.ui.settings.addSetting({
            id: SETTING_KEEP_STANDARD,
            category: ["MXD", "Sampling", "KSampler Live Preview"],
            name: "Keep the normal KSampler live preview",
            tooltip: "Show ComfyUI’s built-in preview on the sampler node alongside the MXD panel, when the selected preview method and model support it.",
            type: "boolean",
            defaultValue: false,
        });

        app.ui.settings.addSetting({
            id: "MXD.VideoPreviewRate",
            category: ["MXD", "Sampling", "Latent Preview Rate"],
            name: "Playback rate override (0 = auto per model)",
            type: "number",
            attrs: { min: 0, step: 1, max: 60 },
            defaultValue: 0,
        });

        const originalGraphToPrompt = app.graphToPrompt;
        app.graphToPrompt = async function (...args) {
            const res = await originalGraphToPrompt.apply(this, args);
            if (res?.workflow) {
                res.workflow.extra ??= {};
                res.workflow.extra["MXD_latentpreview"] = app.ui.settings.getSettingValue(SETTING_ENABLED) === true;
                res.workflow.extra["MXD_latentpreviewrate"] = app.ui.settings.getSettingValue("MXD.VideoPreviewRate");
                res.workflow.extra["MXD_keepstandardpreview"] = app.ui.settings.getSettingValue(SETTING_KEEP_STANDARD) === true;
            }
            return res;
        };
    },
});

