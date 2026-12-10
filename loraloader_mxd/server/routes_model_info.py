"""Model filename list for the LoRA chooser and retired metadata routes."""

from aiohttp import web
import folder_paths
from server import PromptServer

routes = PromptServer.instance.routes

VALID_MODEL_TYPES = {
    "loras", "checkpoints", "diffusion_models", "unet_gguf", "text_encoders", "clip_gguf",
}


@routes.get("/loraloader-mxd/api/{type}")
async def api_get_models_list(request):
    model_type = request.match_info["type"]
    if model_type not in VALID_MODEL_TYPES:
        return web.json_response({"status": 404, "error": "Invalid model type"})

    files = folder_paths.get_filename_list(model_type)
    if request.query.get("format") == "details":
        return web.json_response([
            {"file": name, "hasInfoFile": False, "imageLocal": None}
            for name in files
        ])
    return web.json_response(list(files))


@routes.get("/loraloader-mxd/api/{type}/info")
@routes.get("/loraloader-mxd/api/{type}/info/refresh")
@routes.get("/loraloader-mxd/api/{type}/info/clear")
@routes.post("/loraloader-mxd/api/{type}/info")
@routes.get("/loraloader-mxd/api/{type}/img")
async def api_model_metadata_disabled(request):
    return web.json_response({"status": 410, "error": "Model metadata is disabled"}, status=410)
