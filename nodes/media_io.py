"""Video batch loading and image saving.

Registered nodes:
  Load Video Batch MXD             Load Video Batch (Inputs/Outputs) MXD
  Save Image MXD                   Save Image MXD

Routes: GET /mxd/image_batch/folders and /mxd/video_batch/folders.
"""
from __future__ import annotations
import os

import folder_paths
from nodes import PreviewImage, SaveImage
try:
    from comfy_api.input_impl import VideoFromFile
    HAVE_COMFY_API_VIDEO = True
except Exception as _e:
    VideoFromFile = None
    HAVE_COMFY_API_VIDEO = False
    print(f"[ComfyUI-MaxedOut] comfy_api video I/O not available in media_io: {_e}")

from .shared.routes import register_get_route


def _indent_paths(paths):
    indented = []
    for path in paths:
        if not path:
            indented.append("")
            continue
        clean_path = path.lstrip("  ")
        depth = clean_path.count("/")
        indent = " " * (depth * 4)
        indented.append(indent + clean_path)
    return indented


def _scan_subdir_mtimes(root: str, subdirs: set, branch_latest: dict, exts: tuple = None):
    """
    Walk `root`, adding every subfolder's relative path to `subdirs` and
    bubbling the mtime of its most recently modified file up to every
    ancestor branch (including "" for the root) in `branch_latest`.

    When `exts` is given, a folder (and its ancestors) is only added if it
    directly or recursively contains at least one file matching `exts` --
    so folders with no relevant content don't show up as pickable at all.
    """
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            # Exclude hidden folders (e.g. .git, .github) and __pycache__
            dirnames[:] = [d for d in dirnames if not d.startswith('.') and d != '__pycache__']
            rel_path = os.path.relpath(dirpath, root)
            rel_path = "" if rel_path == "." else rel_path.replace(os.path.sep, "/")

            latest = 0.0
            has_match = exts is None
            for f in filenames:
                if exts and not f.lower().endswith(exts):
                    continue
                has_match = True
                try:
                    m = os.path.getmtime(os.path.join(dirpath, f))
                except OSError:
                    continue
                if m > latest:
                    latest = m

            if not has_match:
                continue

            if rel_path:
                subdirs.add(rel_path)

            parts = [p for p in rel_path.split("/") if p]
            for i in range(len(parts) + 1):
                branch = "/".join(parts[:i])
                if latest > branch_latest.get(branch, -1.0):
                    branch_latest[branch] = latest
                if i > 0:
                    subdirs.add(branch)
    except OSError:
        pass


def _list_image_batch_subdirs(root: str, exts: tuple = None):
    """
    Recursive subfolders under `root`, newest first. Each folder is ordered by
    the mtime of the most recently modified file anywhere inside it (so a
    folder that just received a new file jumps back to the top). '' = the
    root itself, always first. If `exts` is given, only folders that
    directly or recursively contain a matching file are included.
    """
    subdirs = set()
    branch_latest = {}
    _scan_subdir_mtimes(root, subdirs, branch_latest, exts)
    ordered = sorted(subdirs, key=lambda d: (-branch_latest.get(d, -1.0), d.lower()))
    return [""] + ordered


def _list_image_batch_subdirs_union(output_root: str, input_root: str, exts: tuple = None):
    """
    Union of recursive subfolders from both roots, newest first. A folder
    present under both roots is ranked by whichever side has the more
    recent file, so it doesn't matter which source the user has selected.
    """
    subdirs = set()
    branch_latest = {}
    _scan_subdir_mtimes(output_root, subdirs, branch_latest, exts)
    _scan_subdir_mtimes(input_root, subdirs, branch_latest, exts)
    ordered = sorted(subdirs, key=lambda d: (-branch_latest.get(d, -1.0), d.lower()))
    return [""] + ordered


VIDEO_BATCH_EXTS = (".mp4",)


# Server routes so the frontend can swap folder/file dropdowns between
# inputs/outputs without reloading the page.
from aiohttp import web as _mxd_web


async def _mxd_list_image_batch_folders(request):
    return _mxd_web.json_response({
        "outputs": _indent_paths(_list_image_batch_subdirs(folder_paths.get_output_directory())),
        "inputs": _indent_paths(_list_image_batch_subdirs(folder_paths.get_input_directory())),
    })


async def _mxd_list_video_batch_folders(request):
    return _mxd_web.json_response({
        "outputs": _indent_paths(_list_image_batch_subdirs(folder_paths.get_output_directory(), VIDEO_BATCH_EXTS)),
        "inputs": _indent_paths(_list_image_batch_subdirs(folder_paths.get_input_directory(), VIDEO_BATCH_EXTS)),
    })


register_get_route("/mxd/image_batch/folders", _mxd_list_image_batch_folders)
register_get_route("/mxd/video_batch/folders", _mxd_list_video_batch_folders)


class LoadVideoBatchMXD:
    DESCRIPTION = """Load videos from an inputs or outputs folder as a batch."""
    TITLE = "Load Video Batch (Inputs/Outputs)"
    CATEGORY = "MXD/Video"

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("VIDEO",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "load_batch"

    @classmethod
    def INPUT_TYPES(cls):
        # Include folders from both sources when they contain a video.
        union = _indent_paths(_list_image_batch_subdirs_union(
            folder_paths.get_output_directory(), folder_paths.get_input_directory(), VIDEO_BATCH_EXTS
        ))
        return {
            "required": {
                "source": (("outputs", "inputs"), {"default": "outputs"}),
                "folder": (tuple(union), {"default": ""}),
            }
        }

    def load_batch(self, folder: str, source: str = "outputs"):
        if not HAVE_COMFY_API_VIDEO:
            raise RuntimeError(
                "[LoadVideoBatchMXD] Video output requires a newer ComfyUI core with "
                "comfy_api.latest / comfy_api.input_impl support. Please update ComfyUI."
            )

        folder = folder.lstrip("  ")
        root = (
            folder_paths.get_input_directory()
            if source == "inputs"
            else folder_paths.get_output_directory()
        )
        folder_path = os.path.normpath(os.path.join(root, folder)) if folder else root

        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"No such folder: {folder_path}")

        valid_exts = VIDEO_BATCH_EXTS

        # Recursively find all matching files
        files = []
        for dirpath, dirnames, filenames in os.walk(folder_path):
            dirnames.sort()
            for f in sorted(filenames):
                if f.lower().endswith(valid_exts):
                    files.append(os.path.join(dirpath, f))

        if not files:
            raise FileNotFoundError(f"No valid videos found in folder '{folder_path}' (including subfolders)")

        videos = [VideoFromFile(path) for path in files]

        return (videos,)


########################################################################################################################

class SaveImage_MXD:
    TITLE = "Save Image MXD"
    CATEGORY = "MXD/Image"
    OUTPUT_NODE = True
    FUNCTION = "save"

    DESCRIPTION = """Save images to the output folder or preview them."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Images to preview and/or save."}),
                "filename_prefix": ("STRING", {
                    "default": "ComfyUI",
                    "tooltip": "File name prefix. Tip: you can use a subfolder like 'tests/my_run'."
                }),
                "mode": ([
                    "Save + Preview",
                    "Save Only",
                    "Preview only"
                ], {
                    "default": "Save + Preview",
                    "tooltip": "Choose whether to write files to disk, only preview, or save quietly."
                }),
            },
            "optional": {
                "embed_workflow": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Embed workflow metadata when saving PNG previews/files."
                }),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    OUTPUT_TOOLTIPS = ("Saves and/or previews the images.",)

    @staticmethod
    def _filtered_extra_pnginfo(extra_pnginfo, embed_workflow):
        if embed_workflow or not isinstance(extra_pnginfo, dict):
            return extra_pnginfo
        filtered = {k: v for k, v in extra_pnginfo.items() if str(k).lower() != "workflow"}
        return filtered or None

    def save(self, images, filename_prefix, mode, embed_workflow=True, prompt=None, extra_pnginfo=None):
        if embed_workflow:
            save_prompt = prompt
            save_extra_pnginfo = self._filtered_extra_pnginfo(extra_pnginfo, True)
        else:
            # Core SaveImage embeds the hidden `prompt` graph too.
            # Drop both to truly disable workflow reconstruction from saved files.
            save_prompt = None
            save_extra_pnginfo = None

        if mode.startswith("Preview"):
            return PreviewImage().save_images(images, filename_prefix, save_prompt, save_extra_pnginfo)
        result = SaveImage().save_images(images, filename_prefix, save_prompt, save_extra_pnginfo)
        if mode == "Save Only" and isinstance(result, dict):
            # Strip UI previews so nothing shows up in the ComfyUI viewer.
            return {k: v for k, v in result.items() if k != "ui"}
        return result

########################################################################################################################

NODE_CLASS_MAPPINGS = {
    "Load Video Batch MXD": LoadVideoBatchMXD,
    "Save Image MXD": SaveImage_MXD,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Load Video Batch MXD": "Load Video Batch (Inputs/Outputs) MXD",
    "Save Image MXD": "Save Image MXD",
}
