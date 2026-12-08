"""Image scaling to model-safe megapixel targets + resolution matchers.

Registered nodes:
  DownscaleImageToTotalPixelsMXD               Downscale Image MXD
  Image Scale To Total Pixels (SDXL Safe)       Scale SDXL Image MXD
  Flux Image Scale To Total Pixels (Flux Safe)  Scale Flux Image MXD
  ResolutionSelectorMXD                          Resolution Selector MXD
  ScaleImageSizeMXD                              Scale Image Size MXD
"""
from __future__ import annotations
import math, comfy, comfy.utils, torch
from .latents import ResolutionSelectorEmptyLatentImage

########################################################################################################################
class DownscaleImageToTotalPixelsMXD:
    DESCRIPTION = """Reduce images toward a megapixel target without ever increasing either dimension. Aligns width and height to resolution_steps, including images already below the target. Images with either dimension smaller than one step pass through unchanged."""
    upscale_methods = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "upscale_method": (cls.upscale_methods, {"default": "lanczos"}),
            "megapixels": ("FLOAT", {
                "default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01,
                "tooltip": "Downscale toward this target; smaller images are only aligned to resolution_steps. Uses 1024 × 1024 pixels per MP, like core.",
            }),
            "resolution_steps": ("INT", {
                "default": 1, "min": 1, "max": 256, "advanced": True,
                "tooltip": "Align both dimensions to this multiple without enlarging. Rounding may put the result slightly above the megapixel target.",
            }),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "downscale"
    CATEGORY = "MXD/Upscaling"

    def downscale(self, image, upscale_method, megapixels, resolution_steps=1):
        _, height, width, _ = image.shape
        # No positive aligned size fits when a source dimension is below a step.
        if min(height, width) < resolution_steps:
            return (image,)

        scale = min(1.0, math.sqrt(megapixels * 1024 * 1024 / (width * height)))

        def aligned_size(size):
            nearest = max(1, round(size * scale / resolution_steps))
            return min(nearest, size // resolution_steps) * resolution_steps

        new_width, new_height = aligned_size(width), aligned_size(height)
        if (new_width, new_height) == (width, height):
            return (image,)
        samples = comfy.utils.common_upscale(
            image.movedim(-1, 1), new_width, new_height, upscale_method, "disabled"
        )
        return (samples.movedim(1, -1),)

########################################################################################################################
# Image Scale To Total Pixels (SDXL Safe)
class SDXLImageScaleToTotalPixelsSafe:
    DESCRIPTION = """Scale to a target megapixel count and keep aspect ratio. Skips SDXL-safe sizes."""
    upscale_methods = ["bilinear", "bicubic", "lanczos", "nearest-exact", "area"]

    # SDXL-safe resolutions (width, height) – store one orientation only,
    # the code will check both (w, h) and (h, w)
    SDXL_SAFE_RESOLUTIONS = [
        (1024, 1024),
        (1152, 896),
        (1216, 832),
        (1344, 768),
        (1536, 640),
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "upscale_method": (cls.upscale_methods, {"default": "bilinear"}),
                "total_megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.01,
                        "max": 128.0,
                        "step": 0.01,
                        "tooltip": "Set the total megapixels (e.g., 1.0 = 1 MP)",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "MXD/Upscaling"

    def upscale(self, image, upscale_method, total_megapixels):
        if upscale_method in ["nearest-exact", "area"]:
            raise Exception(
                f"❌ '{upscale_method}' gives poor results.\n\n"
                f"👉 Go to the Scale SDXL Image MXD node and switch to another like 'lanczos'.\n\n"
                f"Node may be hidden behind KSampler."
            )

        b, h, w, c = image.shape

        # Skip scaling if the image already matches an SDXL-safe resolution
        if (w, h) in self.SDXL_SAFE_RESOLUTIONS or (h, w) in self.SDXL_SAFE_RESOLUTIONS:
            return (image,)

        # ComfyUI-native megapixel math
        samples = image.movedim(-1, 1)
        orig_h, orig_w = samples.shape[2], samples.shape[3]

        target_pixels = int(round(total_megapixels * 1024 * 1024))
        scale_by = math.sqrt(target_pixels / (orig_w * orig_h))

        new_w = max(1, round(orig_w * scale_by))
        new_h = max(1, round(orig_h * scale_by))

        scaled = comfy.utils.common_upscale(samples, new_w, new_h, upscale_method, "disabled")
        scaled = scaled.movedim(1, -1)
        return (scaled,)

########################################################################################################################
# Flux Image Scale To Total Pixels (Flux Safe)
class FluxImageScaleToTotalPixelsSafe:
    DESCRIPTION = """Scale to a target megapixel count and keep aspect ratio. Skips Flux-safe sizes."""
    upscale_methods = ["bilinear", "bicubic", "lanczos", "nearest-exact", "area"]

    # Flux-safe resolutions (width, height) – stored in one orientation only
    FLUX_SAFE_RESOLUTIONS = [
        (1408, 1408),
        (1728, 1152),
        (1664, 1216),
        (1920, 1088),
        (2176, 960),
        (1024, 1024),
        (1216, 832),
        (1152, 896),
        (1344, 768),
        (1536, 640),
        (320, 320),
        (384, 256),
        (448, 320),
        (448, 256),
        (576, 256),
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "upscale_method": (cls.upscale_methods, {"default": "bilinear"}),
                "total_megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.01,
                        "max": 128.0,
                        "step": 0.01,
                        "tooltip": "Set the total megapixels (e.g., 1.0 = 1 MP)",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "MXD/Upscaling"

    def upscale(self, image, upscale_method, total_megapixels):
        if upscale_method in ["nearest-exact", "area"]:
            raise Exception(
                f"❌ '{upscale_method}' gives poor results.\n\n"
                f"👉 Go to the Scale Flux Image  MXD node and switch to another like 'lanczos'.\n\n"
                f"Node may be hidden behind KSampler."
            )

        b, h, w, c = image.shape

        # Skip scaling if image matches any Flux-safe resolution
        if (w, h) in self.FLUX_SAFE_RESOLUTIONS or (h, w) in self.FLUX_SAFE_RESOLUTIONS:
            return (image,)

        samples = image.movedim(-1, 1)
        orig_h, orig_w = samples.shape[2], samples.shape[3]

        target_pixels = int(round(total_megapixels * 1024 * 1024))
        scale_by = math.sqrt(target_pixels / (orig_w * orig_h))

        new_w = max(1, round(orig_w * scale_by))
        new_h = max(1, round(orig_h * scale_by))

        scaled = comfy.utils.common_upscale(samples, new_w, new_h, upscale_method, "disabled")
        scaled = scaled.movedim(1, -1)
        return (scaled,)

########################################################################################################################

########################################################################################################################
class ResolutionSelectorMXD:
    DESCRIPTION = """Calculate width and height from aspect ratio and megapixel target, with a vertical toggle. Same math as core's Resolution Selector node, minus the separate portrait/landscape entries."""
    CATEGORY = "MXD/Latent"
    FUNCTION = "calculate"
    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("width", "height")
    OUTPUT_TOOLTIPS = ("Calculated width in pixels.", "Calculated height in pixels.")

    # Reuse the same ratio set as the empty-latent version so both nodes agree.
    ASPECT_RATIOS = ResolutionSelectorEmptyLatentImage.ASPECT_RATIOS

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "aspect_ratio": (
                    list(cls.ASPECT_RATIOS.keys()),
                    {"default": "Square (1:1)"}
                ),
                "megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 16.0,
                        "step": 0.1,
                        "tooltip": "Target total megapixels. 1.0 MP ≈ 1024x1024 for square."
                    }
                ),
                "vertical": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "multiple": (
                    "INT",
                    {
                        "default": 8,
                        "min": 8,
                        "max": 128,
                        "step": 4,
                        "tooltip": "Round the calculated resolution to the nearest multiple of this value.",
                        "advanced": True
                    }
                ),
            }
        }

    def calculate(self, aspect_ratio, megapixels, vertical, multiple=8) -> tuple:
        return ResolutionSelectorEmptyLatentImage.dimensions(
            aspect_ratio, megapixels, vertical, multiple
        )
########################################################################################################################

class ScaleImageSizeMXD:
    DESCRIPTION = "Calculate width and height for a megapixel target from the input image's aspect ratio. Reads the image dimensions only."
    CATEGORY = "MXD/Latent"
    FUNCTION = "calculate"
    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("width", "height")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "megapixels": ("FLOAT", {
                    "default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01,
                    "tooltip": "Target area. 1.0 MP corresponds to 1024 × 1024 pixels.",
                }),
            },
            "optional": {
                "multiple": ("INT", {
                    "default": 16, "min": 1, "max": 256, "advanced": True,
                    "tooltip": "Round width and height to the nearest multiple. Rounding can slightly change the aspect ratio and pixel count.",
                }),
            },
        }

    def calculate(self, image, megapixels, multiple=16):
        _, height, width, _ = image.shape
        scale = math.sqrt(megapixels * 1024 * 1024 / (width * height))
        scaled_width = max(1, round(width * scale / multiple)) * multiple
        scaled_height = max(1, round(height * scale / multiple)) * multiple
        return (scaled_width, scaled_height)


NODE_CLASS_MAPPINGS = {
    "DownscaleImageToTotalPixelsMXD": DownscaleImageToTotalPixelsMXD,
    "Image Scale To Total Pixels (SDXL Safe)": SDXLImageScaleToTotalPixelsSafe,
    "Flux Image Scale To Total Pixels (Flux Safe)": FluxImageScaleToTotalPixelsSafe,
    "ResolutionSelectorMXD": ResolutionSelectorMXD,
    "ScaleImageSizeMXD": ScaleImageSizeMXD,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DownscaleImageToTotalPixelsMXD": "Downscale Image MXD",
    "Image Scale To Total Pixels (SDXL Safe)": "Scale SDXL Image MXD",
    "Flux Image Scale To Total Pixels (Flux Safe)": "Scale Flux Image MXD",
    "ResolutionSelectorMXD": "Resolution Selector MXD",
    "ScaleImageSizeMXD": "Scale Image Size MXD",
}
