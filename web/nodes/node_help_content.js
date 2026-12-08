// Keys match the registered node types. The first string is the panel heading.
export const NODE_HELP = new Map(Object.entries({
    "DownscaleImageToTotalPixelsMXD": [
        "Downscale Image MXD",
        "Limit image size without upscaling. ComfyUI’s Scale Image to Total Pixels can enlarge or shrink an image to reach the target. Downscale Image MXD only shrinks toward it.",
        "Set the target to 1 MP. A 2 MP image shrinks toward 1 MP, while a 0.5 MP image stays at its original size with the default resolution steps.",
        "If you set resolution steps above 1, the node can still shrink a smaller image to align its width and height to that multiple.",
    ],
    "ResolutionSelectorMXD": [
        "Resolution Selector MXD",
        "Calculate width and height from an aspect ratio and a megapixel target. It uses the same sizing math as ComfyUI’s Resolution Selector.",
        "Pick a wide ratio once and flip Vertical to get its portrait equivalent. Connect the width and height outputs to a latent generator or any node that accepts dimensions.",
    ],
    "Resolution Selector Empty Latent": [
        "Empty Latent Image MXD",
        "Choose an aspect ratio and megapixel target and create an empty latent in one node. This combines dimension selection and latent creation for samplers that use a standard 4-channel latent.",
        "Set Square and 1 MP to start at 1024 × 1024. Use Vertical to flip a wide preset and Batch Size to generate multiple images at the same resolution.",
    ],
    "ScaleImageSizeMXD": [
        "Scale Image Size MXD",
        "Calculate width and height for a megapixel target using the input image’s aspect ratio. Only the dimensions are read, so the pixel data stays as it is.",
        "Wire the width and height into a latent generator or a separate resize node. Use the multiple setting when the next node needs aligned dimensions.",
    ],
    "Flux Empty Latent Image": [
        "Flux Empty Latent Image MXD",
        "Create an empty latent for FLUX.1 from a resolution preset. The low, standard, and high groups save you from repeatedly entering width and height.",
        "Pick Standard Widescreen for 1344 × 768 and flip Vertical for 768 × 1344. Increase Batch Size to sample several images at that size.",
    ],
    "Sdxl Empty Latent Image": [
        "SDXL Empty Latent Image MXD",
        "Create an empty SDXL latent from a resolution preset. Use this for quick SDXL setups where you want to choose framing without entering exact dimensions.",
        "Choose 1024 × 1024 for a square image. Pick a wider preset and switch on Vertical for a portrait with the same pixel count.",
    ],
    "ZImageTurboEmptyLatentImage": [
        "ZIT Empty Latent Image MXD",
        "Create an empty Z-Image Turbo latent using low, standard, or high resolution presets. The node checks that both dimensions are multiples of 64 and enforces a 6.5-million-pixel limit.",
        "Start at 1024 × 1024 for a square. Choose a wide preset and flip Vertical to switch to a portrait at the same pixel count.",
    ],
    "Flux Image Scale To Total Pixels (Flux Safe)": [
        "Scale Flux Image MXD",
        "Resize toward a megapixel target while preserving the input’s aspect ratio. Images at a recognized Flux preset size pass through unchanged in either orientation.",
        "For example, a 1344 × 768 input keeps that size. An off-preset image can grow or shrink toward your target. Select Lanczos, Bicubic, or Bilinear for the resize.",
    ],
    "Image Scale To Total Pixels (SDXL Safe)": [
        "Scale SDXL Image MXD",
        "Resize toward a megapixel target while preserving the input’s aspect ratio. Images already at one of the SDXL preset sizes pass through unchanged in either orientation.",
        "For example, a 1216 × 832 input keeps that size. An off-preset image can grow or shrink toward your target. Select Lanczos, Bicubic, or Bilinear for the resize.",
    ],
    "Save Image MXD": [
        "Save Image MXD",
        "Choose Save + Preview, Save Only, or Preview Only on one node. Use Save Only for a large batch when you want the files without filling the node with previews.",
        "Turn off Embed Workflow when sharing an image without the ComfyUI workflow or prompt data. Leave it on if you want to restore the graph from the saved PNG.",
    ],
    "Frames_Select_StartEnd_MXD": [
        "Select Frames MXD",
        "Pull a contiguous window out of an IMAGE frame batch. Use it to grab the last few frames of a clip as the starting frames for an extension.",
        "Choose Start or End, then set Count and Offset. In End mode, Count 4 and Offset 1 takes the last four frames. Offset 2 skips the final frame before taking the window.",
    ],
    "FramesRemoveMXD": [
        "Remove Frames MXD",
        "Cut a contiguous window out of an IMAGE frame batch and keep the frames on either side. Use it to trim overlap after extending a clip.",
        "In Start mode, Count 4 and Offset 1 removes the first four frames. Set a larger Offset to leave some leading frames intact. At least one frame must remain.",
    ],
    "CombineVideos_MXD": [
        "Combine Videos MXD",
        "Join two VIDEO clips end to end, with Front Video first and Back Video second. Use it to append a generated extension to its source clip.",
        "Both clips must have matching frame rates and resolutions. Available audio is appended in the same order. If both clips report an audio sample rate, those rates must also match.",
    ],
    "SaveVideoMXD": [
        "Save Video MXD",
        "Save and preview a finished VIDEO. This saver can carry the earlier high-noise workflow into the final file alongside the current stage.",
        "Connect high_workflow from the latent loader and leave Embed Workflow on to merge the two workflows in the saved video metadata. Reopening the final video in ComfyUI can then show both stages together.",
    ],
    "PreviewVideoMXD": [
        "Preview Video MXD",
        "Preview a VIDEO while passing the same video object downstream. Put it before another video node to inspect what that node receives.",
        "The node writes an H.264 scratch preview at previews/preview_temp.mp4. The VIDEO output still carries the original video for later processing.",
    ],
    "Load Video Batch MXD": [
        "Load Video Batch (Inputs/Outputs) MXD",
        "Load all supported videos in a selected input or output folder, including its subfolders. Use it to repeat the same processing across a directory.",
        "Choose Source first, then pick a folder. Downstream nodes receive one VIDEO per file.",
    ],
    "Wan2_2EmptyLatentImageMXD": [
        "Wan 2.2 Empty Latent Image MXD",
        "Create a single-frame WAN latent for a still-image workflow. Choose a video-friendly preset to work at the same dimensions as other parts of your WAN graph.",
        "Pick 832 × 480 and turn on Vertical to get 480 × 832. Use Batch Size for multiple stills.",
    ],
    "wan22EmptyHunyuanLatentVideoMXD": [
        "WAN2.2 Empty Latent Video MXD",
        "Create an empty video latent using WAN widescreen and square presets in 480p or 720p. Use it to start a clip without a source image.",
        "Choose a preset, flip Vertical for portrait, then set Length and Batch Size. The default length is 81 frames.",
    ],
    "WAN22_I2V_Image_Scaler_MXD": [
        "Image Scaler Wan 2.2 I2V MXD",
        "Prepare a source image for WAN 2.2 using its 480p or 720p sizes. Use the shape setting to steer the result toward Tall, Wide, or Square.",
        "Pick Perfect Fit for exact dimensions with edge cropping, or Closest Fit to keep the full image without padding. Send the resized image to your WAN image-to-video node.",
    ],
    "Wan22ImageToVideoMXD": [
        "Wan 2.2 Image to Video MXD",
        "Use a pre-sized image or frame batch to start a WAN 2.2 clip. The node uses the input’s dimensions directly, so it skips the resize and center crop done by core WanImageToVideo.",
        "Size the source upstream with the WAN Image Scaler, then choose the clip length. The positive, negative, and latent outputs go to the sampler.",
    ],
    "WAN22_I2V_Video_Prep_MXD": [
        "WAN 2.2 Video Prep I2V MXD",
        "Resize an entire source clip for a WAN 2.2 extension. The node gives you the resized VIDEO, its frame batch, and its frame rate as separate outputs.",
        "Keep the source FPS or enable Force FPS to drop or repeat frames. Use the resized VIDEO when joining the source to the extension so the dimensions match.",
    ],
    "SaveLatent_I2V_MXD": [
        "Save Latent MXD",
        "Save the latent and its positive and negative conditioning for a later sampling stage. Use it after the high-noise stage of a WAN workflow so you can finish it later.",
        "The node writes a .latent file and a matching .cond.pt file under input/latents. Keep both files together when moving a saved run. VACE workflows can also save the optional trim_latent value.",
    ],
    "LoadLatent_I2V_MXD": [
        "Load Latent MXD",
        "Reload a saved latent with its matching conditioning and available sampler settings. Use it to start a low-noise stage without rerunning the high-noise stage.",
        "Enable Run Folder to queue the other latents in the selected file’s folder. Enable Refresh Before Run when another workflow may have saved new files since the picker was populated.",
    ],
    "LoadLatents_FromFolder_I2V_MXD": [
        "Load Latent Batch MXD",
        "Load every latent in a folder and its subfolders, newest first. The conditioning and sampler settings stay paired with the corresponding samples.",
        "Use it to process a whole set of saved runs. Multi-sample latent files are split into individual items for downstream processing.",
    ],
    "LoadLatent_I2V_Pipe_MXD": [
        "Load Latent Pipe MXD",
        "Reload one saved latent and carry its conditioning, settings, and available source workflow over a single connection. Use it when you want to avoid running a separate wire for each value.",
        "Connect the pipe to Unpack Latent Pipe MXD near the sampler. Turn on Run Folder if the queue should visit the other files in the same folder.",
    ],
    "LoadLatents_FromFolder_I2V_Pipe_MXD": [
        "Load Latent Batch Pipe MXD",
        "Load a folder of saved latents and package each sample with its own conditioning and sampler settings. One output socket carries all the pipes.",
        "Use Unpack Latent Pipe MXD near the sampler. You can keep the same downstream wiring when switching to Load Latent Pipe MXD for a single file.",
    ],
    "LatentPipeUnpack_MXD": [
        "Unpack Latent Pipe MXD",
        "Split an MXD latent pipe back into samples, conditioning, sampler settings, and the output filename prefix. Place it next to the nodes that use those values.",
        "If the pipe carries high_workflow, connect that output to Save Video MXD to include the earlier stage’s workflow in the final video.",
    ],
    "Crop Image By Mask": [
        "Crop Image by Mask MXD",
        "Crop to the smallest rectangle that encloses the selected area of a mask. Use it to pull a subject out of a larger image without entering crop coordinates.",
        "Leave the mask disconnected to pass the image through. If you crop a batch, the resulting crops need matching dimensions to stay in one batch.",
    ],
    "Place Image By Mask": [
        "Place Image by Mask MXD",
        "Place an overlay inside the rectangle defined by a mask on your base image. For example, draw a mask where you want a transparent logo to go.",
        "Keep Maintain Aspect Ratio on to fit and center the overlay, or turn it off to stretch the overlay to the rectangle. The overlay’s own transparency controls which pixels are pasted.",
    ],
    "ImageAndMaskPreviewMXD": [
        "Image and Mask Preview MXD",
        "Blend a chosen color onto the masked area of an image. Try red at partial opacity so you can see whether the mask lines up with the underlying details.",
        "Connect the composite output to Preview Image to inspect it or pass it downstream. Connecting just the mask produces a grayscale image.",
    ],
    "Image Comparer + Save MXD": [
        "Image Comparer MXD",
        "Look at the original and revised image in one node. Use the comparison slider to check details after a retouch or upscale.",
        "The new image is displayed first and is the only one written in Save (New Img) + Preview mode. Use Preview Only while deciding whether to keep the revision.",
    ],
    "Video Comparer MXD": [
        "Video Comparer MXD",
        "Compare a new clip against its original in the same node. Use this after a video edit or upscale to judge the change against the source.",
        "The node creates MP4 previews for inspection. Its VIDEO output passes the new video object onward for another processing step or a separate save node.",
    ],
    "Lora Loader MXD": [
        "Lora Loader MXD",
        "Stack multiple LoRAs in one loader, with a row for each file. Based on rgthree’s Power LoRA Loader, it adds inline controls for model info and row removal.",
        "Toggle a row off to see what that LoRA contributes while keeping its settings. Use Show Strengths to split the model and CLIP strengths. For a model-only workflow, leave CLIP disconnected.",
    ],
    "Krea2EditModelPatchMXD": [
        "Krea 2 Edit MXD",
        "Patch a Krea 2 model for an edit using one source image and an optional second reference. Choose this version when you want separate attention boosts and masks for each image.",
        "White areas of a boost mask show where to apply that reference’s boost, such as over a face. Connect a VAE and send the patched model to a sampler. The source latent comes from Image 1.",
    ],
    "Krea2EditGroundedEncodeMXD": [
        "Krea2 Edit Prompt MXD",
        "Turn an edit instruction and its reference images into Krea 2 conditioning. Use the first image for the scene and the optional second image for a subject reference.",
        "Grounding px limits the longest side sent for vision encoding. Set it to 0 for original size, or leave the first image disconnected for text-only encoding.",
    ],
    "Krea2ImgEditMXD": [
        "Krea2 Img Edit MXD",
        "Patch a Krea 2 model for a single-image edit. The node returns the patched model and a source latent from that image for a separate sampler.",
        "Use the same image in Krea2 Img Edit Prompt MXD to tell the sampler what to change. Raise the boost to increase attention to the image, or leave it at 1.0 for neutral weighting.",
    ],
    "Krea2ImgPromptMXD": [
        "Krea2 Img Edit Prompt MXD",
        "Encode an edit instruction with the same image you connect to Krea2 Img Edit MXD. Send the conditioning output to the sampler alongside the patched model.",
        "For example, enter ‘change the jacket to red’ with the source photo connected. Vision encoding caps its longest side at 768 px. The source image stays at its original size.",
    ],
    "Krea2TwoImgEditMXD": [
        "Krea2 2 Img Edit MXD",
        "Edit a base image using a second image as an appearance reference. The base guides layout and supplies the source latent, while the reference has freer placement.",
        "For example, use a room as the base and a chair as the reference. Match that order in Krea2 2 Img Edit Prompt MXD and adjust the two boosts to control each image’s influence.",
    ],
    "Krea2TwoImgPromptMXD": [
        "Krea2 2 Img Edit Prompt MXD",
        "Encode a Krea 2 instruction with a base image and an appearance reference. Connect both images in the same order as Krea2 2 Img Edit MXD and send the conditioning to the sampler.",
        "For example, ask it to put the chair from the reference into the base room. Vision encoding caps each reference at 768 px on its longest side.",
    ],
    "Label (rgthree)": [
        "Label (rgthree)",
        "Add a floating text label to the canvas for a section heading or a note. Maxed Out supplies this compatible label when rgthree-comfy hasn’t registered its own.",
        "Double-click the label to edit its title and style. Use \\n in the title for a line break, or clear the font color to follow the ComfyUI theme.",
    ],
}));
