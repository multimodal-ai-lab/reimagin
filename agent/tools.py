from gradio_client import Client, file
from multimodal_conversable_agent import MultimodalConversableAgent
from PIL import Image, ImageDraw
import numpy as np
import tempfile
import time, os, glob
import cv2, json, sys, random, requests
import numpy as np
from PIL import Image
from matplotlib import colormaps
from matplotlib.colors import Normalize
from io import BytesIO
import base64
from typing import Optional
import re
from concurrent.futures import ThreadPoolExecutor, as_completed


class APIFailureError(Exception):
    """Raised when an external API call fails (e.g. image generation, video generation).
    
    This exception is detected by the agent framework to optionally halt the task
    when --continue-after-api-failure is NOT set (default behaviour).
    """
    pass

# Load all vision experts
from config import (
    SOM_ADDRESS, GROUNDING_DINO_ADDRESS, DEPTH_ANYTHING_ADDRESS,
    GEMINI_API_KEY, WAN_FLF2V_SERVER_ADDRESS,
    FAL_API_KEY, IMAGE_MODEL,
)

from video_utils import _get_optimal_video_size, _resize_image_for_video, _extract_frames_from_video

# Lazily create Gradio clients so importing this module doesn't force connections
_som_client = None
_gd_client = None
_da_client = None


def _get_som_client():
    """Lazily initialize and return the Set of Marks (SOM) client."""
    global _som_client
    if _som_client is None:
        _som_client = Client(SOM_ADDRESS)
    return _som_client


def _get_gd_client():
    """Lazily initialize and return the Grounding DINO client."""
    global _gd_client
    if _gd_client is None:
        _gd_client = Client(GROUNDING_DINO_ADDRESS)
    return _gd_client


def _get_da_client():
    """Lazily initialize and return the DepthAnything client."""
    global _da_client
    if _da_client is None:
        _da_client = Client(DEPTH_ANYTHING_ADDRESS)
    return _da_client



class AnnotatedImage:
    # A class to represent an annotated image. It contains the annotated image and the original image.
    
    def __init__(self, annotated_image: Image.Image, original_image: Image.Image=None):
        self.annotated_image = annotated_image
        self.original_image = original_image



def segment_and_mark(image, granularity:float = 1.8, alpha:float = 0.1, anno_mode:list = ['Mask', 'Mark']):
    """Use a segmentation model to segment the image, and add colorful masks on the segmented objects. Each segment is also labeled with a number.
    The annotated image is returned along with the bounding boxes of the segmented objects.
    This tool may help you to better reason about the relationship between objects, which can be useful for spatial reasoning etc.

    Args:
        image (PIL.Image.Image): the input image
        granularity (float, optional): The granlarity of the segmentation. Rranges from 0 to 2.5. The higher the more fine-grained. Defaults to 1.8.
        alpha (float, optional): The alpha of the added colorful masks. Defaults to 0.1.
        anno_mode (list, optional): What annotation is added on the input image. Mask is the colorful masks. And mark is the number labels. Defaults to ['Mask', 'Mark'].

    Returns:
        output_image (AnnotatedImage): the original image annotated with colorful masks and number labels. Each mask is labeled with a number. The number label starts at 1.
        bboxes (List): listthe bounding boxes of the masks.The order of the boxes is the same as the order of the number labels.
        
    Example:
        User request: I want to find a seat close to windows, where should I sit?
        Code:
        ```python
        image = Image.open("sample_img.jpg")
        output_image, bboxes = segment_and_mark(image)
        display(output_image.annotated_image)
        ```
        Model reply: You can sit on the chair numbered as 5, which is close to the window.
        User: Give me the bounding box of that chair.
        Code:
        ```python
        print(bboxes[4]) # [0.24, 0.21, 0.3, 0.4]
        ```
        Model reply: The bounding box of the chair numbered as 5 is [0.24, 0.21, 0.3, 0.4].
    """
    
    
    with tempfile.NamedTemporaryFile(delete=True) as tmp_file:
        image.save(tmp_file.name, 'JPEG')
        image = tmp_file.name

        outputs = _get_som_client().predict(file(image), granularity, alpha, "Number", anno_mode)

        original_image = Image.open(image)
        output_image = Image.open(outputs[0])
        
        output_image = AnnotatedImage(output_image, original_image)
        
        w,h = output_image.annotated_image.size
                
        masks = outputs[1]
        
        bboxes = []
        
        for mask in masks:
            bbox = mask['bbox']
            bboxes.append((bbox[0]/w, bbox[1]/h, bbox[2]/w, bbox[3]/h))
        
    return output_image, bboxes


def detection(image, objects, box_threshold:float = 0.35, text_threshold:float = 0.25):
    """Object detection using Grounding DINO model. It returns the annotated image and the bounding boxes of the detected objects.
    The text can be simple noun, or simple phrase (e.g., 'bus', 'red car'). Cannot be too hard or the model will break.
    The detector is not perfect, it may wrongly detect objects or miss some objects.
    Also, notice that the bounding box label might be out of the image boundary.
    You should use the output as a reference, not as a ground truth.

    Args:
        image (PIL.Image.Image): the input image
        objects (List[str]): a list of objects to detect. Each object should be a simple noun or a simple phrase.

    Returns:
        output_image (AnnotatedImage): the original image, annotated with bounding boxes. Each box is labeled with the detected object, and an index.
        processed boxes (List): listthe bounding boxes of the detected objects
    
    Example:
        image = Image.open("sample_img.jpg")
        output_image, boxes = detection(image, ["bus"])
        display(output_image.annotated_image)
        print(boxes) # [[0.24, 0.21, 0.3, 0.4], [0.6, 0.3, 0.2, 0.3]]
    """
    
    with tempfile.NamedTemporaryFile(delete=True) as tmp_file:
        image.save(tmp_file.name, 'JPEG')
        image = tmp_file.name
    
        outputs = _get_gd_client().predict(file(image), ', '.join(objects), box_threshold, text_threshold)
        
        # process images
        original_image = Image.open(image)
        output_image = Image.open(outputs[0])
        output_image = AnnotatedImage(output_image, original_image)
        
        # process boxes
        boxes = outputs[1]['boxes']
        processed_boxes = []
        
        for box in boxes:
            processed_boxes.append((box[0]-box[2]/2, box[1] - box[3]/2, box[2], box[3]))
        
    return output_image, processed_boxes



def depth(image):
    """Depth estimation using DepthAnything model. It returns the depth map of the input image. 
    A colormap is used to represent the depth. It uses Inferno colormap. The closer the object, the warmer the color.
    This tool may help you to better reason about the spatial relationship, like which object is closer to the camera.
    Depth can also help you to understand the 3D structure of the scene, which can be useful for analyzing the motion between frames, etc.

    Args:
        image (PIL.Image.Image): the input image

    Returns:
        output_image (PIL.Image.Image): the depth map of the input image
        
    Example:
        image = Image.open("sample_img.jpg")S
        output_image = depth(image)
        display(output_image)
    """
    with tempfile.NamedTemporaryFile(delete=True) as tmp_file:
        image.save(tmp_file.name, 'JPEG')
        image = tmp_file.name
        outputs = _get_da_client().predict(file(image))
    output_image = Image.open(outputs)
    
    return output_image


def crop_image(image, x:float, y:float, width:float, height:float):
    """Crop the image based on the normalized coordinates.
    Return the cropped image.
    This has the effect of zooming in on the image crop.

    Args:
        image (PIL.Image.Image): the input image
        x (float): the horizontal coordinate of the upper-left corner of the box
        y (float): the vertical coordinate of that corner
        width (float): the box width
        height (float): the box height

    Returns:
        cropped_img (PIL.Image.Image): the cropped image
        
    Example:
        image = Image.open("sample_img.jpg")
        cropped_img = crop_image(image, 0.2, 0.3, 0.5, 0.4)
        display(cropped_img)
    """
    
    # get height and width of image
    w, h = image.size
    
    # limit the range of x and y
    x = min(max(0, x), 1)
    y = min(max(0, y), 1)
    x2 = min(max(0, x+width), 1)
    y2 = min(max(0, y+height), 1)
    
    cropped_img = image.crop((x*w, y*h, x2*w, y2*h))
    return cropped_img


def subtract_images(image1: Image.Image, image2: Image.Image):
    """Subtract image2 from image1, treating white pixels as zero.
    White pixels (value 255) are treated as zero in the subtraction operation.
    This means white areas contribute nothing to the subtraction, and darker areas contribute more.
    The result shows the difference between the two images, with white areas preserved from image1.
    
    Args:
        image1 (PIL.Image.Image): The first image (minuend).
        image2 (PIL.Image.Image): The second image (subtrahend) to subtract from image1.
    
    Returns:
        result_image (PIL.Image.Image): The result of image1 - image2, treating white as zero.
        
    Example:
        image1 = Image.open("image1.jpg")
        image2 = Image.open("image2.jpg")
        result = subtract_images(image1, image2)
        display(result)
    """
    # Convert both images to RGB
    img1 = image1.convert('RGB')
    img2 = image2.convert('RGB')
    
    # Convert to numpy arrays
    arr1 = np.array(img1, dtype=np.float32)
    arr2 = np.array(img2, dtype=np.float32)
    
    # Ensure both images have the same size
    if arr1.shape != arr2.shape:
        # Resize img2 to match img1
        img2 = img2.resize(img1.size, Image.Resampling.LANCZOS)
        arr2 = np.array(img2, dtype=np.float32)
    
    # Treat white as zero: convert to "zero-based" space where white (255) becomes 0
    arr1_zero_based = 255 - arr1  # white becomes 0, black becomes 255
    arr2_zero_based = 255 - arr2  # white becomes 0, black becomes 255
    
    # Subtract: result = image1 - image2 (in zero-based space)
    result_zero_based = arr1_zero_based - arr2_zero_based
    
    # Clip negative values to 0
    result_zero_based = np.clip(result_zero_based, 0, 255)
    
    # Convert back to normal color space (0 becomes white, 255 becomes black)
    result = 255 - result_zero_based
    
    # Ensure values are in valid range [0, 255] and convert to uint8
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    # Convert back to PIL Image
    result_img = Image.fromarray(result)
    
    return result_img


def zoom_in_image_by_bbox(image, box, padding=0.05):
    """A simple wrapper function to crop the image based on the bounding box.
    The zoom factor cannot be too small. Minimum is 0.1

    Args:
        image (PIL.Image.Image): the input image
        box (List[float]): the bounding box in the format of [x, y, w, h]
        padding (float, optional): The padding for the image crop, outside of the bounding box. Defaults to 0.05.

    Returns:
        cropped_img (PIL.Image.Image): the cropped image
        
    Example:
        image = Image.open("sample_img.jpg")
        annotated_img, boxes = detection(image, "bus")
        cropped_img = zoom_in_image_by_bbox(image, boxes[0], padding=0.1)
        display(cropped_img)
    """
    assert padding >= 0.05, "The padding should be at least 0.05"
    x, y, w, h = box
    x, y, w, h = x-padding, y-padding, w+2*padding, h+2*padding
    return crop_image(image, x, y, w, h)
        

def sliding_window_detection(image: Image.Image, objects):
    """Deal with the case when the user query is asking about objects that are not seen by the model.
    In that case, the most common reason is that the object is too small such that both the vision-language model and the object detection model fail to detect it.
    This function tries to detect the object by sliding window search.
    With the help of the detection model, it tries to detect the object in the zoomed-in patches.
    The function returns a list of annotated images that may contain at leas one of the objects, annotated with bounding boxes.
    It also returns a list of a list of bounding boxes of the detected objects.

    Args:
        image (PIL.Image.Image): the input image
        objects (List[str]): a list of objects to detect. Each object should be a simple noun or a simple phrase.
        
    Returns:
        possible_patches (List[AnnotatedImage]): a list of annotated zoomed-in images that may contain the object, annotated with bounding boxes.
        possible_boxes (List[List[List[Float]]]): For each image in possible_patches, a list of bounding boxes of the detected objects. 
            The coordinates are w.r.t. each zoomed-in image. The order of the boxes is the same as the order of the images in possible_patches.
            
    Example:
        image = Image.open("sample_img.jpg")
        possible_patches, possible_boxes = search_object_and_zoom(image, ["bird", "sign"])
        for i, patch in enumerate(possible_patches):
            print(f"Patch {i}:")
            display(patch.annotated_image)
        
        # print the bounding boxes of the detected objects in the first patch
        print(possible_boxes[0]) # [[0.24, 0.21, 0.3, 0.4], [0.6, 0.3, 0.2, 0.3]]
    """
    
    def check_if_box_margin(box, margin=0.005):
        x_margin = min(box[0], 1-box[0]-box[2])
        y_margin = min(box[1], 1-box[1]-box[3])
        return x_margin < margin or y_margin < margin
    
    # # first try to detect the object
    # annotated_img, detection_boxes = detection(image, text)
    
    # if len(detection_boxes) != 0:
    #     return [annotated_img], [detection_boxes]
    
    # if not detected, do sliding window search
    box_width = 1/3
    box_height = 1/3

    possible_patches = []
    possible_boxes = []
    
    for x in np.arange(0, 7/9, 2/9):
        for y in np.arange(0, 7/9, 2/9):
            cropped_img = crop_image(image, x, y, box_width, box_height)
            annotated_img, detection_boxes= detection(cropped_img, objects)
            
            # if one of the boxes is not too close to the edge, save it
            margin_flag = True
            for box in detection_boxes:
                if not check_if_box_margin(box):
                    margin_flag = False
                    break
            
            # if the object is detected and the box is not too close to the edge
            if len(detection_boxes) != 0 and not margin_flag:
                possible_patches.append(annotated_img)
                possible_boxes.append(detection_boxes)

    return possible_patches, possible_boxes


def overlay_images(background_img, overlay_img, alpha=0.3, bounding_box=[0, 0, 1, 1]):
    """
    Overlay an image onto another image with transparency.
    This is particularly useful visualizing heatmap while preserving some info from the original image.
    For example, you can overlay a segmented image on a heatmap to better understand the spatial relationship between objects.
    It will also help seeing the labels, circles on the original image that may not be visible on the heatmap.

    Args:
    background_img_pil (PIL.Image.Image): The background image in PIL format.
    overlay_img_pil (PIL.Image.Image): The image to overlay in PIL format.
    alpha (float): Transparency of the overlay image.
    bounding_box (List[float]): The bounding box of the overlay image. The format is [x, y, w, h]. The coordinates are normalized to the background image. Defaults to [0, 0, 1, 1].

    Returns:
    PIL.Image.Image: The resulting image after overlay, in PIL format.
    s
    Example:
        image = Image.open('original.jpg')
        depth_map = depth(image)
        overlayed_image = overlay_images(depth_map, image, alpha=0.3)
        display(overlayed_image)
    """
    # Calculate the actual pixel coordinates of the bounding box
    bg_width, bg_height = background_img.size
    x = int(bounding_box[0] * bg_width)
    y = int(bounding_box[1] * bg_height)
    w = int(bounding_box[2] * bg_width)
    h = int(bounding_box[3] * bg_height)

    # Resize overlay image to the bounding box size
    overlay_resized = overlay_img.resize((w, h), Image.Resampling.LANCZOS)

    # Adjust the overlay image's transparency
    overlay_with_alpha = overlay_resized.copy()
    overlay_with_alpha.putalpha(int(255 * alpha))  # Set the transparency level

    # Create a new image for the result and copy the background image to it
    new_img = Image.new('RGBA', background_img.size, (255, 255, 255, 255))
    new_img.paste(background_img, (0,0))

    # Paste the overlay image onto the new image with transparency
    new_img.paste(overlay_with_alpha, (x, y, x + w, y + h), overlay_with_alpha)

    return new_img.convert('RGB')  # Convert back to RGB if needed


# Module-level variable to store previous run directory for image reuse
_previous_run_dir = None

# Module-level variable to store the current task's output directory for saving collages/debug images
_current_task_output_dir = None


def _get_image_provider(model: str) -> str:
    """Infer the image generation provider from the model name.
    
    - fal.ai models start with "fal-ai/" (e.g. "fal-ai/flux-2/edit")
    - Everything else is treated as a Google Gemini model
    """
    if model.startswith("fal-ai/"):
        return "fal"
    return "gemini"


def _aspect_ratio_to_fal_size(aspect_ratio: str) -> str:
    """Map a 'W:H' aspect ratio string to a fal.ai image_size identifier."""
    mapping = {
        "1:1":  "square_hd",
        "4:3":  "landscape_4_3",
        "3:4":  "portrait_4_3",
        "16:9": "landscape_16_9",
        "9:16": "portrait_16_9",
        "3:2":  "landscape_4_3",
        "2:3":  "portrait_4_3",
    }
    return mapping.get(aspect_ratio, "landscape_16_9")


def _pil_to_data_url(img: "Image.Image") -> str:
    """Encode a PIL Image as a lossless PNG data-URL string."""
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _generate_image_fal(prompt: str, images=None, aspect_ratio=None) -> "Image.Image":
    """Internal helper: generate an image via the fal.ai API.
    
    The model name from IMAGE_MODEL is always used exactly as-is.
    Set IMAGE_MODEL (or --image-model) to the exact fal.ai endpoint you want.
    
    When input images are provided, the function sends both ``image_url``
    (first image, for models like Kontext that accept a single image) and
    ``image_urls`` (all images as a list, for models like FLUX.2 edit that
    accept multiple references).  Each model will use whichever parameter
    it recognises and ignore the other.
    """
    try:
        import fal_client
    except ImportError:
        raise ImportError(
            "fal-client package is required for fal.ai image generation. "
            "Install it with: pip install fal-client"
        )

    import config as _cfg
    fal_key = getattr(_cfg, "FAL_API_KEY", FAL_API_KEY)
    model = getattr(_cfg, "IMAGE_MODEL", IMAGE_MODEL)

    if not fal_key:
        raise ValueError("FAL_API_KEY is not set in config.py or environment variables")

    os.environ["FAL_KEY"] = fal_key

    # Normalise input images
    input_images: list = []
    if images is not None:
        if isinstance(images, Image.Image):
            input_images = [images]
        elif isinstance(images, list):
            input_images = images
        else:
            raise TypeError("images must be a PIL.Image.Image or a list of PIL.Image.Image objects")

    max_retries = 5
    retry_delay = 5

    for attempt in range(max_retries):
        try:
            arguments = {"prompt": prompt}

            if input_images:
                data_urls = [_pil_to_data_url(img) for img in input_images]
                # image_url  (singular) — for models like Kontext that take one image
                arguments["image_url"] = data_urls[0]
                # image_urls (plural)   — for models like FLUX.2 edit that take a list
                arguments["image_urls"] = data_urls

            print(f"[fal.ai] Calling model: {model}")
            result = fal_client.subscribe(
                model,
                arguments=arguments,
                with_logs=True,
                on_queue_update=lambda update: None,
            )

            # ── Decode the result ─────────────────────────────────────────
            image_url = result["images"][0]["url"]

            if image_url.startswith("data:"):
                _, b64data = image_url.split(",", 1)
                image_bytes = base64.b64decode(b64data)
            else:
                resp = requests.get(image_url, timeout=60)
                resp.raise_for_status()
                image_bytes = resp.content

            return Image.open(BytesIO(image_bytes))

        except Exception as e:
            error_str = str(e)
            if attempt < max_retries - 1:
                print(
                    f"[fal.ai] Error: {error_str}. "
                    f"Retrying in {retry_delay}s... (Attempt {attempt + 1}/{max_retries})"
                )
                time.sleep(retry_delay)
            else:
                raise APIFailureError(
                    f"fal.ai generate_image failed after {max_retries} attempts. "
                    f"Last error: {error_str}"
                )


def generate_image(prompt: str, images = None, aspect_ratio = None):
    """Generate an image using Google Gemini API based on a text prompt and optionally one or more input images.
    This tool can create new images from text descriptions or modify existing images based on prompts.
    The generated image is automatically saved to a file.

    Args:
        prompt (str): The text prompt describing the image to generate or the modification to make.
        images (PIL.Image.Image or List[PIL.Image.Image], optional): An optional single image or list of images 
            to use as a base or reference for generation.
        aspect_ratio (str, optional): The aspect ratio for the generated image (e.g., "16:9", "1:1", "4:3").
            If provided, it will be used regardless of whether images are provided. If not provided and images are provided,
            the API will automatically match the first input image's aspect ratio. If not provided and no images are provided,
            defaults to "16:9".

    Returns:
        generated_image (PIL.Image.Image): The generated image
        
    Example:
        # Generate an image from a text prompt
        generated_img = generate_image("A futuristic city skyline at sunset with flying cars")
        display(generated_img)
        
        # Generate an image based on a single existing image and a prompt
        input_img = Image.open("sample_img.jpg")
        modified_img = generate_image("Make this image look like a watercolor painting", images=input_img)
        display(modified_img)
        
        # Generate an image based on multiple images and a prompt
        img1 = Image.open("image1.jpg")
        img2 = Image.open("image2.jpg")
        combined_img = generate_image("Combine these images into a single scene", images=[img1, img2])
        display(combined_img)
        
        # Generate an image with a specific aspect ratio even when images are provided
        modified_img = generate_image("Make this image look like a watercolor painting", images=input_img, aspect_ratio="1:1")
        display(modified_img)
    """
    # Check if we should reuse an image from a previous run
    global _previous_run_dir
    if _previous_run_dir and os.path.exists(_previous_run_dir):
        # Find AI-generated images (PNG files that don't match image_*.jpg pattern)
        png_files = glob.glob(os.path.join(_previous_run_dir, "*.png"))
        jpg_files = glob.glob(os.path.join(_previous_run_dir, "image_*.jpg"))
        jpg_basenames = {os.path.basename(f) for f in jpg_files}
        
        # Filter out input images - AI generated images are PNGs that aren't named like image_*.jpg
        ai_generated_images = [
            f for f in png_files 
            if os.path.basename(f) not in jpg_basenames
        ]
        
        if len(ai_generated_images) > 1:
            raise ValueError(
                f"Multiple AI-generated images found in previous run directory '{_previous_run_dir}': "
                f"{[os.path.basename(f) for f in ai_generated_images]}. "
                f"Expected exactly one AI-generated image per task instance."
            )
        elif len(ai_generated_images) == 1:
            # Use the AI-generated image found
            cached_image_path = ai_generated_images[0]
            print(f"[generate_image] REUSING AI-generated image from previous run:")
            print(f"  Path: {cached_image_path}")
            print(f"  Filename: {os.path.basename(cached_image_path)}")
            return Image.open(cached_image_path)

    # ── Provider dispatch ─────────────────────────────────────────────────────
    import config as _cfg
    active_model = getattr(_cfg, "IMAGE_MODEL", IMAGE_MODEL)
    provider = _get_image_provider(active_model)

    if provider == "fal":
        return _generate_image_fal(prompt, images, aspect_ratio)

    # ── Default: Google Gemini ────────────────────────────────────────────────
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise ImportError("google-genai package is required. Install it with: pip install --upgrade google-genai")
    
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in config.py or environment variables")
    
    # Initialize the GenAI client
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    # Collect all input images - handle both single image and list of images
    input_images = []
    if images is not None:
        if isinstance(images, Image.Image):
            # Single image provided
            input_images = [images]
        elif isinstance(images, list):
            # List of images provided
            input_images = images
        else:
            raise TypeError("images parameter must be a PIL.Image.Image or a list of PIL.Image.Image objects")
    
    # Prepare content parts
    parts = [types.Part(text=prompt)]
    
    # Add all input images to the parts list
    if len(input_images) > 0:
        for img in input_images:
            # Convert PIL Image to bytes and base64
            buffer = BytesIO()
            img.save(buffer, format='JPEG')
            image_bytes = buffer.getvalue()
            image_data = base64.b64encode(image_bytes).decode("utf-8")
            
            # Add image part
            parts.append(types.Part(inline_data=types.Blob(
                mime_type="image/jpeg",
                data=image_data
            )))
    
    # Determine aspect ratio configuration
    # If aspect_ratio is provided, use it regardless of whether images are provided
    # If not provided and images are provided, don't specify aspect_ratio (API will match first image)
    # If not provided and no images, use default "16:9"
    if aspect_ratio is not None:
        # Use provided aspect ratio
        image_config = types.ImageConfig(aspect_ratio=aspect_ratio, image_size="2K")
    elif len(input_images) > 0:
        # No aspect ratio provided but images are provided - let API handle it automatically
        image_config = types.ImageConfig(image_size="2K")
    else:
        # No aspect ratio and no images - use default
        image_config = types.ImageConfig(aspect_ratio="16:9", image_size="2K")
    
    # Configure the request for image generation
    config = types.GenerateContentConfig(
        response_modalities=[types.Modality.IMAGE],
        image_config=image_config
    )
    
    # Generate content with retry logic
    max_retries = 5
    retry_delay = 5  # seconds
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=parts,
                config=config
            )
            
            # Process the response to extract the generated image
            # Response structure: response.candidates[0].content.parts
            if hasattr(response, 'candidates') and len(response.candidates) > 0:
                candidate = response.candidates[0]
                if hasattr(candidate, 'content'):
                    if hasattr(candidate.content, 'parts') and candidate.content.parts is not None:
                        for part in candidate.content.parts:
                            # Check if this part contains inline_data (image)
                            if hasattr(part, 'inline_data'):
                                image_data = part.inline_data.data
                                # Decode base64 if it's a string, otherwise it might already be bytes
                                if isinstance(image_data, str):
                                    image_bytes = base64.b64decode(image_data)
                                else:
                                    image_bytes = image_data
                                generated_image = Image.open(BytesIO(image_bytes))
                                
                                # Save the generated image to a file
                                # Use a unique filename based on timestamp
                                timestamp = int(time.time() * 1000000)  # microseconds for uniqueness
                                filename = f"generated_image_{timestamp}.png"
                                # generated_image.save(filename)
                                
                                # Return the generated PIL Image
                                return generated_image
                    else:
                        # parts is None or doesn't exist - log for debugging
                        if attempt == max_retries - 1:
                            print(f"Warning: candidate.content.parts is None or empty. This may indicate an API issue.")
            
            # If we get here, no image was found in the response
            if attempt < max_retries - 1:
                print(f"Warning: No image found in API response. Retrying in {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                time.sleep(retry_delay)
            else:
                print(f"Error: No image was generated in the API response after {max_retries} attempts.")
                raise APIFailureError("No image was generated in the API response after all retries")
                
        except Exception as e:
            error_str = str(e)
            error_msg_lower = error_str.lower()
            
            # Check for geographic restriction error - don't retry as it won't help
            # This error specifically indicates the feature is not available in the user's region
            # Note: Google may have recently changed regional availability/enforcement
            if "not available in your country" in error_msg_lower:
                raise APIFailureError(
                    f"Gemini image generation is not available in your country/region.\n"
                    f"Original error: {error_str}\n\n"
                    f"This may be a recent change in Google's service availability.\n\n"
                    f"Possible solutions:\n"
                    f"1. Check Google's Gemini API status page for service updates or regional changes\n"
                    f"2. Use a VPN to connect from a supported region (if allowed by your organization)\n"
                    f"3. Use the --previous-run-dir flag to reuse images from a previous run\n"
                    f"4. Use a different image generation service/API\n"
                    f"5. Check if your API key or account settings have changed"
                )
            
            # Retry on other exceptions (API errors, network issues, etc.)
            if attempt < max_retries - 1:
                print(f"Error during API call: {error_str}. Retrying in {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                time.sleep(retry_delay)
            else:
                # Last attempt failed, raise as APIFailureError
                raise APIFailureError(f"generate_image API call failed after {max_retries} attempts. Last error: {error_str}")


def _create_selection_collage(
    input_images: list,
    candidate_images: list,
    selected_index: int,
    prompt: str,
    cell_size: int = 512,
    border_width: int = 8
) -> Image.Image:
    """Create a collage showing input images, all candidates, and highlighting the selected one.
    
    Layout:
    - Top row: Input images (if any) with "INPUT" labels
    - Below: Candidate images in a grid with numbered labels
    - Selected image has a green border, others have gray borders
    - Prompt text at the bottom
    """
    from PIL import ImageFont
    
    # Calculate grid dimensions
    num_inputs = len(input_images)
    num_candidates = len(candidate_images)
    
    # Determine grid layout for candidates (try to make it roughly square)
    cols = min(num_candidates, 4)  # Max 4 columns
    rows = (num_candidates + cols - 1) // cols
    
    # Calculate collage dimensions
    cell_with_border = cell_size + 2 * border_width
    
    # Width: max of input row and candidate grid
    input_row_width = num_inputs * cell_with_border if num_inputs > 0 else 0
    candidate_grid_width = cols * cell_with_border
    collage_width = max(input_row_width, candidate_grid_width, 600)  # Min width for text
    
    # Height: input row + candidate rows + space for labels and prompt
    label_height = 40
    prompt_height = 80
    input_section_height = (cell_with_border + label_height) if num_inputs > 0 else 0
    candidate_section_height = rows * cell_with_border + label_height
    collage_height = input_section_height + candidate_section_height + prompt_height + 20
    
    # Create the collage canvas
    collage = Image.new('RGB', (collage_width, collage_height), (255, 255, 255))
    draw = ImageDraw.Draw(collage)
    
    # Try to load a font, fall back to default if not available
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except:
        font = ImageFont.load_default()
        small_font = font
    
    y_offset = 10
    
    # Draw input images section
    if num_inputs > 0:
        draw.text((10, y_offset), "INPUT IMAGES:", fill=(0, 0, 0), font=font)
        y_offset += label_height
        
        x_start = (collage_width - num_inputs * cell_with_border) // 2
        for i, img in enumerate(input_images):
            x = x_start + i * cell_with_border
            # Draw gray border for input
            draw.rectangle(
                [x, y_offset, x + cell_with_border, y_offset + cell_with_border],
                fill=(128, 128, 128)
            )
            # Resize and paste image
            resized = img.copy()
            resized.thumbnail((cell_size, cell_size), Image.Resampling.LANCZOS)
            paste_x = x + border_width + (cell_size - resized.width) // 2
            paste_y = y_offset + border_width + (cell_size - resized.height) // 2
            collage.paste(resized, (paste_x, paste_y))
        
        y_offset += cell_with_border + 10
    
    # Draw candidate images section
    draw.text((10, y_offset), "CANDIDATES (selected in green):", fill=(0, 0, 0), font=font)
    y_offset += label_height
    
    x_start = (collage_width - cols * cell_with_border) // 2
    for i, img in enumerate(candidate_images):
        row = i // cols
        col = i % cols
        x = x_start + col * cell_with_border
        y = y_offset + row * cell_with_border
        
        # Draw border - green for selected, gray for others
        border_color = (0, 200, 0) if i == selected_index else (200, 200, 200)
        draw.rectangle(
            [x, y, x + cell_with_border, y + cell_with_border],
            fill=border_color
        )
        
        # Resize and paste image
        resized = img.copy()
        resized.thumbnail((cell_size, cell_size), Image.Resampling.LANCZOS)
        paste_x = x + border_width + (cell_size - resized.width) // 2
        paste_y = y + border_width + (cell_size - resized.height) // 2
        collage.paste(resized, (paste_x, paste_y))
        
        # Draw candidate number
        label = f"#{i + 1}"
        if i == selected_index:
            label += " ✓"
        draw.text((x + 5, y + 5), label, fill=(255, 255, 255), font=font)
    
    y_offset += rows * cell_with_border + 10
    
    # Draw prompt at the bottom
    prompt_display = prompt if len(prompt) < 100 else prompt[:97] + "..."
    draw.text((10, y_offset), f"Prompt: {prompt_display}", fill=(80, 80, 80), font=small_font)
    
    return collage


def generate_image_with_selection(
    prompt: str,
    images=None,
    aspect_ratio=None,
    num_candidates: int = 10,
    selection_model: Optional[str] = None
):
    """Generate multiple images using Google Gemini API and automatically select the best one that aligns with the prompt.
    This tool generates several candidate images in parallel, then uses a vision-language model to evaluate and select
    the image that best matches the original prompt and input images.

    Args:
        prompt (str): The text prompt describing the image to generate or the modification to make.
        images (PIL.Image.Image or List[PIL.Image.Image], optional): An optional single image or list of images 
            to use as a base or reference for generation.
        aspect_ratio (str, optional): The aspect ratio for the generated image (e.g., "16:9", "1:1", "4:3").
            If provided, it will be used regardless of whether images are provided.
        num_candidates (int, optional): Number of candidate images to generate in parallel. Defaults to 10.
        selection_model (str, optional): The Gemini model to use for selecting the best image.
            If not provided, uses VISUAL_SKETCHPAD_MODEL_NAME from environment, then
            config.MODEL_NAME. If the resolved main model is GPT, selection uses
            "gemini-3.1-pro-preview". Otherwise it falls back to "gemini-3-pro-preview".

    Returns:
        best_image (PIL.Image.Image): The generated image that best aligns with the prompt.
        
    Example:
        # Generate and select the best image from a text prompt
        best_img = generate_image_with_selection("A futuristic city skyline at sunset with flying cars")
        display(best_img)
        
        # Generate based on an existing image with automatic selection
        input_img = Image.open("sample_img.jpg")
        best_img = generate_image_with_selection("Make this image look like a watercolor painting", images=input_img, num_candidates=4)
        display(best_img)
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise ImportError("google-genai package is required. Install it with: pip install --upgrade google-genai")
    
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in config.py or environment variables")

    # Default selection model follows the run-time model override from run_task.py.
    # Priority: explicit arg > env override > config.MODEL_NAME > hardcoded fallback.
    # If the resolved main MLLM is GPT, force Gemini for image selection.
    if selection_model is None:
        selection_model = "gemini-3.1-pro-preview"
    
    # Initialize the GenAI client (needed for selection later)
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    # Collect all input images - handle both single image and list of images
    input_images = []
    if images is not None:
        if isinstance(images, Image.Image):
            input_images = [images]
        elif isinstance(images, list):
            input_images = images
        else:
            raise TypeError("images parameter must be a PIL.Image.Image or a list of PIL.Image.Image objects")
    
    # Generate candidates in parallel using the generate_image function
    candidate_images = []
    errors = []
    
    def generate_single_candidate(candidate_idx):
        """Wrapper to call generate_image for a single candidate."""
        try:
            img = generate_image(prompt=prompt, images=images, aspect_ratio=aspect_ratio)
            return (candidate_idx, img, None)
        except Exception as e:
            return (candidate_idx, None, str(e))
    
    with ThreadPoolExecutor(max_workers=num_candidates) as executor:
        futures = [executor.submit(generate_single_candidate, i) for i in range(num_candidates)]
        
        for future in as_completed(futures):
            idx, img, error = future.result()
            if img is not None:
                candidate_images.append((idx, img))
            else:
                errors.append((idx, error))
    
    # Sort by original index to maintain consistent ordering
    candidate_images.sort(key=lambda x: x[0])
    candidate_images = [img for _, img in candidate_images]
    
    if len(candidate_images) < num_candidates:
        error_summary = "; ".join([f"Candidate {idx+1}: {err}" for idx, err in errors])
        raise APIFailureError(
            f"generate_image_with_selection: Only {len(candidate_images)}/{num_candidates} candidates were generated successfully. "
            f"Failed candidates: {error_summary}"
        )
    
    # Use Gemini to select the best image
    # Prepare the selection prompt with all candidate images
    selection_parts = []
    
    # Add the original prompt context
    selection_prompt = f"""You are an image quality evaluator. Given the following generation prompt and candidate images, 
select the image that BEST aligns with the prompt. Pay attention to the different requirements of the prompt and see whether the image meets the requirements.
When evaluating blueprints or 3d views of scenes, prioritize the accuracy of the layout, the orientation of various objects, etc. Factors like professionalism, labels, style, colors, and other minor details are not important. The placement of objects is very important. Especially pay attention to the objects mentioned in the prompt, their layout is crucial.

Original generation prompt: "{prompt}"

"""
    
    # If there were input images, mention them
    if len(input_images) > 0:
        selection_prompt += f"The generation was based on {len(input_images)} input image(s) shown first.\n\n"
        # Add original input images for context
        for i, img in enumerate(input_images):
            selection_prompt += f"[Input Image {i+1}]\n"
            buffer = BytesIO()
            img.save(buffer, format='JPEG')
            image_bytes = buffer.getvalue()
            image_data = base64.b64encode(image_bytes).decode("utf-8")
            selection_parts.append(types.Part(text=f"Input Image {i+1}:"))
            selection_parts.append(types.Part(inline_data=types.Blob(
                mime_type="image/jpeg",
                data=image_data
            )))
    
    selection_prompt += f"\nBelow are {len(candidate_images)} candidate generated images. "
    selection_prompt += "Evaluate each one and select the BEST one.\n\n"
    
    selection_parts.insert(0, types.Part(text=selection_prompt))
    
    # Add all candidate images
    for i, candidate_img in enumerate(candidate_images):
        selection_parts.append(types.Part(text=f"\nCandidate Image {i+1}:"))
        buffer = BytesIO()
        candidate_img.save(buffer, format='JPEG')
        image_bytes = buffer.getvalue()
        image_data = base64.b64encode(image_bytes).decode("utf-8")
        selection_parts.append(types.Part(inline_data=types.Blob(
            mime_type="image/jpeg",
            data=image_data
        )))
    
    # Add final instruction
    selection_parts.append(types.Part(text=f"""

Please analyze each candidate image and select the best one (1-{len(candidate_images)}).

For each candidate, briefly evaluate:
1. How well the image matches the prompt requirements
2. Visual quality, coherence, and lack of artifacts
3. If input images were provided, how well the output preserves/transforms relevant elements

Provide your reasoning for each candidate, then state your final selection.

End your response with a line in this exact format:
SELECTED: <number>

For example, if candidate 3 is best, end with:
SELECTED: 3"""))
    
    # Call Gemini to select the best image
    selected_index = 0  # Default to first image
    selection_reasoning = ""  # Store the full reasoning from the selection model
    try:
        selection_response = client.models.generate_content(
            model=selection_model,
            contents=[types.Content(parts=selection_parts)],
            config=types.GenerateContentConfig()
        )
        
        # Parse the response to get the selected image index
        response_text = selection_response.text.strip()
        selection_reasoning = response_text  # Save the full reasoning
        
        # Extract the number from "SELECTED: X" format
        selected_match = re.search(r'SELECTED:\s*(\d+)', response_text, re.IGNORECASE)
        if selected_match:
            parsed_index = int(selected_match.group(1)) - 1  # Convert to 0-indexed
            if 0 <= parsed_index < len(candidate_images):
                selected_index = parsed_index
            else:
                selection_reasoning += f"\n\n[NOTE: Parsed index {parsed_index + 1} was out of range, defaulted to candidate 1]"
        else:
            # Fallback: try to find any number at the end of the response
            numbers = re.findall(r'\d+', response_text)
            if numbers:
                parsed_index = int(numbers[-1]) - 1  # Use last number as fallback
                if 0 <= parsed_index < len(candidate_images):
                    selected_index = parsed_index
                    selection_reasoning += f"\n\n[NOTE: Used fallback parsing, found number {parsed_index + 1}]"
                else:
                    selection_reasoning += "\n\n[NOTE: Could not parse valid selection number, defaulted to candidate 1]"
            else:
                selection_reasoning += "\n\n[NOTE: Could not parse selection number, defaulted to candidate 1]"
        
    except Exception as e:
        raise APIFailureError(
            f"generate_image_with_selection: Selector LLM call failed: {str(e)}"
        ) from e
    
    # Create and save the collage and reasoning
    global _current_task_output_dir
    if _current_task_output_dir:
        timestamp = int(time.time() * 1000)
        base_filename = f"selection_collage_{timestamp}"
        
        # Save the collage
        try:
            collage = _create_selection_collage(
                input_images=input_images,
                candidate_images=candidate_images,
                selected_index=selected_index,
                prompt=prompt
            )
            collage_path = os.path.join(_current_task_output_dir, f"{base_filename}.png")
            collage.save(collage_path)
        except Exception as e:
            pass  # Silently ignore collage save failures
        
        # Save the selection reasoning to a matching txt file
        try:
            reasoning_path = os.path.join(_current_task_output_dir, f"{base_filename}.txt")
            reasoning_content = f"""Selection Reasoning
====================

Prompt: {prompt}

Number of candidates: {len(candidate_images)}
Selected candidate: {selected_index + 1}
Selection model: {selection_model}

Model Response:
---------------
{selection_reasoning}
"""
            with open(reasoning_path, 'w') as f:
                f.write(reasoning_content)
        except Exception as e:
            pass  # Silently ignore reasoning save failures
    else:
        pass  # _current_task_output_dir not set, skip collage/reasoning save
    
    return candidate_images[selected_index]


def pad_image(image: Image.Image, aspect_ratio: str):
    """Pad an image with white background and center it to achieve a specific aspect ratio.
    The original image is preserved at its original size and centered on a white canvas.

    Args:
        image (PIL.Image.Image): The input image to pad.
        aspect_ratio (str): The target aspect ratio as a string (e.g., "16:9", "1:1", "4:3").

    Returns:
        padded_image (PIL.Image.Image): The padded image with the specified aspect ratio.
        
    Example:
        image = Image.open("sample_img.jpg")
        # Pad image to 16:9 aspect ratio
        padded_img = pad_image(image, "16:9")
        display(padded_img)
        
        # Pad image to square (1:1) aspect ratio
        square_img = pad_image(image, "1:1")
        display(square_img)
    """
    # Parse aspect ratio string (e.g., "16:9" -> (16, 9))
    try:
        width_ratio, height_ratio = map(float, aspect_ratio.split(':'))
        target_aspect = width_ratio / height_ratio
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"Invalid aspect ratio format: {aspect_ratio}. Expected format: 'width:height' (e.g., '16:9')")
    
    # Get current image dimensions
    img_width, img_height = image.size
    current_aspect = img_width / img_height
    
    # Calculate target dimensions
    if target_aspect > current_aspect:
        # Need to pad width (target is wider)
        target_height = img_height
        target_width = int(img_height * target_aspect)
    else:
        # Need to pad height (target is taller) or equal
        target_width = img_width
        target_height = int(img_width / target_aspect)
    
    # Create a white background canvas
    canvas = Image.new('RGB', (target_width, target_height), (255, 255, 255))
    
    # Calculate position to center the original image
    x_offset = (target_width - img_width) // 2
    y_offset = (target_height - img_height) // 2
    
    # Paste the original image centered on the canvas
    canvas.paste(image, (x_offset, y_offset))
    
    return canvas


def first_last_frame_to_video(
    first_frame: Image.Image,
    last_frame: Image.Image,
    prompt: str = "The camera is moving smoothly from the first frame to the last frame.",
    negative_prompt: str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走,过曝，",
    duration_seconds: float = 2.1,
    steps: int = 8,
    guidance_scale: float = 5.0,
    guidance_scale_2: float = 1.0,
    seed: int = 42,
    randomize_seed: bool = False,
    return_num_frames: Optional[int] = 8
):
    """Generate video frames by interpolating between a first frame and a last frame using the Wan 2.2 video generation model.
    This tool takes two images (first and last frames) and generates intermediate frames to create a smooth video transition.
    The generated frames can be used for video analysis, motion understanding, or temporal reasoning tasks.

    Args:
        first_frame (PIL.Image.Image): The first frame of the video (start image).
        last_frame (PIL.Image.Image): The last frame of the video (end image).
        prompt (str, optional): Text prompt describing the transition between the two frames. Defaults to "".
        negative_prompt (str, optional): Negative prompt to guide what should not appear in the video. Defaults to a predefined Chinese negative prompt.
        duration_seconds (float, optional): Duration of the video in seconds. Defaults to 2.1.
        steps (int, optional): Number of inference steps. Defaults to 8.
        guidance_scale (float, optional): Guidance scale for high noise. Defaults to 5.0.
        guidance_scale_2 (float, optional): Guidance scale for low noise. Defaults to 1.0.
        seed (int, optional): Random seed for reproducibility. Defaults to 42.
        randomize_seed (bool, optional): Whether to randomize the seed. Defaults to False.
        return_num_frames (int, optional): Number of frames to return, sampled uniformly from all frames. If None, returns all frames. Defaults to 8.

    Returns:
        frames (List[PIL.Image.Image]): A list of PIL Image objects representing the video frames in sequence.
        
    Example:
        first_frame = Image.open("start.jpg")
        last_frame = Image.open("end.jpg")
        frames = first_last_frame_to_video(first_frame, last_frame, prompt="a smooth transition")
        for i, frame in enumerate(frames):
            print(f"Frame {i}: {frame.size}")
            display(frame)
    """
    # Lazy import and client creation - only when function is called
    # This ensures the codebase works even if the server is not running
    try:
        wan_client = Client(WAN_FLF2V_SERVER_ADDRESS)
    except Exception as e:
        raise APIFailureError(
            f"first_last_frame_to_video: Failed to connect to video generation server at {WAN_FLF2V_SERVER_ADDRESS}. "
            f"Please ensure the server is running. Error: {str(e)}"
        )
    
    # Save images to temporary files for the API call
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_first:
        first_frame.save(tmp_first.name)
        tmp_first_path = tmp_first.name
    
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_last:
        last_frame.save(tmp_last.name)
        tmp_last_path = tmp_last.name
    
    try:
        # Call the Gradio API
        # The API expects: start_image, end_image, prompt, negative_prompt, duration_seconds, 
        # steps, guidance_scale, guidance_scale_2, seed, randomize_seed, output_path
        # Try different possible API names
        api_names_to_try = ["/generate_video", "generate_video"]
        result = None
        last_error = None
        
        for api_name in api_names_to_try:
            try:
                result = wan_client.predict(
                    file(tmp_first_path),  # start_image
                    file(tmp_last_path),   # end_image
                    prompt,                # prompt
                    negative_prompt,       # negative_prompt
                    duration_seconds,      # duration_seconds
                    steps,                 # steps
                    guidance_scale,        # guidance_scale
                    guidance_scale_2,      # guidance_scale_2
                    seed,                  # seed
                    randomize_seed,        # randomize_seed
                    None,                  # output_path (None = use temp file)
                    api_name=api_name
                )
                break  # Success, exit the loop
            except Exception as e:
                last_error = e
                continue
        
        if result is None:
            raise APIFailureError(
                f"first_last_frame_to_video: Failed to call video generation API. Tried API names: {api_names_to_try}. "
                f"Last error: {str(last_error)}"
            )
        
        # The result is a tuple: (video_path, seed)
        video_path = result[0]
        video_is_temp = False
        
        # Gradio Client may return a file path that needs to be downloaded
        # If it's a URL or remote path, download it first
        if isinstance(video_path, str) and (video_path.startswith('http://') or video_path.startswith('https://')):
            # Download the video file
            import urllib.request
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_video:
                urllib.request.urlretrieve(video_path, tmp_video.name)
                video_path = tmp_video.name
                video_is_temp = True
        
        # Extract frames from the video using OpenCV
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_path}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB (OpenCV uses BGR, PIL uses RGB)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert numpy array to PIL Image
            pil_frame = Image.fromarray(frame_rgb)
            frames.append(pil_frame)
        
        cap.release()
        
        # Clean up temporary video file if it was created/downloaded
        if video_is_temp or (os.path.exists(video_path) and os.path.dirname(video_path) == tempfile.gettempdir()):
            try:
                os.remove(video_path)
            except:
                pass  # Ignore cleanup errors
        
        if len(frames) == 0:
            raise ValueError("No frames were extracted from the generated video")
        
        # Sample frames uniformly if return_num_frames is specified
        if return_num_frames is not None:
            if return_num_frames <= 0:
                raise ValueError(f"return_num_frames must be a positive integer, got {return_num_frames}")
            
            num_frames = len(frames)
            if return_num_frames >= num_frames:
                # Return all frames if requested number is greater than or equal to total
                return frames
            else:
                # Sample uniformly using numpy linspace to get evenly spaced indices
                indices = np.linspace(0, num_frames - 1, return_num_frames, dtype=int)
                # Ensure first and last frames are always included
                indices[0] = 0
                indices[-1] = num_frames - 1
                # Remove duplicates while preserving order
                seen = set()
                sampled_frames = []
                for idx in indices:
                    if idx not in seen:
                        seen.add(idx)
                        sampled_frames.append(frames[idx])
                return sampled_frames
        
        return frames
        
    except Exception as e:
        # Re-raise APIFailureError as-is
        if isinstance(e, APIFailureError):
            raise
        # Wrap other errors with context as APIFailureError
        raise APIFailureError(
            f"first_last_frame_to_video: Error during video generation: {str(e)}. "
            f"Please ensure the video generation server is running at {WAN_FLF2V_SERVER_ADDRESS}"
        ) from e
    finally:
        # Clean up temporary image files
        try:
            os.remove(tmp_first_path)
            os.remove(tmp_last_path)
        except:
            pass  # Ignore cleanup errors


# Sora API configuration
SORA_API_URL = "https://api.openai.com/v1/videos"
SORA_MODEL_NAME = "sora-2"
SORA_SUPPORTED_SIZES = [(1280, 720), (720, 1280)]
SORA_SUPPORTED_DURATIONS = [4, 8, 12]


def generate_video(image, prompt: str, num_return_frames: int = 8, duration: int = 4):
    """Generate a video from an image using OpenAI's Sora API and return sampled frames.
    
    This tool uses the Sora-2 model to generate a video based on the input image and a text prompt.
    The video is then sampled to return a specified number of frames uniformly distributed across the video.
    This is useful for predicting future states, simulating physics, or visualizing motion.

    Args:
        image (PIL.Image.Image): The input image to use as the starting frame for video generation.
        prompt (str): A text description of what should happen in the video.
        num_return_frames (int, optional): Number of frames to return, uniformly sampled from the video. Defaults to 8.
        duration (int, optional): Duration of the generated video in seconds. Supported values: 4, 8, 12. Defaults to 4.

    Returns:
        frames (List[PIL.Image.Image]): A list of PIL Images uniformly sampled from the generated video.
        
    Example:
        image = Image.open("ball_on_slope.jpg")
        frames = generate_video(image, "The ball rolls down the slope following physics", num_return_frames=8)
        for i, frame in enumerate(frames):
            print(f"Frame {i}:")
            display(frame)
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Please set the OPENAI_API_KEY environment variable.")
    
    # Validate duration
    if duration not in SORA_SUPPORTED_DURATIONS:
        duration = min(SORA_SUPPORTED_DURATIONS, key=lambda x: abs(x - duration))
    
    # Get optimal size based on image aspect ratio
    size = _get_optimal_video_size(image)
    
    # Resize image to match target size
    image_bytes, mime_type = _resize_image_for_video(image, size)
    
    headers = {
        "Authorization": f"Bearer {api_key}",
    }
    
    # Step 1: Initiate video generation
    files = {
        'input_reference': ('input_image.png', image_bytes, mime_type),
    }
    data = {
        'prompt': prompt,
        'model': SORA_MODEL_NAME,
        'seconds': str(duration),
        'size': size,
    }
    
    response = requests.post(SORA_API_URL, headers=headers, data=data, files=files)
    
    if response.status_code not in [200, 202]:
        raise APIFailureError(f"generate_video: Failed to start video generation: {response.status_code} - {response.text}")
    
    video_id = response.json().get("id")
    
    # Step 2: Poll for completion
    status_url = f"{SORA_API_URL}/{video_id}"
    while True:
        status_response = requests.get(status_url, headers=headers)
        
        if status_response.status_code != 200:
            raise APIFailureError(f"generate_video: Failed to check video status: {status_response.status_code}")
        
        status_data = status_response.json()
        status = status_data.get("status")
        
        if status in ["succeeded", "completed"]:
            break
        elif status == "failed":
            error_msg = status_data.get("error", "Unknown error")
            raise APIFailureError(f"generate_video: Video generation failed: {error_msg}")
        else:
            time.sleep(5)
    
    # Step 3: Download the video
    content_url = f"{SORA_API_URL}/{video_id}/content"
    video_response = requests.get(content_url, headers=headers, stream=True)
    
    if video_response.status_code != 200:
        raise APIFailureError(f"generate_video: Failed to download video: {video_response.status_code}")
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_video:
        for chunk in video_response.iter_content(chunk_size=8192):
            if chunk:
                tmp_video.write(chunk)
        tmp_video_path = tmp_video.name
    
    # Step 4: Extract frames from the video
    try:
        frames = _extract_frames_from_video(tmp_video_path, num_return_frames)
    finally:
        # Clean up temporary video file
        os.unlink(tmp_video_path)
    
    return frames
