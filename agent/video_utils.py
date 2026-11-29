from typing import List
import io
import cv2
from PIL import Image
import requests


def _get_optimal_video_size(image):
    """Determines the best video size based on the input image dimensions."""
    width, height = image.size
    aspect_ratio = width / height
    if aspect_ratio >= 1.0:
        return "1280x720"
    else:
        return "720x1280"


def _resize_image_for_video(image, target_size, padding_color=(0, 0, 0)):
    """Resizes the image to match the target video size exactly using padding."""
    target_width, target_height = map(int, target_size.split('x'))
    original_width, original_height = image.size
    
    if original_width == target_width and original_height == target_height:
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        buffer.seek(0)
        return buffer.getvalue(), "image/png"
    
    scale = min(target_width / original_width, target_height / original_height)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)
    
    img_resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    if img_resized.mode in ('RGBA', 'LA', 'P'):
        if img_resized.mode == 'P':
            img_resized = img_resized.convert('RGBA')
        temp_bg = Image.new('RGB', img_resized.size, (255, 255, 255))
        if img_resized.mode == 'RGBA':
            temp_bg.paste(img_resized, mask=img_resized.split()[-1])
        else:
            temp_bg.paste(img_resized)
        img_resized = temp_bg
    elif img_resized.mode != 'RGB':
        img_resized = img_resized.convert('RGB')
    
    final_img = Image.new('RGB', (target_width, target_height), padding_color)
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    final_img.paste(img_resized, (paste_x, paste_y))
    
    buffer = io.BytesIO()
    final_img.save(buffer, format='PNG')
    buffer.seek(0)
    
    return buffer.getvalue(), "image/png"


def _extract_frames_from_video(video_path: str, num_frames: int) -> List[Image.Image]:
    """Extract uniformly sampled frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        raise ValueError("Could not read frames from video")
    
    # Calculate frame indices to sample uniformly
    if num_frames >= total_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = [int(i * (total_frames - 1) / (num_frames - 1)) for i in range(num_frames)]
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            frames.append(pil_image)
    
    cap.release()
    return frames

