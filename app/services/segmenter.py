import cv2
import numpy as np
from PIL import Image

def segment_opencv(pil_image: Image.Image) -> Image.Image:
    """
    Segments the leaf using traditional OpenCV HSV color thresholding, 
    morphological operations, contour extraction, and bounding box cropping.
    """
    # Convert PIL Image to OpenCV BGR
    img_np = np.array(pil_image)
    if pil_image.mode != "RGB":
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2RGB)
    cv_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
    
    # Define broad color thresholds for coffee leaves
    # Green and yellow tones
    lower_green_yellow = np.array([10, 20, 20])
    upper_green_yellow = np.array([95, 255, 255])
    
    # Red/Brown tones (for lesions/spots and dry areas)
    lower_red1 = np.array([0, 20, 20])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 20, 20])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_green_yellow, upper_green_yellow)
    mask2 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask3 = cv2.inRange(hsv, lower_red2, upper_red2)
    
    # Combine masks
    mask = mask1 | mask2 | mask3
    
    # Morphological opening to remove small background noise
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    
    # Morphological closing to fill holes inside the leaf
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pil_image.convert("RGB")
        
    # Pick the largest contour (assumed to be the main leaf)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Create final clean mask for the largest contour
    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    
    # Bitwise AND to isolate the leaf
    result = cv2.bitwise_and(cv_img, cv_img, mask=clean_mask)
    
    # Crop to the bounding box of the leaf
    x, y, w, h = cv2.boundingRect(largest_contour)
    cropped_result = result[y:y+h, x:x+w]
    
    # Convert BGR back to PIL RGB
    cropped_rgb = cv2.cvtColor(cropped_result, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cropped_rgb)

def segment_rembg(pil_image: Image.Image) -> Image.Image:
    """
    Segments the leaf using the Rembg library (U^2-Net model),
    crops to the non-transparent bounding box, and pastes onto a black background.
    """
    try:
        from rembg import remove
    except ImportError:
        # Fallback if rembg is not installed
        print("Rembg library not found. Falling back to OpenCV segmentation.")
        return segment_opencv(pil_image)
        
    # Get alpha-removed image (RGBA)
    rgba = remove(pil_image)
    
    # Find bounding box of non-transparent pixels
    np_rgba = np.array(rgba)
    alpha = np_rgba[:, :, 3]
    non_zero = np.nonzero(alpha)
    
    if non_zero[0].size > 0:
        ymin, xmin = np.min(non_zero[0]), np.min(non_zero[1])
        ymax, xmax = np.max(non_zero[0]), np.max(non_zero[1])
        
        # Crop RGBA image
        cropped_rgba = rgba.crop((xmin, ymin, xmax + 1, ymax + 1))
        
        # Paste onto solid black background
        black_bg = Image.new("RGB", cropped_rgba.size, (0, 0, 0))
        black_bg.paste(cropped_rgba, (0, 0), cropped_rgba)
        return black_bg
    else:
        return pil_image.convert("RGB")

def segment_leaf(pil_image: Image.Image, method: str = "opencv") -> Image.Image:
    """
    Wrapper function to segment leaf using the chosen method ('opencv' or 'rembg').
    """
    if method.lower() == "rembg":
        return segment_rembg(pil_image)
    else:
        return segment_opencv(pil_image)
