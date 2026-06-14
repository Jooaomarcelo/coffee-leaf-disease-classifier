import cv2
import numpy as np
from PIL import Image

def segment_opencv(pil_image: Image.Image) -> Image.Image:
    """
    Segments the leaf using OpenCV GrabCut algorithm (foreground extraction)
    initialized with a central bounding box, falling back to HSV color thresholding if GrabCut fails.
    """
    # Convert PIL Image to OpenCV BGR
    img_np = np.array(pil_image)
    if pil_image.mode != "RGB":
        if pil_image.mode == "RGBA":
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2RGB)
        else:
            pil_image = pil_image.convert("RGB")
            img_np = np.array(pil_image)
            
    cv_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    h, w = cv_img.shape[:2]
    
    try:
        # 1. GrabCut Initialization
        mask = np.zeros(cv_img.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        # Center bounding box with a 5% margin to exclude backgrounds at the borders
        margin = int(min(h, w) * 0.05)
        rect = (margin, margin, w - 2 * margin, h - 2 * margin)
        
        # Run GrabCut for 5 iterations
        cv2.grabCut(cv_img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
        
        # Post-process mask: 0 and 2 are background, 1 and 3 are foreground
        clean_mask = np.where((mask == cv2.GC_BGD) | (mask == cv2.GC_PR_BGD), 0, 255).astype('uint8')
        
        # Apply small morphology to clean up noise edges
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours and take the largest one to isolate the main leaf
        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            final_mask = np.zeros_like(clean_mask)
            cv2.drawContours(final_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
        else:
            final_mask = clean_mask
            
    except Exception as e:
        print(f"Warning: GrabCut failed ({str(e)}). Falling back to HSV segmentation.")
        # FALLBACK: Traditional HSV color thresholding
        hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
        
        # Green and yellow tones
        lower_green_yellow = np.array([10, 20, 20])
        upper_green_yellow = np.array([95, 255, 255])
        
        # Red/Brown tones
        lower_red1 = np.array([0, 20, 20])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 20, 20])
        upper_red2 = np.array([180, 255, 255])
        
        mask1 = cv2.inRange(hsv, lower_green_yellow, upper_green_yellow)
        mask2 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask3 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask_hsv = mask1 | mask2 | mask3
        
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_OPEN, kernel_open)
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_CLOSE, kernel_close)
        
        contours, _ = cv2.findContours(mask_hsv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return pil_image.convert("RGB")
            
        largest_contour = max(contours, key=cv2.contourArea)
        final_mask = np.zeros_like(mask_hsv)
        cv2.drawContours(final_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    
    # Isolate leaf (bitwise AND with mask)
    result = cv2.bitwise_and(cv_img, cv_img, mask=final_mask)
    
    # Crop to the bounding box of the final mask
    contours_final, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_final:
        largest_contour_final = max(contours_final, key=cv2.contourArea)
        x, y, w_c, h_c = cv2.boundingRect(largest_contour_final)
        if w_c > 0 and h_c > 0:
            cropped_result = result[y:y+h_c, x:x+w_c]
        else:
            cropped_result = result
    else:
        cropped_result = result
        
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
