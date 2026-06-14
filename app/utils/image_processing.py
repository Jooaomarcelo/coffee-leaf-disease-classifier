import numpy as np
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

def pad_image_to_square(image: Image.Image, fill_color=(0, 0, 0)) -> Image.Image:
    """
    Pads a PIL Image to a square shape, preserving aspect ratio.
    """
    width, height = image.size
    if width == height:
        return image
    
    max_dim = max(width, height)
    new_img = Image.new(image.mode, (max_dim, max_dim), fill_color)
    
    # Calculate offset to center the original image
    left = (max_dim - width) // 2
    top = (max_dim - height) // 2
    
    new_img.paste(image, (left, top))
    return new_img

def resize_image(image: Image.Image, target_size=(224, 224)) -> Image.Image:
    """
    Resizes a PIL Image using high-quality Lanczos interpolation.
    """
    return image.resize(target_size, Image.Resampling.LANCZOS)

def preprocess_image_for_resnet(image: Image.Image) -> np.ndarray:
    """
    Converts a PIL Image (RGB) to a numpy array, expands dimensions, 
    and applies standard Keras ResNet50 preprocessing (BGR conversion and centering).
    """
    # Ensure image is in RGB mode
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    img_array = np.array(image, dtype=np.float32)
    # Expand dims to (1, H, W, C)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Keras preprocess_input handles RGB-to-BGR conversion and channel-wise subtraction
    preprocessed = preprocess_input(img_array)
    return preprocessed
