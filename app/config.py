import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path to the clean extracted classifier
MODEL_PATH = os.path.normpath(os.path.join(BASE_DIR, "models", "resnet50-logistic-regression.joblib"))

# Default segmentation method ('opencv' or 'rembg')
DEFAULT_SEGMENTATION = os.getenv("SEGMENTATION_METHOD", "opencv")
