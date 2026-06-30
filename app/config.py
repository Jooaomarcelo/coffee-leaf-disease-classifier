import os
from dotenv import load_dotenv

# Load .env file if it exists
load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Application Environment (development, production)
APP_ENV = os.getenv("APP_ENV", "production")

# Hosting Configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")

# Path to the clean extracted classifier
default_model_path = os.path.normpath(os.path.join(BASE_DIR, "models", "resnet50-logistic-regression.joblib"))
MODEL_PATH = os.getenv("MODEL_PATH", default_model_path)

# Default segmentation method ('opencv' or 'rembg')
DEFAULT_SEGMENTATION = os.getenv("DEFAULT_SEGMENTATION", "rembg")

