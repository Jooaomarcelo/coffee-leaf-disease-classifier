import os
import joblib
import numpy as np
from PIL import Image
from tensorflow.keras.applications.resnet50 import ResNet50
from app.utils.image_processing import pad_image_to_square, resize_image, preprocess_image_for_resnet

# Mapping internal dataset class names to user-friendly Portuguese labels
CLASS_MAPPING = {
    "1_health": "Saudável",
    "2_miner": "Bicho-mineiro",
    "3_rust": "Ferrugem",
    "4_phoma": "Phoma",
    "5_cercospora": "Cercospora"
}

class CoffeeLeafClassifier:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.feature_extractor = None
        self.classifier = None
        self.class_names = []
        self.friendly_names = []

    def load_models(self):
        """
        Loads the ResNet50 feature extractor and the Logistic Regression classifier.
        """
        print("Loading ResNet50 feature extractor (ImageNet)...")
        # Load ResNet50 without top classification layer, with Global Average Pooling (avg)
        # to get a 2048-dimensional vector.
        self.feature_extractor = ResNet50(
            weights="imagenet", 
            include_top=False, 
            pooling="avg"
        )
        
        print(f"Loading Logistic Regression classifier from {self.model_path}...")
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
            
        data = joblib.load(self.model_path)
        self.classifier = data["model"]
        self.class_names = data["class_names"]
        
        # Build friendly names list
        self.friendly_names = [CLASS_MAPPING.get(c, c) for c in self.class_names]
        print(f"Models loaded. Classes: {self.friendly_names}")

    def predict(self, preprocessed_image_np: np.ndarray) -> dict:
        """
        Extracts features from the image using ResNet50 and classifies them.
        Returns a dictionary of class probabilities sorted highest to lowest.
        """
        if self.feature_extractor is None or self.classifier is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")
            
        # 1. Feature Extraction: get 2048-dim embedding
        # Shape: (1, 2048)
        features = self.feature_extractor.predict(preprocessed_image_np, verbose=0)
        
        # 2. Logistic Regression prediction
        # Shape: (1, num_classes)
        probabilities = self.classifier.predict_proba(features)[0]
        
        # 3. Build response dict
        results = {
            self.friendly_names[i]: float(probabilities[i])
            for i in range(len(self.friendly_names))
        }
        
        # Sort results by probability (descending)
        sorted_results = dict(sorted(results.items(), key=lambda item: item[1], reverse=True))
        return sorted_results
