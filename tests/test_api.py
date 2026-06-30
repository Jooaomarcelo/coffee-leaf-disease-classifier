import os
import time
import json
from fastapi.testclient import TestClient
from app.main import app

def test_prediction():
    # 1. Initialize TestClient.
    # Note: Using the context manager with TestClient(app) triggers the startup/lifespan events,
    # which loads our ResNet50 model and the Logistic Regression classifier.
    print("Initializing FastAPI TestClient (this will load ResNet50 and the classifier)...")
    start_time = time.time()
    
    with TestClient(app) as client:
        print(f"Server initialized and models loaded in {time.time() - start_time:.2f} seconds.")
        
        # 2. Pick a test image from the local dataset
        tests_dir = os.path.dirname(os.path.abspath(__file__))
        workspace_dir = os.path.dirname(os.path.dirname(tests_dir))
        test_img_path = os.path.normpath(os.path.join(workspace_dir, "test-leaves", "ferrugem-1.jpg"))
        if not os.path.exists(test_img_path):
            print(f"Error: Test image not found at {test_img_path}")
            return
            
        print(f"Using test image: {test_img_path}")
        
        # 3. Test OpenCV segmentation prediction
        print("\n--- Testing prediction with OPENCV segmentation ---")
        with open(test_img_path, "rb") as f:
            files = {"file": ("health-train-10.jpg", f, "image/jpeg")}
            
            t0 = time.time()
            response = client.post("/predict?method=opencv", files=files)
            latency = time.time() - t0
            
            print(f"Response status: {response.status_code}")
            print(f"Latency: {latency:.3f} seconds")
            if response.status_code == 200:
                print("Response JSON:")
                print(json.dumps(response.json(), indent=2, ensure_ascii=False))
            else:
                print(f"Error: {response.text}")
                
        # 4. Test Rembg segmentation prediction
        print("\n--- Testing prediction with REMBG (U^2-Net) segmentation ---")
        with open(test_img_path, "rb") as f:
            files = {"file": ("health-train-10.jpg", f, "image/jpeg")}
            
            t0 = time.time()
            response = client.post("/predict?method=rembg", files=files)
            latency = time.time() - t0
            
            print(f"Response status: {response.status_code}")
            print(f"Latency: {latency:.3f} seconds")
            if response.status_code == 200:
                print("Response JSON:")
                print(json.dumps(response.json(), indent=2, ensure_ascii=False))
            else:
                print(f"Error: {response.text}")
                
def test_decision_logic():
    # Test the decision logic with mock probabilities
    class DummyClassifier:
        def __init__(self, mock_probs):
            self.mock_probs = mock_probs
        def predict(self, x):
            return self.mock_probs

    from app.controllers.predict_controller import PredictController
    from unittest.mock import MagicMock
    import asyncio

    print("\n--- Testing decision-making logic unit cases ---")

    # Setup mocks
    mock_request = MagicMock()
    mock_request.app.state.classifier = DummyClassifier({
        "Saudável": 0.90,
        "Ferrugem": 0.05,
        "Bicho-mineiro": 0.03,
        "Phoma": 0.01,
        "Cercospora": 0.01
    })

    # Mock file and segment_leaf
    mock_file = MagicMock()
    mock_file.content_type = "image/jpeg"
    
    # Python 3.8+ compatible async read mock
    async def async_read():
        return b"fake image bytes"
    mock_file.read = async_read

    import PIL.Image
    import app.controllers.predict_controller
    # Save original functions to restore later
    orig_image_open = PIL.Image.open
    orig_segment_leaf = app.controllers.predict_controller.segment_leaf
    orig_pad = app.controllers.predict_controller.pad_image_to_square
    orig_resize = app.controllers.predict_controller.resize_image
    orig_preprocess = app.controllers.predict_controller.preprocess_image_for_resnet

    # Mock dependencies to isolate controller logic
    PIL.Image.open = lambda x: PIL.Image.new("RGB", (10, 10))
    app.controllers.predict_controller.segment_leaf = lambda img, method: img
    app.controllers.predict_controller.pad_image_to_square = lambda img: img
    app.controllers.predict_controller.resize_image = lambda img, sz: img
    app.controllers.predict_controller.preprocess_image_for_resnet = lambda img: None

    try:
        # Test Case 1: Healthy above 85%
        print("Case 1: P(Saudável) = 90% (Expected: High Confidence)")
        res = asyncio.run(PredictController.classify_leaf(mock_file, "opencv", mock_request))
        decision = res["decision"]
        print(f"Result: classification={decision['classification']}, confidence={decision['confidence_status']}")
        assert decision["classification"] == "Saudável"
        assert decision["confidence_status"] == "Alta Confiança"
        assert decision["alert_warning"] is None

        # Test Case 2: Healthy below 85% (e.g. 70%)
        print("Case 2: P(Saudável) = 70%, P(Ferrugem) = 20% (Expected: Warning Alert + Suspect)")
        mock_request.app.state.classifier.mock_probs = {
            "Saudável": 0.70,
            "Ferrugem": 0.20,
            "Bicho-mineiro": 0.05,
            "Phoma": 0.03,
            "Cercospora": 0.02
        }
        res = asyncio.run(PredictController.classify_leaf(mock_file, "opencv", mock_request))
        decision = res["decision"]
        print(f"Result: classification={decision['classification']}, confidence={decision['confidence_status']}")
        print(f"Alert: {decision['alert_warning']}")
        print(f"Suggestion: {decision['suggestion']}")
        assert decision["classification"] == "Saudável (Suspeita de Doença)"
        assert decision["confidence_status"] == "Baixa Confiança (Suspeita de Patologia)"
        assert "Ferrugem" in decision["suggestion"]
        assert "30.00%" in decision["alert_warning"]

        # Test Case 3: Disease argmax
        print("Case 3: P(Ferrugem) = 60%, P(Saudável) = 30% (Expected: Confirmed Disease)")
        mock_request.app.state.classifier.mock_probs = {
            "Ferrugem": 0.60,
            "Saudável": 0.30,
            "Bicho-mineiro": 0.05,
            "Phoma": 0.03,
            "Cercospora": 0.02
        }
        res = asyncio.run(PredictController.classify_leaf(mock_file, "opencv", mock_request))
        decision = res["decision"]
        print(f"Result: classification={decision['classification']}, confidence={decision['confidence_status']}")
        assert decision["classification"] == "Ferrugem"
        assert decision["confidence_status"] == "Confirmada"
        
        print("All decision logic unit tests passed successfully!")
    finally:
        # Restore original functions
        PIL.Image.open = orig_image_open
        app.controllers.predict_controller.segment_leaf = orig_segment_leaf
        app.controllers.predict_controller.pad_image_to_square = orig_pad
        app.controllers.predict_controller.resize_image = orig_resize
        app.controllers.predict_controller.preprocess_image_for_resnet = orig_preprocess

if __name__ == "__main__":
    test_prediction()
    test_decision_logic()
