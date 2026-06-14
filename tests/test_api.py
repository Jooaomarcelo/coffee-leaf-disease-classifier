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
        test_img_path = r"c:\Users\JoaoM\Documentos\Faculdade\7º Semestre\Visão Computacional\Bases de Dados\cutleaves-preprocessed\train\health\health-train-10.jpg"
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
                
if __name__ == "__main__":
    test_prediction()
