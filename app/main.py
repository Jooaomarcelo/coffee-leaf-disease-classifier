from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.services.classifier import CoffeeLeafClassifier
from app.routers.predict_router import router as predict_router
from app.config import MODEL_PATH

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model and feature extractor during API startup
    print("Initializing application...")
    try:
        classifier = CoffeeLeafClassifier(model_path=MODEL_PATH)
        classifier.load_models()
        app.state.classifier = classifier
        print("Application startup complete. Classifier loaded.")
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load models during startup: {str(e)}")
        # We don't crash the server immediately, but state.classifier will remain None
        app.state.classifier = None
        
    yield
    
    # Shutdown logic
    print("Shutting down application...")

app = FastAPI(
    title="Coffee Leaf Disease Classifier API",
    description="Backend API to classify coffee leaf diseases using ResNet50 + Logistic Regression",
    version="1.0.0",
    lifespan=lifespan
)

# Register routes
app.include_router(predict_router)

@app.get("/")
async def root():
    """
    Health check endpoint returning API status.
    """
    return {
        "status": "online",
        "app_name": "Coffee Leaf Disease Classifier API",
        "documentation": "/docs"
    }
