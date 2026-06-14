from fastapi import APIRouter, UploadFile, File, Query, Request
from app.controllers.predict_controller import PredictController
from app.config import DEFAULT_SEGMENTATION

router = APIRouter()

@router.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Image of the coffee leaf to classify"),
    method: str = Query(
        DEFAULT_SEGMENTATION,
        enum=["opencv", "rembg"],
        description="Background removal method to use: 'opencv' (lightweight) or 'rembg' (AI-based)"
    )
):
    """
    Classifies a coffee leaf image.
    Receives an image, applies background removal, preprocesses it to 224x224, 
    and returns sorted probabilities for all leaf health conditions.
    """
    return await PredictController.classify_leaf(file, method, request)
