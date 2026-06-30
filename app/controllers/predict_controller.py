import io
from PIL import Image
from fastapi import UploadFile, HTTPException, Request
from app.services.segmenter import segment_leaf
from app.utils.image_processing import pad_image_to_square, resize_image, preprocess_image_for_resnet

class PredictController:
    @staticmethod
    async def classify_leaf(file: UploadFile, method: str, request: Request) -> dict:
        """
        Coordinates the leaf classification pipeline:
        1. Reads and validates the uploaded image.
        2. Applies leaf segmentation (OpenCV or Rembg).
        3. Pads and resizes the segmented leaf.
        4. Normalizes and extracts ResNet50 features + Logistic Regression prediction.
        """
        # Validate uploaded file type
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file is not an image.")
            
        # Read image bytes
        try:
            image_bytes = await file.read()
            image = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read image: {str(e)}")
            
        # Segment leaf / Remove background
        try:
            segmented_image = segment_leaf(image, method=method)
        except Exception as e:
            # If segmentation fails (e.g., due to missing package or malformed shape),
            # fallback to the original image rather than crashing.
            print(f"Warning: Segmentation with '{method}' failed ({str(e)}). Falling back to original image.")
            segmented_image = image
            
        # Preprocessing: pad to square (preserve aspect ratio) and resize to 224x224
        squared_image = pad_image_to_square(segmented_image)
        resized_image = resize_image(squared_image, (224, 224))
        
        # Model normalization (BGR conversion, ImageNet normalization)
        preprocessed_np = preprocess_image_for_resnet(resized_image)
        
        # Run inference using the application state classifier
        classifier = getattr(request.app.state, "classifier", None)
        if classifier is None:
            raise HTTPException(status_code=500, detail="Model classifier is not initialized.")
            
        try:
            probabilities = classifier.predict(preprocessed_np)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
            
        # Decision-making logic
        primary_class = list(probabilities.keys())[0]
        primary_probability = probabilities[primary_class]
        
        # Calculate total disease probability (all classes except "Saudável")
        disease_probabilities = {k: v for k, v in probabilities.items() if k != "Saudável"}
        total_disease_prob = sum(disease_probabilities.values())
        
        classification = primary_class
        confidence_status = "Alta Confiança"
        alert_warning = None
        suggestion = f"Folha identificada como {primary_class}."
        
        if primary_class == "Saudável":
            if primary_probability >= 0.85:
                confidence_status = "Alta Confiança"
                alert_warning = None
                suggestion = "Nenhuma ação necessária. A folha aparenta estar saudável."
            else:
                confidence_status = "Baixa Confiança (Suspeita de Patologia)"
                # Find the most likely disease from the remaining classes
                sorted_diseases = sorted(disease_probabilities.items(), key=lambda x: x[1], reverse=True)
                primary_suspected_disease = sorted_diseases[0][0]
                primary_suspected_prob = sorted_diseases[0][1]
                
                classification = "Saudável (Suspeita de Doença)"
                alert_warning = (
                    f"Atenção: Embora classificada como Saudável, há uma probabilidade cumulativa de "
                    f"{total_disease_prob * 100:.2f}% de presença de patologias."
                )
                suggestion = (
                    f"Recomenda-se monitorar de perto ou inspecionar manualmente a folha para "
                    f"a suspeita de {primary_suspected_disease} ({primary_suspected_prob * 100:.2f}% de probabilidade)."
                )
        else:
            confidence_status = "Confirmada"
            alert_warning = f"A folha foi identificada com a patologia {primary_class} com {primary_probability * 100:.2f}% de probabilidade."
            suggestion = f"Aplicação recomendada de tratamento ou manejo agrícola específico para controle de {primary_class}."
            
        decision = {
            "classification": classification,
            "confidence_status": confidence_status,
            "alert_warning": alert_warning,
            "suggestion": suggestion
        }
            
        return {
            "success": True,
            "segmentation_method_used": method,
            "probabilities": probabilities,
            "decision": decision
        }
