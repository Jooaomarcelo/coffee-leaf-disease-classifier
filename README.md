# Coffee Leaf Disease Classifier API

FastAPI backend that receives coffee leaf images, performs background removal, and classifies them into one of the following classes:
- Ferrugem (Rust)
- Bicho-mineiro (Leaf Miner)
- Phoma (Mancha de Phoma)
- Cercospora (Olho Pardo)
- Saudável (Healthy)

## Technologies
- Python 3.10+
- UV (Package Manager)
- FastAPI
- Keras / TensorFlow-CPU (ResNet50 feature extraction)
- Scikit-Learn (Logistic Regression classification)
- OpenCV / Rembg (Background removal & preprocessing)

## Configuration
The project is configured using environment variables. A template is provided in `.env.example`.
Copy it to `.env` to customize settings:
```bash
cp .env.example .env
```
Key variables:
- `APP_ENV`: environment ('development' for auto-reload, 'production' for optimal serving)
- `HOST`: host address to bind the server (default: `0.0.0.0`)
- `PORT`: port to listen on (default: `8000`)
- `DEFAULT_SEGMENTATION`: default background removal method (`rembg` or `opencv`)

## How to Run
1. Install dependencies:
   ```bash
   uv sync
   ```
2. Extract the trained model from the Orange `.pkcls` format:
   ```bash
   uv run python scripts/extract_model.py
   ```
3. Run the API:
   ```bash
   uv run python run.py
   ```
   Alternatively, you can run uvicorn directly:
   ```bash
   uv run uvicorn app.main:app --reload
   ```

