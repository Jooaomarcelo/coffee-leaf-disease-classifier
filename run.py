import os
import uvicorn
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    log_level = os.getenv("LOG_LEVEL", "info")
    reload = os.getenv("APP_ENV", "production") == "development"
    
    print(f"Starting Coffee Leaf Classifier API on http://{host}:{port}")
    print(f"Environment: {os.getenv('APP_ENV', 'production')}")
    print(f"Auto-reload: {reload}")
    
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        log_level=log_level,
        reload=reload
    )
