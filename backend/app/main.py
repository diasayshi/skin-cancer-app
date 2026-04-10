from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from .model_utils import preprocess_image, run_prediction

app = FastAPI(title="Skin Cancer Detection API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], # Frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Skin Cancer Detection API"}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        image_bytes = await file.read()

        # Preprocess the image
        processed_image = preprocess_image(image_bytes)

        # Run prediction
        pred_class, confidence = run_prediction(processed_image)

        return {
            "class": pred_class,
            "confidence": confidence,
            "description": "This is an educational prediction. Consult a dermatologist for medical advice."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

if __name__ == "__main__":
    # Copy 'skin_model.h5' from /model to /backend before running this
    uvicorn.run(app, host="127.0.0.1", port=8000)