# main.py
import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models.vision_transformer import vit_b_16, ViT_B_16_Weights
import io
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer
from fastapi.middleware.cors import CORSMiddleware
import firebase_admin
from firebase_admin import credentials, auth
import uvicorn

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# --- 1. CONFIGURATION ---
print("--- Loading DeepReveal V5 (ViT Stage 2) with XAI ---")
DEVICE = torch.device("cpu")
MODEL_PATH = 'deepfake_vit_stage2.pth'
if not os.path.exists(MODEL_PATH): raise FileNotFoundError(f"Model file not found at '{MODEL_PATH}'.")
idx_to_class = {0: 'real', 1: 'fake'}
class_to_idx = {v: k for k, v in idx_to_class.items()}

# --- 2. MODEL DEFINITION ---
class DeepFakeViT(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.rgb_vit = vit_b_16(weights=ViT_B_16_Weights.DEFAULT); self.rgb_vit.heads = nn.Identity()
        self.fft_vit = vit_b_16(weights=ViT_B_16_Weights.DEFAULT); self.fft_vit.heads = nn.Identity()
        self.classifier = nn.Sequential(nn.Linear(768 * 2, 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, num_classes))
    def forward(self, rgb, fft):
        rgb_feat = self.rgb_vit(rgb); fft_feat = self.fft_vit(fft)
        x = torch.cat([rgb_feat, fft_feat], dim=1); return self.classifier(x)

class ViTModelWrapper(nn.Module):
    def __init__(self, model):
        super(ViTModelWrapper, self).__init__(); self.model = model; self.fft_tensor = None
    def forward(self, rgb_tensor):
        return self.model(rgb_tensor, self.fft_tensor)

# --- 3. LOAD THE MODEL ---
print(f"Loading model from: {MODEL_PATH}")
model = DeepFakeViT().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("✅ ViT model loaded successfully.")

# --- 4. PREPROCESSING & PREDICTION ---
transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])
def generate_fft(image: Image.Image) -> Image.Image:
    img_cv = np.array(image); gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY); f = np.fft.fft2(gray); fshift = np.fft.fftshift(f); mag = 20 * np.log(np.abs(fshift) + 1); fft_img = Image.fromarray(cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)).convert('RGB'); return fft_img

# --- NEW: Reshape function for ViT CAM ---
def reshape_transform(tensor, height=14, width=14):
    # Remove the class token
    result = tensor[:, 1:, :]
    # Reshape to a grid
    result = result.reshape(tensor.size(0), height, width, tensor.size(2))
    # Permute to (batch, channels, height, width)
    result = result.permute(0, 3, 1, 2)
    return result

def get_prediction_and_cam(input_image: Image.Image):
    original_img_pil = input_image.convert('RGB')
    fft_img = generate_fft(original_img_pil)
    rgb_tensor = transform(original_img_pil).unsqueeze(0).to(DEVICE)
    fft_tensor = transform(fft_img).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        output = model(rgb_tensor, fft_tensor)
        probs = F.softmax(output, dim=1)[0]
    
    prediction_idx = probs.argmax().item()
    prediction_label = idx_to_class[prediction_idx].upper()
    confidences = {idx_to_class[i].upper(): f"{prob.item():.4f}" for i, prob in enumerate(probs)}
    
    final_image_str = ""
    img_for_overlay = np.array(original_img_pil.resize((224, 224))) / 255.0

    if prediction_label == 'FAKE':
        try:
            cam_model = ViTModelWrapper(model)
            cam_model.fft_tensor = fft_tensor
            target_layers = [model.rgb_vit.encoder.layers[-1].ln_1]
            targets = [ClassifierOutputTarget(class_to_idx['fake'])]
            
            # --- MODIFIED: Added reshape_transform ---
            with GradCAM(model=cam_model, target_layers=target_layers, reshape_transform=reshape_transform) as cam:
                grayscale_cam = cam(input_tensor=rgb_tensor, targets=targets)[0, :]
                cam_image = show_cam_on_image(img_for_overlay, grayscale_cam, use_rgb=True)

            result_pil = Image.fromarray(cam_image)
            buff = io.BytesIO()
            result_pil.save(buff, format="PNG")
            final_image_str = base64.b64encode(buff.getvalue()).decode("utf-8")
        except Exception as e:
            print(f"ERROR generating Grad-CAM: {e}")
            buff = io.BytesIO(); original_img_pil.resize((224,224)).save(buff, format="PNG"); final_image_str = base64.b64encode(buff.getvalue()).decode("utf-8")
    else:
        buff = io.BytesIO(); original_img_pil.resize((224,224)).save(buff, format="PNG"); final_image_str = base64.b64encode(buff.getvalue()).decode("utf-8")

    return prediction_label, confidences, f"data:image/png;base64,{final_image_str}"

# --- 5. FIREBASE & FASTAPI SETUP ---
# (This section remains exactly the same as before)
SERVICE_ACCOUNT_KEY_PATH = 'firebase-service-account.json'
if not os.path.exists(SERVICE_ACCOUNT_KEY_PATH): raise FileNotFoundError("Firebase service account key not found.")
cred = credentials.Certificate(SERVICE_ACCOUNT_KEY_PATH);
if not firebase_admin._apps: firebase_admin.initialize_app(cred)
app = FastAPI(title="DeepReveal API V5 (ViT)", version="5.1.0_XAI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
async def get_current_user(token: str = Depends(oauth2_scheme)):
    try: return auth.verify_id_token(token)
    except Exception: raise HTTPException(status_code=401, detail="Invalid credentials")

# --- 6. API ENDPOINT (Updated) ---
@app.post("/predict/")
async def predict_image(file: UploadFile = File(...), current_user: dict = Depends(get_current_user)):
    if not file.content_type.startswith("image/"): raise HTTPException(status_code=400, detail="File is not an image.")
    try:
        contents = await file.read()
        pil_image = Image.open(io.BytesIO(contents))
        prediction, confidence, result_image = get_prediction_and_cam(pil_image)
        return {"prediction": prediction, "confidence": confidence, "result_image": result_image}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

# --- 7. DEPLOYMENT ENTRY POINT ---
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000)