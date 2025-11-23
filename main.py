import os
from fastapi import UploadFile, File, APIRouter, HTTPException, FastAPI
import io
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import uvicorn



class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

    )
    self.second= nn.Sequential(
        nn.Flatten(),
        nn.Linear(256 * 28 * 28, 512),
        nn.ReLU(),
        nn.Linear(512, 26),
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x


transform_data = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = torch.load('labels_image26_class.pth')
model = CheckImage().to(device)
model.load_state_dict(torch.load('model_image26_class.pth', map_location=device))
model.to(device)
model.eval()

image_app = FastAPI()

@image_app.post('/predict/')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code =400, detail='Файл кошулган жок')


        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {
            "class_id": pred,
            "class_name": vocab[pred]
        }



    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



if __name__ == '__main__':
    uvicorn.run(image_app, host='127.0.0.1', port=8009)