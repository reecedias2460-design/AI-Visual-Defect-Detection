import torch
import torchvision.models as models
import torch.nn as nn
from preprocess import get_test_transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("models/model.pth", map_location=device))
model = model.to(device)
model.eval()

classes = ["Defective", "Non-Defective"]

def predict_image(image: Image.Image):
    transform = get_test_transforms()
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)

    return classes[predicted.item()]
