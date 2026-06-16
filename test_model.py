import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# --- Step 1: Define same CNN as used in training ---
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# --- Step 2: Prepare image transforms ---
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# --- Step 3: Load trained model ---
classes = ["person1", "person2"]  # same as your folders
model = SimpleCNN(num_classes=len(classes))
model.load_state_dict(torch.load("masked_face_cnn.pth"))
model.eval()

# --- Step 4: Function to predict an image ---
def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0)  # add batch dimension
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        print(f"Predicted person: {classes[predicted.item()]}")
        return classes[predicted.item()]

# --- Step 5: Test on any image ---
# Example: try one of your masked images
image_path =r"C:\Users\likit\Downloads\DeepFake_Detection-main\OccludedFaceRecognition\augmented_samples\test\person1\img2.jpg"# change path if needed
if os.path.exists(image_path):
    predict_image(image_path)
else:
    print("❌ Image not found. Check the file path.")
