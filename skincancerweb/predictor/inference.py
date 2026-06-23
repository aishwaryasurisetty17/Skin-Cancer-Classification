# import os
# import torch
# import torch.nn as nn
# from torchvision import models, transforms
# from PIL import Image

# CLASS_NAMES = [
#     "Melanocytic nevi",
#     "Melanoma",
#     "Benign keratosis-like lesions",
#     "Basal cell carcinoma",
#     "Actinic keratoses",
#     "Vascular lesions",
#     "Dermatofibroma"
# ]

# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         mean=[0.7630392, 0.5456477, 0.57004845],
#         std=[0.1409286, 0.15261266, 0.16997074]
#     )
# ])

# MODEL_PATH = os.path.join(
#     os.path.dirname(__file__),
#     "model",
#     "mobilenet_skin_cancer.pth"
# )

# model = models.mobilenet_v2(weights=None)
# num_ftrs = model.classifier[1].in_features
# model.classifier[1] = nn.Linear(num_ftrs, 7)

# model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
# model.eval()


# def predict(image_path):
#     image = Image.open(image_path).convert("RGB")
#     image = transform(image).unsqueeze(0)

#     with torch.no_grad():
#         output = model(image)
#         pred = torch.argmax(output, dim=1).item()

#     return CLASS_NAMES[pred]


import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Class names
CLASS_NAMES = [
    "Melanocytic nevi",
    "Melanoma",
    "Benign keratosis-like lesions",
    "Basal cell carcinoma",
    "Actinic keratoses",
    "Vascular lesions",
    "Dermatofibroma"
]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.7630392, 0.5456477, 0.57004845],
        std=[0.1409286, 0.15261266, 0.16997074]
    )
])

# Load model
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "model",
    "mobilenet_skin_cancer.pth"
)

model = models.mobilenet_v2(weights=None)

num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, 7)

model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()


def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)

        top_probs, top_indices = torch.topk(probabilities, 3)

    results = []

    for prob, idx in zip(top_probs[0], top_indices[0]):
        results.append({
            "class": CLASS_NAMES[idx.item()],
            "confidence": round(prob.item() * 100, 2)
        })

    return results