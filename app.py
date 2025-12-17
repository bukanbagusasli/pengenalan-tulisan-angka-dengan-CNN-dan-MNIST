from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import numpy as np
import base64
import io
from PIL import Image

app = Flask(__name__)
CORS(app)  # <<< WAJIB

# ================= MODEL =================
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = CNN()
model.load_state_dict(torch.load("mnist_cnn.pth", map_location="cpu"))
model.eval()

# ================= API =================
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if data is None or "image" not in data:
        return jsonify({"error": "No image data"}), 400

    # === Decode ===
    image_data = base64.b64decode(data["image"].split(",")[1])
    image = Image.open(io.BytesIO(image_data)).convert("L")

    # === Invert & resize ===
    image = Image.eval(image, lambda x: 255 - x)
    image = image.resize((28, 28))

    # === Normalize ===
    image = np.array(image).astype(np.float32) / 255.0

    # Threshold
    image[image < 0.3] = 0
    image[image >= 0.3] = 1

    image = torch.tensor(image).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)[0].numpy()
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction]) * 100

    return jsonify({
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "probabilities": probs.tolist()
    })

if __name__ == "__main__":
    app.run(debug=True)
