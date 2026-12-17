from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import uuid

# Config
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Define your model class here (same as your working code)
class MultiTaskResNet(nn.Module):
    def __init__(self, num_labels, num_diseases):
        super().__init__()
        self.base = models.resnet18(weights=None)
        in_features = self.base.fc.in_features
        self.base.fc = nn.Identity()
        self.label_head = nn.Linear(in_features, num_labels)
        self.disease_head = nn.Linear(in_features, num_diseases)

    def forward(self, x):
        x = self.base(x)
        return self.label_head(x), self.disease_head(x)

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load your model weights here (make sure it works fine)
model = MultiTaskResNet(num_labels=3, num_diseases=5).to(DEVICE)
checkpoint = torch.load("model_epoch8.pth", map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Mappings
label_mapping = {0: "Normal", 1: "Abnormal", 2: "Abnormal"}  # Adjust labels if needed
disease_mapping = {
    0: "Brain_Tumor",
    1: "Chest_Xray",
    2: "Fracture",
    3: "Heart_ECG",
    4: "Heart_Echo"
}

@app.route('/')
def index():
    # Just pass the template filename (index.html)
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    image = Image.open(filepath).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output_label, output_disease = model(input_tensor)
        pred_label = torch.argmax(output_label, dim=1).item()
        pred_disease = torch.argmax(output_disease, dim=1).item()

    result_str = label_mapping.get(pred_label, "Unknown")
    disease_str = disease_mapping.get(pred_disease, "Unknown")

    return jsonify({
        'result': result_str,
        'disease': disease_str,
        'image_url': f'/static/uploads/{filename}'
    })

if __name__ == '__main__':
    app.run(debug=True)
