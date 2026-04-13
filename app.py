from flask import Flask, render_template, request
import os
import torch
import cv2
import pickle
from torchvision import transforms, models
import torch.nn as nn
import torch.nn.functional as F
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# =========================
# LOAD LABEL
# =========================
with open("class_names.pkl", "rb") as f:
    class_names = pickle.load(f)

# =========================
# LOAD MODEL
# =========================
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load("model.pth", map_location='cpu'))
model.eval()

# =========================
# TRANSFORM (HARUS SAMA!)
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((100,100)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =========================
# PREDICT + CONFIDENCE
# =========================
def predict_image(filepath):
    img = cv2.imread(filepath)

    if img is None:
        return "Gagal membaca gambar ❌"

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probs = F.softmax(outputs, dim=1)
        conf, predicted = torch.max(probs, 1)

    label = class_names[predicted.item()]
    label = label.replace("_", " ")  # biar rapi
    confidence = conf.item() * 100

    return f"{label} ({confidence:.2f}%)"

# =========================
# ROUTE
# =========================
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    filename = None

    if request.method == 'POST':
        file = request.files['file']

        if file and file.filename != '':
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            result = predict_image(filepath)

    return render_template('index.html', result=result, filename=filename)

# =========================
# RUN
# =========================
if __name__ == '__main__':
    app.run(debug=True)