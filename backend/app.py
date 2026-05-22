from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import cv2
import numpy as np
import os
from flask import render_template


from models.unet_resnet50 import UNetResNet50
from utils.gradcam import GradCAM

app = Flask(
    __name__,
    static_folder="static",
    static_url_path="/static",
    template_folder="../frontend/templates"
)

app.secret_key = "super-secret-key-change-this"

CORS(app)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = UNetResNet50().to(device)
model.load_state_dict(torch.load("models/fracture_model.pth", map_location=device))
model.eval()

gradcam = GradCAM(model)

def classify_severity(depth):
    if depth < 1.0:
        return "Hairline fracture"
    elif depth < 3.0:
        return "Moderate fracture"
    else:
        return "Severe fracture – consult doctor immediately"

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    img_path = "temp.png"
    file.save(img_path)

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (512, 512))

    # 🔹 Convert grayscale → 3-channel (CRITICAL FIX)
    img = np.stack([img, img, img], axis=-1)

    img_norm = img / 255.0

    tensor = (
        torch.tensor(img_norm)
        .permute(2, 0, 1)   # HWC → CHW
        .unsqueeze(0)       # batch dimension
        .float()
        .to(device)
    )

    with torch.no_grad():
        seg, cls, depth = model(tensor)
        pred = torch.argmax(cls, dim=1).item()
        confidence = torch.softmax(cls, dim=1)[0][pred].item()

    response = {}

    if pred == 0:
        response["fracture"] = False
        response["message"] = "No worries, you don’t have any fracture. Be safe and be happy 😊"
    else:
        cam = gradcam.generate(tensor, class_idx=1)

        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.6,heatmap, 0.4, 0)

        os.makedirs("static/outputs", exist_ok=True)
        import uuid

        filename = f"gradcam_{uuid.uuid4().hex}.png"
        cam_path = f"static/outputs/{filename}"

        cv2.imwrite(cam_path, overlay)

        depth_mm = float(depth.item())
        severity = classify_severity(depth_mm)

        response.update({
            "fracture": True,
            "severity": severity,
            "depth_mm": round(depth_mm, 2),
            "confidence": round(confidence, 3),
            "gradcam_image": f"/static/outputs/{filename}"
        })

    return jsonify(response)

@app.route("/")
def home():
    return render_template("home.html")

from flask import session, redirect

users = {}

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        users[request.form["email"]] = request.form["password"]
        return redirect("/login")
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        if users.get(request.form["email"]) == request.form["password"]:
            session["user"] = request.form["email"]
            return redirect("/dashboard")
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/login")
    return render_template("dashboard.html")

# @app.route("/logout")
# def logout():
#     if "user" not in session:
#         return redirect("/login")
#     return render_template("home.html")


if __name__ == "__main__":
    app.run(debug=True)
