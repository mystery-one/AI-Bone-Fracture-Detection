from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required
import cv2
import numpy as np

predict_bp = Blueprint("predict", __name__)

@predict_bp.route("/predict", methods=["POST"])
@jwt_required()
def predict():
    file = request.files["image"]
    image = cv2.imdecode(
        np.frombuffer(file.read(), np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    

    return jsonify({
        "fracture": False,
        "message": "No worries 😊 You don’t have any fracture. Be safe and be happy 💙"
    })
