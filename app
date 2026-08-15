# ------------------------------
# FINAL app.py
# ------------------------------

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os



app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return render_template("index.html")

model = load_model("model.h5")
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("✅ Model loaded")

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400

    file = request.files["file"]
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # ------------------------------
    # IMAGE PROCESSING
    # ------------------------------
    img = load_img(filepath, target_size=(224,224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ------------------------------
    # PREDICTION
    # ------------------------------
    pred = float(model.predict(img_array)[0][0])
    print("RAW PREDICTION:", pred)

    # ------------------------------
    # LABEL FIX (VERY IMPORTANT)
    # ------------------------------
    # Assuming: {'fractured': 0, 'normal': 1}

    if pred < 0.5:
        label = "Fractured"
        confidence = (1 - pred)
    else:
        label = "Normal"
        confidence = pred

    # ------------------------------
    # RESPONSE
    # ------------------------------
    return jsonify({
        "prediction": label,
        "confidence": float(round(confidence * 100, 2))
    })


if __name__ == "__main__":
    app.run(debug=True)