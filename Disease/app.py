from flask import Flask, request, jsonify, render_template
from tensorflow import keras
import numpy as np
from tensorflow.keras.preprocessing import image
import os
from collections import Counter

app = Flask(__name__)

# Load model once
model = keras.models.load_model("project_model.keras")
class_names = [
 'Pepper__bell___Bacterial_spot',
 'Pepper__bell___healthy',
 'Potato___Early_blight',
 'Potato___Late_blight',
 'Potato___healthy',
 'Tomato_Bacterial_spot',
 'Tomato_Early_blight',
 'Tomato_Late_blight',
 'Tomato_Leaf_Mold',
 'Tomato_Septoria_leaf_spot',
 'Tomato_Spider_mites_Two_spotted_spider_mite',
 'Tomato__Target_Spot',
 'Tomato__Tomato_YellowLeaf__Curl_Virus',
 'Tomato__Tomato_mosaic_virus',
 'Tomato_healthy'
]

# Treatment dictionary (same as before)
disease_treatment = {
    'Pepper__bell___Bacterial_spot': {'plant': 'Pepper (Bell)', 'treatment': 'Copper-based bactericides; crop rotation; use resistant varieties'},
    'Pepper__bell___healthy': {'plant': 'Pepper (Bell)', 'treatment': 'No treatment needed'},
    'Potato___Early_blight': {'plant': 'Potato', 'treatment': 'Fungicides (Chlorothalonil, Mancozeb); remove infected leaves; good air circulation'},
    'Potato___Late_blight': {'plant': 'Potato', 'treatment': 'Systemic fungicides (Metalaxyl, Mancozeb combo); remove affected tubers/leaves'},
    'Potato___healthy': {'plant': 'Potato', 'treatment': 'No treatment needed'},
    'Tomato_Bacterial_spot': {'plant': 'Tomato', 'treatment': 'Copper-based sprays; avoid overhead irrigation'},
    'Tomato_Early_blight': {'plant': 'Tomato', 'treatment': 'Fungicides (Chlorothalonil, Mancozeb); remove infected leaves'},
    'Tomato_Late_blight': {'plant': 'Tomato', 'treatment': 'Systemic fungicides; resistant varieties'},
    'Tomato_Leaf_Mold': {'plant': 'Tomato', 'treatment': 'Fungicides (Mancozeb, Copper); ensure leaf drying'},
    'Tomato_Septoria_leaf_spot': {'plant': 'Tomato', 'treatment': 'Fungicides (Chlorothalonil, Copper); remove affected leaves'},
    'Tomato_Spider_mites_Two_spotted_spider_mite': {'plant': 'Tomato', 'treatment': 'Miticides; neem oil; maintain humidity'},
    'Tomato__Target_Spot': {'plant': 'Tomato', 'treatment': 'Copper-based fungicides; remove infected leaves'},
    'Tomato__Tomato_YellowLeaf__Curl_Virus': {'plant': 'Tomato', 'treatment': 'No chemical cure; control whiteflies; remove infected plants'},
    'Tomato__Tomato_mosaic_virus': {'plant': 'Tomato', 'treatment': 'No chemical cure; sanitize tools; use resistant varieties'},
    'Tomato_healthy': {'plant': 'Tomato', 'treatment': 'No treatment needed'}
}

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Single image prediction
def predict_image_rgb(img_path, target_size=(256, 256)):
    img = image.load_img(img_path, target_size=target_size, color_mode='rgb')
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array)
    predicted_index = np.argmax(preds, axis=1)[0]
    confidence = float(np.max(preds))
    predicted_class_name = class_names[predicted_index]
    return predicted_class_name, confidence

# Multi-image prediction with majority voting
def predict_multiple_images(image_paths):
    predictions = []
    confidences = []
    
    for path in image_paths:
        cls, conf = predict_image_rgb(path)
        predictions.append(cls)
        confidences.append(conf)
    
    # Majority vote
    vote = Counter(predictions)
    final_class = vote.most_common(1)[0][0]
    
    # Average confidence for the final class
    final_conf = np.mean([conf for cls, conf in zip(predictions, confidences) if cls == final_class])
    
    # Treatment info
    treatment_info = disease_treatment.get(final_class, {"plant": "Unknown", "treatment": "No info available"})
    
    message = f"Predicted Class: {final_class}, Confidence: {final_conf*100:.2f}%"
    
    return final_class, final_conf, message, treatment_info

# Front-end page
@app.route('/')
def home():
    return render_template('index.html')

# API for prediction (single or multiple images)
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded."})
    
    files = request.files.getlist('file')
    if not files or all(f.filename == '' for f in files):
        return jsonify({"error": "No files selected."})
    
    file_paths = []
    for file in files:
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        file_paths.append(filepath)
    
    # Predict using multiple images
    predicted_class, confidence, message, treatment_info = predict_multiple_images(file_paths)
    
    return jsonify({
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "message": message,
        "plant": treatment_info['plant'],
        "treatment": treatment_info['treatment']
    })

if __name__ == "__main__":
    app.run(debug=True)
