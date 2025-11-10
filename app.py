import cv2
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template
import os
import io
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

def get_lbp_features(image_region):
    radius = 3
    n_points = 8 * radius
    lbp = local_binary_pattern(image_region, n_points, radius, 'uniform')
    (hist, _) = np.histogram(lbp.ravel(),
                             bins=np.arange(0, n_points + 3),
                             range=(0, n_points + 2))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)
    return hist[:10] 

def get_haralick_features(image_region):
    image_region_scaled = (image_region / 8).astype(np.uint8) 
    glcm = graycomatrix(image_region_scaled, 
                        distances=[5], 
                        angles=[0], 
                        levels=32,
                        symmetric=True, 
                        normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    return [contrast, dissimilarity, homogeneity, energy, correlation]

def extract_features(image_bytes):
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            return None
            
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised_image = cv2.medianBlur(gray_image, 5)
        preprocessed_image = cv2.equalizeHist(denoised_image)

        _, threshold_mask = cv2.threshold(preprocessed_image, 220, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5,5), np.uint8)
        cleaned_mask = cv2.morphologyEx(threshold_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        internal_contours = []
        img_height, img_width = image.shape[:2]
        border_margin = 0.15 

        for c in contours:
            area = cv2.contourArea(c)
            if area < 50: continue
            M = cv2.moments(c)
            if M["m00"] == 0: continue
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            if (cX > img_width * border_margin and cX < img_width * (1 - border_margin) and
                cY > img_height * border_margin and cY < img_height * (1 - border_margin)):
                internal_contours.append(c)
        
        num_features = 25 
        if not internal_contours:
            return [0.0] * num_features

        largest_internal_contour = max(internal_contours, key=cv2.contourArea)
        final_tumor_mask = np.zeros(cleaned_mask.shape, dtype=np.uint8)
        cv2.drawContours(final_tumor_mask, [largest_internal_contour], -1, 255, thickness=cv2.FILLED)

        area = cv2.contourArea(largest_internal_contour)
        perimeter = cv2.arcLength(largest_internal_contour, True)
        circularity = (4 * np.pi * area) / (perimeter**2) if perimeter > 0 else 0.0
        moments = cv2.moments(final_tumor_mask) 
        hu_moments_raw = cv2.HuMoments(moments).flatten()
        hu_moments = []
        for val in hu_moments_raw:
            hu_moments.append(-1 * np.sign(val) * np.log10(abs(val)) if val != 0 else 0.0)
        shape_features = [area, perimeter, circularity] + hu_moments
        
        tumor_texture_region = cv2.bitwise_and(denoised_image, denoised_image, mask=final_tumor_mask)
        lbp_features = get_lbp_features(tumor_texture_region)
        haralick_features = get_haralick_features(tumor_texture_region)
        final_features = shape_features + list(lbp_features) + haralick_features

        return final_features
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

app = Flask(__name__)

print("Loading multi-class model and scaler...")
model = joblib.load('brain_tumor_model_multiclass.joblib')
scaler = joblib.load('brain_tumor_scaler_multiclass.joblib')
print("Model and scaler loaded.")

label_map = {
    0: 'Glioma Tumor',
    1: 'Meningioma Tumor',
    2: 'Pituitary Tumor',
    3: 'No Tumor Detected'
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        image_bytes = file.read()
    
        features = extract_features(image_bytes)
        
        if features is None:
            return jsonify({'error': 'Could not process image'}), 500
        
        features_array = np.array(features).reshape(1, -1)
        
        scaled_features = scaler.transform(features_array)
        
        prediction = model.predict(scaled_features) 
        prediction_proba = model.predict_proba(scaled_features)
        
        predicted_label = int(prediction[0])
        result_string = label_map.get(predicted_label, "Error: Unknown Label")
        
        confidence = prediction_proba[0][predicted_label] * 100
            
        return jsonify({
            'prediction': result_string,
            'confidence': f"{confidence:.2f}%",
            'label': predicted_label
        })


if __name__ == '__main__':
    app.run(debug=True)
    
