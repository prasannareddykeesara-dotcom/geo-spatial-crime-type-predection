from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os
import json
import numpy as np
import random

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

# Load models and encoders
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

with open(os.path.join(MODELS_DIR, 'all_models.pkl'), 'rb') as f:
    saved_models = pickle.load(f)
    best_model_name = saved_models.pop('__best_model_name__', 'Random Forest')

with open(os.path.join(MODELS_DIR, 'le_city.pkl'), 'rb') as f:
    le_city = pickle.load(f)

with open(os.path.join(MODELS_DIR, 'le_crime.pkl'), 'rb') as f:
    le_crime = pickle.load(f)

try:
    with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
except Exception:
    scaler = None

# In a real scenario, this would be in a DB. We'll generate mock metadata here.
def get_city_metadata(city_name):
    base_pop = random.randint(1000000, 15000000)
    return {
        "population": base_pop,
        "population_density": random.randint(1000, 25000),
        "distance_from_center": round(random.uniform(1.0, 20.0), 2),
        "urban_indicator": 1
    }

@app.route('/predict-single', methods=['POST'])
def predict_single():
    data = request.json
    city = data.get('city')
    crime_type = data.get('crime_type')
    year = data.get('year', 2024)
    month = int(data.get('month', 1))
    hour = int(data.get('hour', 12))
    lat = data.get('latitude', 0.0)
    lon = data.get('longitude', 0.0)
    
    city_encoded = le_city.transform([city])[0]
    crime_encoded = le_crime.transform([crime_type])[0]
    
    city_meta = get_city_metadata(city)
    
    # Feature ordering must match training: year, month, hour, latitude, longitude, population, population_density, distance_from_center, urban_indicator, city_encoded, crime_type_encoded
    features = np.array([[
        year, 
        month,
        hour,
        lat, 
        lon, 
        city_meta['population'], 
        city_meta['population_density'],
        city_meta['distance_from_center'],
        city_meta['urban_indicator'],
        city_encoded, 
        crime_encoded
    ]])
    
    assessment_map = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High Crime Area"}
    
    all_predictions = []
    
    # Predict using all loaded models
    for name, m_data in saved_models.items():
        model = m_data['model']
        uses_scaler = m_data['uses_scaler']
        accuracy = m_data['accuracy']
        
        input_features = features
        if uses_scaler and scaler:
            input_features = scaler.transform(features)
            
        severity_level = model.predict(input_features)[0]
        
        all_predictions.append({
            "algorithm": name,
            "severity_level": int(severity_level),
            "assessment": assessment_map.get(int(severity_level), "Unknown"),
            "accuracy": round(accuracy * 100, 2),
            "is_best": name == best_model_name
        })
        
    # We'll base estimated cases loosely off the best model's severity level
    best_pred = next(p for p in all_predictions if p['is_best'])
    estimated_cases = int((city_meta['population'] / 100000) * random.uniform(0.5, 2.0) * best_pred['severity_level'] * 10)
    
    return jsonify({
        "city": city,
        "crime_type": crime_type,
        "prediction_year": year,
        "prediction_month": month,
        "prediction_hour": hour,
        "estimated_cases": estimated_cases,
        "population": city_meta['population'],
        "best_algorithm": best_model_name,
        "predictions": all_predictions
    })

@app.route('/compare-cities', methods=['POST'])
def compare_cities():
    data = request.json
    city1 = data.get('city1')
    city2 = data.get('city2')
    crime_type = data.get('crime_type', 'Crimes Against Women') # default if not specified
    
    # Generate some mock overall stats for comparison
    c1_rate = random.randint(100, 500)
    c2_rate = random.randint(100, 500)
    
    safer_city = city1 if c1_rate < c2_rate else city2
    percentage_diff = round(abs(c1_rate - c2_rate) / max(c1_rate, c2_rate) * 100, 2)
    
    return jsonify({
        "city1": {
            "name": city1,
            "overall_crime_rate": c1_rate
        },
        "city2": {
            "name": city2,
            "overall_crime_rate": c2_rate
        },
        "safer_city": safer_city,
        "percentage_difference": percentage_diff,
        "verdict": f"{safer_city} is Safer"
    })

@app.route('/trends', methods=['GET'])
def trends():
    city = request.args.get('city')
    crime_type = request.args.get('crime_type')
    
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    base = random.randint(50, 300)
    rates = [int(base * random.uniform(0.8, 1.2)) for _ in years]
    
    return jsonify({
        "city": city,
        "crime_type": crime_type,
        "years": years,
        "rates": rates
    })

@app.route('/cities', methods=['GET'])
def get_cities():
    return jsonify({"cities": le_city.classes_.tolist()})

@app.route('/crime-types', methods=['GET'])
def get_crime_types():
    return jsonify({"crime_types": le_crime.classes_.tolist()})

if __name__ == '__main__':
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    app.run(debug=True, port=5000)
