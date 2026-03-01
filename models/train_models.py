import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Loading data...")
data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'crime_data.csv')
df = pd.read_csv(data_path)

print("Preparing data...")
# Encode categorical variables: city, crime_type
le_city = LabelEncoder()
df['city_encoded'] = le_city.fit_transform(df['city'])

le_crime = LabelEncoder()
df['crime_type_encoded'] = le_crime.fit_transform(df['crime_type'])

# Save encoders for backend to use during inference
os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'le_city.pkl'), 'wb') as f:
    pickle.dump(le_city, f)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'le_crime.pkl'), 'wb') as f:
    pickle.dump(le_crime, f)

# Features: year, month, hour, latitude, longitude, population, population_density, distance_from_center, urban_indicator, city_encoded, crime_type_encoded
# Target: severity_level (1 to 5)

X = df[['year', 'month', 'hour', 'latitude', 'longitude', 'population', 'population_density', 'distance_from_center', 'urban_indicator', 'city_encoded', 'crime_type_encoded']]
y = df['severity_level']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features (SVM and KNN need this specifically)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

# Train all four models
models = {
    # Limiting max_iter/samples for quick training on synthetic data if needed, but going with default for Random Forest
    "SVM": SVC(kernel='rbf', max_iter=1000), # Cap iterations since SVM is slow on 80k rows
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

print("Training models...")
results = {}
saved_models = {}
best_model_name = None
best_accuracy = 0

for name, model in models.items():
    print(f"Training {name}...")
    uses_scaler = name in ["SVM", "KNN"]
    
    if uses_scaler:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")
    
    # Store in dictionary to save
    saved_models[name] = {
        'model': model,
        'accuracy': acc,
        'uses_scaler': uses_scaler
    }
    
    if acc > best_accuracy:
        best_accuracy = acc
        best_model_name = name

print("\n--- Model Comparison ---")
for name, acc in results.items():
    print(f"{name}: {acc*100:.2f}%")

print(f"\nBest Model: {best_model_name} with {best_accuracy*100:.2f}% accuracy")
saved_models['__best_model_name__'] = best_model_name

# Save all models into a single dictionary
output_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'all_models.pkl')
with open(output_model_path, 'wb') as f:
    pickle.dump(saved_models, f)
        
print(f"Saved all models to {output_model_path}")
