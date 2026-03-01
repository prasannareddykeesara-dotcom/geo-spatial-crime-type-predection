import pandas as pd
import numpy as np
import random
import os

# Ensure the data directory exists
os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)

# 19 Cities and their coordinates (Latitude, Longitude)
cities = {
    "Hyderabad": (17.3850, 78.4867),
    "Bangalore": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.7041, 77.1025),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Pune": (18.5204, 73.8567),
    "Ahmedabad": (23.0225, 72.5714),
    "Surat": (21.1702, 72.8311),
    "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462),
    "Kanpur": (26.4499, 80.3319),
    "Nagpur": (21.1458, 79.0882),
    "Indore": (22.7196, 75.8577),
    "Thane": (19.2183, 72.9781),
    "Bhopal": (23.2599, 77.4126),
    "Visakhapatnam": (17.6868, 83.2185),
    "Patna": (25.5941, 85.1376),
    "Vadodara": (22.3072, 73.1812)
}

crime_types = [
    "Crimes Against Women",
    "Crimes Against Juveniles",
    "Crimes Against SC",
    "Crimes Against ST",
    "Crimes Against Senior Citizens",
    "Crimes Against Children",
    "Cyber Crimes",
    "Economic Offences"
]

data = []

# Generate synthetic data for 5 years (2019-2023) to have enough history
for year in range(2019, 2024):
    for city, (lat, lon) in cities.items():
        base_population = np.random.randint(1000000, 15000000)
        # Random parameters for the city
        pop_density = np.random.randint(1000, 25000)
        distance_from_center = round(random.uniform(0.1, 30.0), 2)  # Distance in km
        urban_indicator = np.random.choice([1, 1, 1, 0]) # 1: Urban, 0: Rural (mostly urban)

        for _ in range(np.random.randint(50, 200)): # 50 to 200 regions/zones per city per year for training
            # Small jitter for specific regional coordinates
            jitter_lat = lat + random.uniform(-0.1, 0.1)
            jitter_lon = lon + random.uniform(-0.1, 0.1)
            
            # Add Month (1-12) and Hour (0-23)
            month = np.random.randint(1, 13)
            hour = np.random.randint(0, 24)
            
            # Modify risk based on time of day (e.g. night time increases risk slightly)
            time_multiplier = 1.0
            if hour >= 22 or hour <= 4:
                time_multiplier = 1.3
            elif 18 <= hour < 22:
                time_multiplier = 1.1

            for crime in crime_types:
                # Base rate multiplier based on crime type
                if crime in ["Crimes Against Women", "Economic Offences"]:
                    rate_multiplier = random.uniform(0.5, 2.0)
                elif crime == "Cyber Crimes":
                    rate_multiplier = random.uniform(1.0, 3.0) if year > 2020 else random.uniform(0.2, 1.0)
                else:
                    rate_multiplier = random.uniform(0.1, 1.0)
                
                # Introduce some randomness and spatial/temporal correlation
                historical_rate = int((base_population / 100000) * rate_multiplier * time_multiplier * random.uniform(0.8, 1.2))
                if historical_rate < 0:
                    historical_rate = 0
                
                # Derive a 'severity level' (1-5) based loosely on the rate
                severity_level = min(5, max(1, int(np.ceil(historical_rate / 50))))
                
                data.append({
                    "year": year,
                    "month": month,
                    "hour": hour,
                    "city": city,
                    "latitude": round(jitter_lat, 4),
                    "longitude": round(jitter_lon, 4),
                    "population": base_population,
                    "population_density": pop_density,
                    "distance_from_center": distance_from_center,
                    "urban_indicator": urban_indicator,
                    "crime_type": crime,
                    "historical_rate": historical_rate,
                    "severity_level": severity_level
                })

df = pd.DataFrame(data)
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'crime_data.csv')
df.to_csv(output_path, index=False)

print(f"Generated synthetic dataset with {len(df)} records at {output_path}")
print(df.head())
