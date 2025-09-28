from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
import pandas as pd
from io import StringIO
from sklearn.tree import DecisionTreeClassifier
import joblib
import os

app = FastAPI()

# -----------------------
# Step 1: Load / Prepare Dataset
# -----------------------
data = """Name,Mass_Earths,Radius_Earths,Distance_AU,Orbital_Period_days,Type
Mercury,0.055,0.383,0.39,88,Rocky
Venus,0.815,0.949,0.72,225,Rocky
Earth,1,1,1,365,Rocky
Mars,0.107,0.532,1.52,687,Rocky
Jupiter,317.8,11.21,5.2,4333,Gas
Saturn,95.2,9.45,9.58,10759,Gas
Uranus,14.5,4.01,19.2,30687,Ice
Neptune,17.1,3.88,30.05,60190,Ice
Kepler-22b,36,2.4,0.85,289,Rocky
Kepler-16b,0.33,0.75,0.7,228,Gas
"""

df = pd.read_csv(StringIO(data))

# -----------------------
# Step 2: Train Model (if .pkl doesn't exist)
# -----------------------
model_file = "planet_model.pkl"

if not os.path.exists(model_file):
    X = df[['Mass_Earths', 'Radius_Earths']]
    y = df['Type']
    model = DecisionTreeClassifier()
    model.fit(X, y)
    joblib.dump(model, model_file)
else:
    model = joblib.load(model_file)

# -----------------------
# Step 3: FastAPI Routes
# -----------------------

@app.get("/", response_class=HTMLResponse)
def home():
    html_content = f"""
    <html>
        <head>
            <title>Solar System Planet Type Prediction</title>
            <style>
                body {{ font-family: Arial; margin: 20px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
                th {{ background-color: #f2f2f2; }}
                input[type=text], input[type=number] {{ width: 100px; }}
                input[type=submit] {{ padding: 5px 15px; margin-top: 10px; }}
            </style>
        </head>
        <body>
            <h2>Solar System & Exoplanets</h2>
            {df.head(10).to_html(index=False)}
            <h2>Predict Planet Type</h2>
            <form method="post" action="/predict">
                Name: <input type="text" name="name" required><br>
                Mass (Earths): <input type="number" name="mass" step="0.01" required><br>
                Radius (Earths): <input type="number" name="radius" step="0.01" required><br>
                Distance from Star (AU): <input type="number" name="distance" step="0.01" required><br>
                Orbital Period (days): <input type="number" name="period" step="1" required><br>
                <input type="submit" value="Predict Planet Type">
            </form>
        </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/predict", response_class=HTMLResponse)
def predict(
    name: str = Form(...),
    mass: float = Form(...),
    radius: float = Form(...),
    distance: float = Form(...),
    period: float = Form(...),
):
    prediction = model.predict([[mass, radius]])[0]
    return HTMLResponse(f"""
        <html>
            <head><title>Prediction Result</title></head>
            <body>
                <h2>Planet: {name}</h2>
                <p>Mass: {mass} Earths</p>
                <p>Radius: {radius} Earths</p>
                <p>Distance from Star: {distance} AU</p>
                <p>Orbital Period: {period} days</p>
                <h3>Predicted Planet Type: {prediction}</h3>
                <a href="/">Go Back</a>
            </body>
        </html>
    """)
