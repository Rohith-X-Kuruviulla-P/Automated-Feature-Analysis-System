import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

import io
import base64
from fastapi import FastAPI, UploadFile, File, Form 
from pydantic import BaseModel
from typing import Dict, List, Any

# --- Matplotlib/Seaborn Configuration ---
import matplotlib
matplotlib.use('Agg') 

from fastapi.middleware.cors import CORSMiddleware 

# --- FastAPI App ---
app = FastAPI(title="Automated Feature Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

# --- Helper Function (No changes) ---
def plot_to_base64() -> str:
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    return img_str

# --- API Endpoint ---

@app.post("/analyze/", response_model=Dict[str, Any])
async def analyze_dataset_endpoint(
    csv_file: UploadFile = File(...),
    target_col: str = Form(...),
    threshold: float = Form(...),
    positive_label: str = Form('Positive'),
    negative_label: str = Form('Standard')
):
    """
    Runs the feature analysis on an UPLOADED CSV and returns 
    plots and rankings.
    """
    print(f"--- 1. Loading & Preparing Data from uploaded file: {csv_file.filename} ---")
    
    # --- CORRECTED CSV LOADING LOGIC ---
    
    # Read the file's contents into an in-memory buffer
    contents = await csv_file.read()
    buffer = io.BytesIO(contents)
    
    try:
        # Try comma separator first (default for heart.csv)
        df = pd.read_csv(buffer) 
        
        # If it results in one column, it's the wrong separator
        if len(df.columns) <= 1:
            print("Comma separator resulted in one column. Trying semicolon.")
            buffer.seek(0) # Rewind
            df = pd.read_csv(buffer, sep=';')
            
    except Exception as e_comma:
        # If comma-read failed entirely, try semicolon
        print(f"Comma separator failed ({e_comma}). Trying semicolon.")
        buffer.seek(0) # Rewind
        try:
            df = pd.read_csv(buffer, sep=';')
        except Exception as e_semi:
            return {"error": f"Failed to parse CSV with ',' or ';'. Error: {e_semi}"}
    finally:
        buffer.close() # Close the buffer
        
    print("CSV loaded successfully. Columns:")
    print(df.columns)
    # --- END OF CORRECTED LOAD ---

    # --- Validate Target Column ---
    if target_col not in df.columns:
         print(f"Error: Target '{target_col}' not in columns: {list(df.columns)}")
         return {"error": f"Target column '{target_col}' not found in CSV."}

    # --- Prepare Target (y) ---
    y = (df[target_col] >= threshold).astype(int)
    
    # --- Prepare Features (X) ---
    X = df.drop(columns=[target_col])
    X_numeric = X.select_dtypes(include=np.number)
    
    if X_numeric.empty:
        return {"error": "No numeric features found in the dataset."}

    feature_names = X_numeric.columns
    
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X_numeric)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    print("Data preparation complete.")
    print("-" * 40 + "\n")

    
    # --- 2. "Rate" Features (Model Training) ---
    print(f"--- 2. Rating Features for Predicting '{positive_label}' ---")
    
    model = RandomForestClassifier(random_state=42)
    model.fit(X_scaled, y)
    
    importances = model.feature_importances_
    
    feat_imp_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    
    print("Feature Importance Ranking:")
    print(feat_imp_df.head())
    print("-" * 40 + "\n")

    
    # --- 3. Generate Plots ---
    print(f"--- 3. Generating Plots ---")
    
    output_plots = {}
    
    # Plot 1: Feature Importance "Ratings"
    plt.figure(figsize=(10, 6)) 
    sns.barplot(x='importance', y='feature', data=feat_imp_df, palette='viridis')
    plt.title(f"Feature Importance for Predicting '{positive_label}'")
    output_plots['feature_importance_plot'] = plot_to_base64()
    
    
    # Plots 2-6: Distribution "Plots"
    plot_df = X_numeric.copy()
    plot_df['target'] = y.map({1: positive_label, 0: negative_label})
    
    top_features = feat_imp_df['feature'].head(5).tolist()
    
    distribution_plots_dict = {}
    for feature in top_features:
        plt.figure(figsize=(8, 5)) 
        sns.kdeplot(data=plot_df, x=feature, hue='target', 
                    fill=True, common_norm=False, palette='Set1')
        plt.title(f"Distribution of '{feature}'")
        
        plot_name = f"distribution_{feature.replace(' ', '_')}"
        distribution_plots_dict[plot_name] = plot_to_base64()
    
    output_plots['distribution_plots'] = distribution_plots_dict
    
    print("--- Analysis Complete ---")

    # Return the final JSON response
    return {
        "message": "Analysis successful",
        "feature_ranking": feat_imp_df.to_dict('records'),
        "plots": output_plots
    }

# --- To Run the App ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)