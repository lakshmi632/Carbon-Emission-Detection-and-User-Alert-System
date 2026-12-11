# Carbon-Emission-Detection-and-User-Alert-System

A full-stack machine learning web application that predicts vehicle carbon ($\text{CO}_2$) emissions across multiple vehicle categories and triggers threshold-based user alerts.

## Key Features
- **Multi-Vehicle $\text{CO}_2$ Emission Prediction:** Uses dedicated Random Forest Regression models (`bike_model.pkl`, `car_model.pkl`, and `heavy_model.pkl`) to estimate emissions based on vehicle specifications and usage inputs.
- **Automated User Alert System:** Evaluates predicted emission outputs against safe thresholds and logs alerts directly in an SQLite database.
- **Analytics & Emission History:** Allows users to review past emission checks, inspect prediction explanations, and monitor trends over time.
- **User & Admin Dashboards:** Includes user authentication (`login.html`, `register.html`), vehicle management (`add_vehicle.html`), and an admin portal (`admin_dashboard.html`) for system oversight.

## Tech Stack
- **Backend:** Python, Flask
- **Machine Learning:** Scikit-learn (Random Forest Regression), Pandas, NumPy
- **Database:** SQLite (`emissions.db`, `users.db`)
- **Frontend:** HTML5, CSS3, JavaScript, Jinja2 Templates

## Project Structure

    ECO TRACK/
    ├── models/                     # Trained ML models (bike_model.pkl, car_model.pkl,         heavy_model.pkl)
    ├── templates/                  # Jinja2 HTML templates (dashboards, forms, analytics, alerts, auth)
    ├── app.py                      # Main Flask application, prediction routes, and alert logic
    ├── makeadmin.py                # Utility script to create or promote an admin user
    ├── Bike_Dataset.csv            # Dataset used for two-wheeler emission modeling
    ├── Car_Dataset.csv             # Dataset used for car emission modeling
    └── Heavy_Vehicle_Dataset.csv   # Dataset used for heavy vehicle emission modeling

## Setup & Installation

### Prerequisites
- **Python 3.8+** installed on your system
- **Git** and **Git LFS** (required to download the trained `.pkl` machine learning models)

### 1. Clone the Repository
    git clone [https://github.com/lakshmi632/Carbon-Emission-Detection-and-User-Alert-System.git](https://github.com/lakshmi632/Carbon-Emission-Detection-and-User-Alert-System.git)
    cd Carbon-Emission-Detection-and-User-Alert-System

### 2. Pull the Trained Models via Git LFS
    git lfs install
    git lfs pull

### 3. Create & Activate a Virtual Environment
Windows (PowerShell / Command Prompt):

    python -m venv venv
    venv\Scripts\activate
macOS / Linux:
       
        python3 -m venv venv
        source venv/bin/activate

### 4. Install Dependencies

    pip install -r requirements.txt
    (Or install the packages directly: pip install flask scikit-learn pandas numpy joblib)

### 5. Initialize Admin User (Optional)
Run the admin setup script if you want to create an administrator account to access the admin dashboard:


    python makeadmin.py
### 6. Run the Application

    python app.py
Once the server starts, open your browser and navigate to:


    [http://127.0.0.1:5000](http://127.0.0.1:5000)
