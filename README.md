# Truck Delay Prediction - ML Pipeline

End-to-end machine learning pipeline for predicting truck delivery delays in the logistics industry.

## 🚀 Project Overview

This project implements a complete ML pipeline consisting of:

1. **ETL Phase**: Extract data from MySQL/PostgreSQL, transform features, and save locally
2. **Training Phase**: Train multiple models (Logistic Regression, Random Forest, XGBoost) with local experiment tracking
3. **Deployment Phase**: Streamlit web application for real-time predictions

**Live Demo**: [https://ml-pipeline-cqfgrtvduftttgkdkagfr6.streamlit.app/](https://ml-pipeline-cqfgrtvduftttgkdkagfr6.streamlit.app/)

## 📁 Project Structure

```
ML-Pipeline/
├── config/                 # Configuration files
│   ├── database_config.py  # Database connections
│   └── model_config.py     # Model parameters & features
├── data/                   # Data storage
│   ├── raw/               # Raw extracted data
│   └── processed/         # Processed data
├── pipeline/              # ETL pipeline
│   ├── extract.py        # Data extraction
│   ├── transform.py      # Feature engineering
│   ├── load.py           # Data loading
│   └── etl.py            # Pipeline orchestration
├── models/               # ML models
│   ├── preprocessor.py   # Preprocessing class
│   ├── train.py          # Model training
│   └── predict.py        # Prediction functions
├── artifacts/            # Saved models & preprocessors
├── app/                  # Streamlit application
│   └── streamlit_app.py
├── scripts/              # Execution scripts
│   ├── run_etl.py
│   ├── run_training.py
│   └── run_prediction.py
├── utils/                # Utilities
│   ├── logger.py
│   └── helpers.py
└── notebooks/            # Jupyter notebooks (reference)
```

## 🛠️ Setup

### Prerequisites

- Python 3.8+
- PostgreSQL (for routes data)
- MySQL (for truck/traffic/driver data)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ML-Pipeline
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your database credentials
   ```

## 📊 Usage

### 1. Run ETL Pipeline

Extract data from databases, transform features, and save locally:

```bash
# Full ETL pipeline (extract, transform, load to local storage)
python scripts/run_etl.py

# Save raw data as well
python scripts/run_etl.py --save-raw

# Custom output path and format
python scripts/run_etl.py --output data/processed/final.parquet --format parquet
```

### 2. Train Models

Train machine learning models with local experiment tracking:

```bash
# Train Random Forest with default parameters
python scripts/run_training.py --model random_forest

# Train Random Forest with hyperparameter sweep
python scripts/run_training.py --model random_forest --sweep

# Train Logistic Regression
python scripts/run_training.py --model logistic

# Train XGBoost
python scripts/run_training.py --model xgboost

# Train all models
python scripts/run_training.py --model all

# Load data from custom file
python scripts/run_training.py --model random_forest --data data/my_data.csv
```

Training results are saved as JSON files in `artifacts/experiments/`.

### 3. Make Predictions

Make predictions on new data:

```bash
# Make predictions on new data
python scripts/run_prediction.py --input data/new_data.csv --output predictions.csv

# Use custom threshold
python scripts/run_prediction.py --input data/new_data.csv --threshold 0.6

# Use specific model artifacts
python scripts/run_prediction.py --input data/new_data.csv --artifacts-dir models/v2
```

### 4. Launch Streamlit App

Start the web application:

```bash
streamlit run app/streamlit_app.py
```

Access the app at: http://localhost:8501

## 🎯 Features

### Input Features (33 total)

**Numerical Features (27)**:
- Route weather: temp, wind, precip, humidity, visibility, pressure
- Origin weather: temp, wind, precip, humidity, visibility, pressure
- Destination weather: temp, wind, precip, humidity, visibility, pressure
- Traffic: average vehicles, accident flag
- Truck: age, load capacity, mileage
- Driver: age, experience, ratings, average speed

**Categorical Features (6)**:
- Route weather description (43 categories)
- Origin weather description (14 categories)
- Destination weather description (16 categories)
- Fuel type (diesel, gas)
- Driver gender (male, female, unknown)
- Driving style (proactive, conservative, unknown)

### Model Performance

**Best Model**: Random Forest Classifier
- Test Accuracy: 75%
- Test F1-Score: 0.74 (macro avg)
- ROC AUC: ~0.75

## 🔧 Development

### Running Tests

```bash
python -m pytest tests/
```

### Code Structure

- **Config Layer**: All configuration in `config/`
- **Pipeline Layer**: ETL operations in `pipeline/`
- **Model Layer**: ML operations in `models/`
- **Application Layer**: Web app in `app/`
- **Execution Layer**: Scripts in `scripts/`

### Adding New Models

1. Add model training function to `models/train.py`
2. Update `config/model_config.py` with hyperparameters
3. Add model option to `scripts/run_training.py`

## 📝 Data Sources

- **PostgreSQL**: Routes details and route weather
- **MySQL**: Truck details, traffic details, driver details, city weather, schedule data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is for educational purposes.

## 🙏 Acknowledgments

- Streamlit for the web framework
- scikit-learn for machine learning algorithms
- XGBoost for gradient boosting implementation

---

**For more details**, see the [CLAUDE.md](../CLAUDE.md) file for technical architecture documentation.
