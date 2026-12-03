# 🚚 Olist Delivery Risk Prediction MLOps

An end-to-end Machine Learning Operations (MLOps) project that predicts potential delivery delays in Brazilian e-commerce orders using the Olist dataset.

The project demonstrates the complete machine learning lifecycle: data validation, feature engineering, dataset versioning, feature management, model training, experiment tracking, model serving, monitoring, and automated testing.

---

# 📌 Project Overview

This project builds a delivery-risk prediction system using historical order data from the Olist Brazilian E-Commerce dataset.

The pipeline processes raw CSV datasets, creates order-level features, trains classification models, evaluates their performance, and serves predictions through a FastAPI application.

The system also includes Feast for feature retrieval, MLflow for experiment tracking and model registration, Docker Compose for local service orchestration, and a monitoring stack using Evidently AI, Prometheus, and Grafana.

DVC manages dataset versioning, with Amazon S3 used as remote storage. GitHub Actions automates testing and Docker build verification.

This project showcases:

- End-to-end MLOps workflow
- Data validation and preprocessing
- Feature engineering
- Dataset versioning
- Feature store integration
- Machine learning model training and evaluation
- Experiment tracking and model registry
- REST API model serving
- Docker containerization
- Prediction logging and monitoring
- Data drift detection
- Metrics visualization
- CI automation

---

# 🏗️ Architecture Diagram

The project follows a 10-phase MLOps architecture:

1. Data ingestion
2. Data engineering, validation, and versioning
3. Feature engineering
4. Feature store
5. Model training
6. Model evaluation
7. Model registry
8. Model deployment
9. Monitoring
10. CI/CD automation

![Olist MLOps Architecture](docs/architecture.png)

> Place the final architecture diagram at `docs/architecture.png`, or update the image path to match its actual location in the repository.

### Workflow Steps

1. Olist CSV datasets are retrieved from the configured DVC remote.
2. DVC obtains versioned data from Amazon S3.
3. Python validates the raw datasets.
4. Pandas transforms order, customer, and order-item data into model-ready features.
5. Feast manages feature definitions and feature retrieval.
6. Scikit-learn trains Logistic Regression and Random Forest classifiers.
7. Validation metrics are compared to select a model.
8. MLflow tracks experiments and manages registered model versions.
9. FastAPI loads the selected model and exposes prediction endpoints.
10. Docker packages the API and supporting services.
11. Prediction records and API metrics are collected for monitoring.
12. Evidently AI performs drift analysis when sufficient production data is available.
13. Prometheus collects API metrics and Grafana visualizes them.
14. GitHub Actions runs automated tests and verifies the Docker build.

---

# ⚙️ Tech Stack

## 🧑‍💻 Programming Language

- Python
- PowerShell for local development commands

## 📊 Data Processing

- Pandas
- NumPy
- CSV datasets

## 🗂️ Data Versioning and Storage

- DVC
- Amazon S3

## 🧩 Feature Store

- Feast

## 🤖 Machine Learning

- Scikit-learn
- Logistic Regression
- Random Forest

## 📈 Experiment Tracking and Model Registry

- MLflow
- SQLite-backed MLflow tracking store

## 🚀 Model Serving

- FastAPI
- Uvicorn
- Pydantic

## 🐳 Containerization and Orchestration

- Docker
- Docker Compose

## 📉 Monitoring and Observability

- Evidently AI
- Prometheus
- Grafana
- SQLite prediction logging

## 🧪 Testing and Automation

- Pytest
- GitHub Actions

## 🔧 Version Control

- Git
- GitHub

---

# 🔄 Complete Workflow

## Step 1 — Data Ingestion

The project uses the Olist Brazilian E-Commerce dataset.

The raw data includes order, customer, seller, and order-item information.

The raw datasets are stored in the project data directory and tracked using DVC.

```text
Olist CSV Datasets
       |
       v
    DVC
       |
       v
 Amazon S3
```

DVC tracks dataset versions while Amazon S3 stores the remote data objects.

## Step 2 — Data Validation and Versioning

The data validation stage checks that the required datasets and columns are available before feature generation.

DVC is used to track data versions so that the same dataset can be retrieved during local development and CI execution.

```text
Raw CSV Files
      |
      v
Data Validation
      |
      v
DVC Version Tracking
      |
      v
Amazon S3 Remote
```

## Step 3 — Feature Engineering

Pandas combines and transforms the source data into order-level records.

The feature engineering process creates model inputs such as:

- Purchase month
- Purchase day of week
- Purchase hour
- Estimated lead days
- Item count
- Total price
- Total freight value
- Customer state

The target column is:

- `is_delayed = 0` — not delayed
- `is_delayed = 1` — delayed

The latest successful full pipeline execution produced 96,470 feature records with 14 columns.

## Step 4 — Chronological Dataset Splitting

The processed dataset is split chronologically rather than randomly.

| Dataset | Records | Purpose |
|---|---:|---|
| Training | 67,529 | Train the models |
| Validation | 14,470 | Compare models and select a candidate |
| Testing | 14,471 | Final evaluation |

Chronological splitting helps evaluate how a model performs on orders from later periods.

## Step 5 — Feature Store with Feast

Feast is used to define and retrieve model features.

The API includes a Feast-based prediction workflow that accepts an existing order ID and retrieves its features through the configured feature-store integration.

```text
Order ID
   |
   v
 FastAPI
   |
   v
 Feast Feature Retrieval
   |
   v
 Model Input
```

The project includes Feast CI and historical feature tests.

## Step 6 — Model Training

Two classification models are trained and compared:

1. Logistic Regression
2. Random Forest

The training process uses the training dataset and evaluates candidate models using the validation dataset.

The selected model and its artifacts are saved under the pipeline run directory.

## Step 7 — Model Evaluation

The models are compared using:

- PR-AUC
- ROC-AUC
- Precision
- Recall
- F1-score

### Validation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| PR-AUC | 0.1377 | 0.1107 |
| ROC-AUC | 0.7503 | 0.6918 |
| Precision | 0.1057 | 0.2057 |
| Recall | 0.6766 | 0.0375 |
| F1-score | 0.1828 | 0.0635 |

**Selected validation model: Logistic Regression**

Logistic Regression achieved the stronger validation PR-AUC, ROC-AUC, and F1-score.

### Final Test Evaluation

The selected Logistic Regression model was evaluated on the held-out test dataset.

| Metric | Test Result |
|---|---:|
| PR-AUC | 0.1138 |
| ROC-AUC | 0.6660 |
| Precision | 0.0980 |
| Recall | 0.8380 |
| F1-score | 0.1755 |

The model identifies many delayed orders, but its low precision means that it also flags many orders that are not actually delayed. The results demonstrate an implemented workflow, not a claim of production-grade predictive accuracy.

## Step 8 — MLflow Experiment Tracking and Model Registry

MLflow tracks model training runs, parameters, metrics, and artifacts.

The registered model name is:

```text
olist-delivery-risk-classifier
```

The latest verified registry information during project development was:

```text
Registered model: olist-delivery-risk-classifier
Latest verified version: 2
Status: READY
```

Start the MLflow UI locally:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open:

http://127.0.0.1:5000

## Step 9 — FastAPI Model Deployment

FastAPI exposes model predictions through HTTP endpoints.

### Direct prediction

**POST** `/predict`

This endpoint accepts feature values in a JSON request.

Example request:

```json
{
  "purchase_month": 8,
  "purchase_day_of_week": 2,
  "purchase_hour": 14,
  "estimated_lead_days": 7,
  "item_count": 1,
  "total_price": 150.0,
  "total_freight_value": 25.0,
  "customer_state": "SP"
}
```

Workflow:

```text
JSON Request
    |
    v
 FastAPI
    |
    v
 Loaded Model
    |
    v
 Prediction Response
```

### Feast-based prediction

**POST** `/predict-with-feast/{order_id}`

This endpoint accepts an existing order ID and retrieves its features through Feast before making a prediction.

Example:

```text
POST /predict-with-feast/e481f51cbdc54678b7cc49136f2d6af7
```

### API documentation

Once the API is running, open:

http://localhost:8000/docs

Other implemented endpoint groups include health checks and monitoring routes. Check the FastAPI Swagger documentation for the exact current route list and request schemas.

## Step 10 — Docker and Docker Compose

Docker packages the API and its dependencies into a container.

Docker Compose runs the local application and monitoring services together.

The verified Compose services include:

- API
- Scheduler
- Prometheus
- Grafana

Start the services:

```powershell
docker compose up -d --build
```

Check service status:

```powershell
docker compose ps
```

View logs:

```powershell
docker compose logs -f
```

Stop services:

```powershell
docker compose down
```

## Step 11 — Monitoring and Drift Detection

The project uses three main monitoring components.

### Evidently AI

Evidently AI is used for data drift analysis.

The scheduled drift-monitoring process runs every six hours and compares production prediction data against its configured reference data.

The current implementation requires at least 100 production prediction records before running the drift analysis.

At the last recorded verification, only one production prediction was available. The scheduler therefore reported `INSUFFICIENT_DATA` and correctly skipped the analysis.

### Prometheus

Prometheus collects API metrics from the FastAPI metrics endpoint.

The API scrape target was verified as `UP`.

Prometheus UI:

http://localhost:9090

### Grafana

Grafana connects to Prometheus and visualizes API metrics.

The dashboard includes metrics such as:

- API request rate
- P95 response latency
- API error rate
- Total API requests

Grafana UI:

http://localhost:3000

### Prediction Logging

Prediction records are stored in the local monitoring database.

Recorded information includes order ID, input features, prediction, delay probability, model name, and model version where available.

## Step 12 — CI Automation with GitHub Actions

GitHub Actions automates project verification.

The main workflow is:

```text
.github/workflows/ci.yml
```

It runs on pushes and pull requests targeting the `main` branch.

The CI workflow contains:

1. FastAPI tests
2. DVC dataset retrieval
3. Data validation tests
4. Feature engineering tests
5. Pipeline tests
6. Feast feature-store tests
7. Monitoring and drift detection tests
8. Docker build verification

The DVC CI job uses GitHub Actions OIDC to obtain AWS credentials for accessing the configured S3 remote.

The workflow verifies tests and Docker builds. It does not deploy the application to a public server.

---

# 📂 Project Structure

The following is a high-level view of the repository:

```text
olist-delivery-risk-mlops/
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── dvc-access-test.yml
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── delivery_risk_features.csv
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── feature_store/
│   └── features/
│
├── src/
│   ├── api/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── monitoring/
│   └── pipeline/
│
├── tests/
│   ├── test_api.py
│   ├── test_data_validation.py
│   ├── test_feature_engineering.py
│   ├── test_pipeline.py
│   ├── test_feast_ci.py
│   ├── test_feast_historical.py
│   ├── test_monitoring.py
│   └── test_monitoring_drift_alerts.py
│
├── reports/
├── monitoring/
│
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-api.txt
├── requirements-dvc.txt
├── requirements-feast-ci.txt
├── .dvc/
└── README.md
```

---

# 🧩 Component Responsibilities

## `src/data/`

Responsible for validating and preparing the raw Olist datasets.

## `src/features/`

Responsible for feature engineering and chronological train, validation, and test splitting.

## `feature_store/`

Contains the Feast feature-store configuration and feature definitions used by the project.

## `src/models/`

Responsible for model training, evaluation, and related MLflow integration.

## `src/pipeline/`

Coordinates the data processing and model training workflow.

The pipeline supports:

```powershell
# Preview execution
python -m src.pipeline.run_pipeline --dry-run

# Process data
python -m src.pipeline.run_pipeline --overwrite

# Train using existing splits
python -m src.pipeline.run_pipeline --train-only

# Run data processing and training together
python -m src.pipeline.run_pipeline --full --overwrite
```

## `src/api/`

Contains the FastAPI application and prediction endpoints.

## `src/monitoring/`

Contains prediction logging, performance monitoring, drift analysis, alerting, and scheduled monitoring logic.

## `.github/workflows/`

Contains the GitHub Actions CI workflows.

---

# 📊 Pipeline Components at a Glance

| Component | Technology | Responsibility |
|---|---|---|
| Source data | Olist dataset | Provide historical order data |
| Data versioning | DVC | Track dataset versions |
| Remote storage | Amazon S3 | Store DVC data objects |
| Data processing | Pandas | Validate and transform data |
| Feature store | Feast | Manage and retrieve features |
| Model training | Scikit-learn | Train classification models |
| Experiment tracking | MLflow | Track runs, metrics, and artifacts |
| Model registry | MLflow | Manage model versions |
| Model API | FastAPI | Serve predictions |
| Containerization | Docker | Package the application |
| Service orchestration | Docker Compose | Run local services |
| Drift detection | Evidently AI | Analyze data drift |
| Metrics collection | Prometheus | Collect API metrics |
| Dashboards | Grafana | Visualize metrics |
| Monitoring storage | SQLite | Store local prediction records |
| Automation | GitHub Actions | Run tests and Docker builds |

---

# 🧪 Testing Strategy

The project uses Pytest to verify the major components.

Run the main test groups:

```powershell
python -m pytest tests/test_api.py tests/test_data_validation.py tests/test_feature_engineering.py -q
```

```powershell
python -m pytest tests/test_pipeline.py -q
```

```powershell
python -m pytest tests/test_monitoring.py tests/test_monitoring_drift_alerts.py -q
```

Run Feast tests using the dedicated Feast environment:

```powershell
.feast-venv\Scripts\python.exe -m pytest tests/test_feast_ci.py tests/test_feast_historical.py -q
```

### Last recorded local verification

| Test group | Result |
|---|---:|
| API, data validation, feature engineering | 19 passed |
| Pipeline | 17 passed |
| Monitoring and drift alerts | 8 passed |
| Feast CI and historical features | 2 passed |
| **Total** | **46 passed** |

These are the recorded results from the project development session; rerun the tests to verify the current checkout.

---

# 🛠️ Setup Instructions

## 1️⃣ Clone the Repository

```powershell
git clone https://github.com/Jinoy2020/olist-delivery-risk-mlops.git
```

```powershell
cd olist-delivery-risk-mlops
```

## 2️⃣ Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

## 3️⃣ Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The repository also has separate dependency files for API, DVC, and Feast components. Install those when setting up the corresponding environment.

## 4️⃣ Retrieve the Dataset

Configure AWS credentials with access to the project's configured S3 bucket.

Then run:

```powershell
dvc pull
```

Do not commit AWS credentials or secret keys to the repository.

## 5️⃣ Run the Pipeline

Preview:

```powershell
python -m src.pipeline.run_pipeline --dry-run
```

Run the complete data processing and training workflow:

```powershell
python -m src.pipeline.run_pipeline --full --overwrite
```

Use `--overwrite` only when you intentionally want to regenerate existing processed datasets. Back up important files first.

## 6️⃣ Start the Local Services

```powershell
docker compose up -d --build
```

Verify:

```powershell
docker compose ps
```

## 7️⃣ Open the Interfaces

| Service | URL |
|---|---|
| FastAPI Swagger | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| MLflow UI | http://localhost:5000 (start separately) |

---

# 🔐 Security and Configuration

- Do not commit AWS credentials, access keys, or secret keys.
- Keep local environment files and credentials out of Git.
- Use least-privilege IAM permissions for AWS access.
- Use GitHub Actions OIDC for CI access to AWS rather than storing long-lived AWS keys as repository secrets.
- Keep the DVC remote and AWS configuration appropriate for the local environment and CI runner.
- Do not expose local monitoring or API services publicly without appropriate authentication and network security.

---


### Important limitations

- The current model has low test precision and generates many false positives.
- Drift analysis waits for at least 100 production prediction records; the last recorded check had insufficient data.
- The current CI workflow verifies tests and Docker builds; it is not a public deployment pipeline.
- The project uses local Docker Compose services and does not require an EC2 deployment.

---

# 🎯 Learning Outcomes

This project provides practical experience with:

### Machine Learning

- Binary classification
- Logistic Regression
- Random Forest
- Model evaluation
- Imbalanced classification metrics
- Chronological dataset splitting

### MLOps

- Reproducible ML pipelines
- Data versioning
- Feature stores
- Experiment tracking
- Model registry
- Model serving
- Prediction logging
- Drift monitoring

### Cloud and DevOps

- Amazon S3
- AWS IAM and OIDC
- Docker
- Docker Compose
- GitHub Actions
- CI testing
- Container build verification

### Monitoring

- Evidently AI
- Prometheus
- Grafana
- API metrics
- Scheduled monitoring

---

# 🔗 Repository

GitHub:

https://github.com/Jinoy2020/olist-delivery-risk-mlops

Development branch:

```text
phase-10-ml-pipeline-automation
```

---

# 🎓 Conclusion

The Olist Delivery Risk Prediction project demonstrates an end-to-end MLOps workflow, from raw e-commerce data to model predictions and monitoring.

The architecture combines data versioning, feature engineering, feature-store integration, model training, experiment tracking, API deployment, monitoring, and automated testing.

```text
Olist Dataset
     |
     v
DVC + Amazon S3
     |
     v
Data Validation
     |
     v
Feature Engineering
     |
     v
Feast Feature Store
     |
     v
Scikit-learn Models
     |
     v
Model Evaluation
     |
     v
MLflow Registry
     |
     v
FastAPI + Docker
     |
     v
Prediction Monitoring
     |
     v
Evidently + Prometheus + Grafana
     |
     v
GitHub Actions CI
```

The project is designed as a practical demonstration of the machine learning lifecycle and the tools used to manage, deploy, and monitor ML applications.

---

