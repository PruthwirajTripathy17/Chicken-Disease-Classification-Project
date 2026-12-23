# Chicken Disease Classification Project

End-to-end deep learning image classification project that detects **Coccidiosis** vs **Healthy** chicken fecal images using **VGG16 transfer learning**, orchestrated with **DVC**, and served via a **Flask** web application.

## Workflows

1. Update `config/config.yaml`
2. Update `secrets.yaml` (Optional)
3. Update `params.yaml`
4. Update the entity (`src/cnnClassifier/entity/config_entity.py`)
5. Update the configuration manager (`src/cnnClassifier/config/configuration.py`)
6. Update the components (`src/cnnClassifier/components/`)
7. Update the pipeline (`src/cnnClassifier/pipeline/`)
8. Update `main.py`
9. Update `dvc.yaml`

## Project Structure

- `config/config.yaml` — Paths and dataset URL configuration
- `params.yaml` — Model hyperparameters (`IMAGE_SIZE`, `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`, etc.)
- `dvc.yaml` — Reproducible 4-stage ML pipeline (`data_ingestion` → `prepare_base_model` → `training` → `evaluation`)
- `src/cnnClassifier/` — Modular Python package (constants, entities, config, components, pipelines, utils)
- `main.py` — Runs all 4 pipeline stages sequentially
- `app.py` — Flask web server exposing `/`, `/train`, and `/predict` on port `8080`
- `templates/index.html` — Web UI for uploading images and viewing predictions
- `scores.json` — Evaluation metrics (`loss` and `accuracy`)
- `Dockerfile` — Container build using `python:3.10-slim`
- `.github/workflows/main.yaml` — GitHub Actions CI/CD workflow for AWS ECR + EC2

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/PruthwirajTripathy17/Chicken-Disease-Classification-Project.git
cd Chicken-Disease-Classification-Project
```

### 2. Create and activate the conda environment

```bash
conda create -n chicken python=3.10 -y
conda activate chicken
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the training and evaluation pipeline

Using Python directly:

```bash
python main.py
```

Or using DVC:

```bash
dvc repro
dvc dag
```

> Tip: Increase `EPOCHS` in `params.yaml` (e.g., `10`–`20`) and re-run `dvc repro` to improve model accuracy.

### 5. Run the Flask web application

```bash
python app.py
```

Open `http://localhost:8080` in your browser to upload an image and run predictions.

## Docker

```bash
docker build -t chicken-disease-classifier .
docker run -p 8080:8080 chicken-disease-classifier
```

## AWS CI/CD Deployment with GitHub Actions

Configure the following GitHub Actions secrets in your repository settings:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_REGION`
- `AWS_ECR_LOGIN_URI`
- `ECR_REPOSITORY_NAME`

Steps:
1. Create an IAM user with `AmazonEC2ContainerRegistryFullAccess` and `AmazonEC2FullAccess`.
2. Create an Amazon ECR repository.
3. Launch an Ubuntu EC2 instance, install Docker, and register it as a GitHub self-hosted runner.
4. Push to `main` to trigger CI, Docker build/push to ECR, and deployment on EC2 (port `8080`).
