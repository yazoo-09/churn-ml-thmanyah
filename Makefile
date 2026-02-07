.PHONY: help format lint test data train threshold api mlflow-ui

help:
	@echo "Targets:"
	@echo "  format      - Format code (ruff format + black)"
	@echo "  lint        - Lint code (ruff)"
	@echo "  data        - Build full dataset (v2)"
	@echo "  train       - Train baseline and log to MLflow"
	@echo "  threshold   - Run threshold sweep (OOF)"
	@echo "  api         - Run FastAPI locally"
	@echo "  mlflow-ui   - Run MLflow UI locally"
	@echo "  retrain      - Rebuild data, train, export model"


format:
	ruff format .
	black .

lint:
	ruff check .

data:
	python -m src.churn.data.build_dataset_full_v2

train:
	python -m src.churn.models.train_baseline data/processed/dataset_full_v2.parquet

retrain:
	python -m src.churn.pipelines.retrain

api:
	uvicorn src.churn.api.app:app --host 0.0.0.0 --port 8000 --reload

mlflow-ui:
	mlflow ui --backend-store-uri ./mlruns --port 5000
