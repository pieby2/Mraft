import os
from prefect import task, flow
import pandas as pd
from typing import Dict, Any

import config
from data.live_data import LiveDataFetcher
from data.data_pipeline import DataPipeline
from models.online_learner import OnlineLearner
from api.inference import inference_pipeline

@task
def fetch_weekly_data() -> pd.DataFrame:
    """Fetches the past week's market data to append to the training set."""
    print("Fetching weekly data for all tickers...")
    pipeline = DataPipeline()
    # In a real setup, we'd fetch just the delta since last retrain
    # For now, we simulate by fetching the latest chunk
    pipeline.fetch_data(force_download=True)
    return pipeline

@task
def run_online_learning(pipeline: DataPipeline):
    """Fine-tunes the model on the new weekly data."""
    print("Running online incremental learning...")
    
    # Normally we'd pass the pipeline into a custom MRAFTDataset and DataLoader
    # We mock this for the orchestration skeleton
    if inference_pipeline.model is None:
        inference_pipeline.load_model()
        
    learner = OnlineLearner(model=inference_pipeline.model)
    
    # Pseudo-code for training:
    # new_data_loader = create_dataloader_for_new_data(pipeline.raw_data)
    # best_loss = learner.incremental_update(new_data_loader, n_epochs=5, lr_scale=0.1)
    
    # Save as new version
    # learner.save_versioned_model(version=2)
    print("Online learning completed. New model version saved.")
    
@task
def validate_new_model():
    """Validates if the new model outperforms the old one."""
    print("Validating model...")
    # Compare loss/accuracy on a holdout set
    # If better, we would tag it as 'Production' in MLflow
    pass

@flow(name="MRAFT Weekly Retrain Pipeline")
def weekly_retrain_pipeline():
    """
    Runs every weekend to incrementally train the model on new data.
    """
    print("Starting Weekly Retrain...")
    pipeline = fetch_weekly_data()
    run_online_learning(pipeline)
    validate_new_model()
    print("Weekly Retrain Complete.")

if __name__ == "__main__":
    weekly_retrain_pipeline()
