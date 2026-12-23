import os
import json
import logging
import optuna
import mlflow
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

import config
from train import prepare_data, MRAFTModel, MRAFTTrainer

logger = logging.getLogger(__name__)

def objective(trial):
    """Optuna objective function for tuning MRAFT."""
    # Sample hyperparameters
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
    hidden_size = trial.suggest_categorical('hidden_size', [64, 128, 256])
    mamba_d_model = trial.suggest_categorical('mamba_d_model', [64, 128, 256])
    dropout = trial.suggest_float('dropout', 0.05, 0.3)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    stocktan_alpha = trial.suggest_float('stocktan_alpha', 1.0, 5.0)
    stocktan_lambda = trial.suggest_float('stocktan_lambda', 0.3, 0.8)
    num_layers = trial.suggest_int('num_layers', 1, 4)

    # Temporarily override config values
    orig_lr = config.LEARNING_RATE
    orig_tft_hidden = config.TFT_HIDDEN_SIZE
    orig_mamba_d = config.MAMBA_D_MODEL
    orig_tft_dropout = config.TFT_DROPOUT
    orig_batch = config.BATCH_SIZE
    orig_alpha = config.STOCKTAN_ALPHA
    orig_lambda = config.STOCKTAN_LAMBDA
    orig_layers = config.TFT_NUM_LAYERS
    orig_patience = config.EARLY_STOPPING_PATIENCE

    config.LEARNING_RATE = learning_rate
    config.TFT_HIDDEN_SIZE = hidden_size
    config.MAMBA_D_MODEL = mamba_d_model
    config.TFT_DROPOUT = dropout
    config.BATCH_SIZE = batch_size
    config.STOCKTAN_ALPHA = stocktan_alpha
    config.STOCKTAN_LAMBDA = stocktan_lambda
    config.TFT_NUM_LAYERS = num_layers
    config.EARLY_STOPPING_PATIENCE = 5
    
    # Prepare data and train
    try:
        data = prepare_data()
        model = MRAFTModel(n_features=data['n_features'])
        trainer = MRAFTTrainer(model)
        
        # We need a nested MLflow run
        try:
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
            nested_run = mlflow.start_run(nested=True)
            mlflow.log_params(trial.params)
        except Exception:
            nested_run = None
            
        num_epochs = 15
        best_val_loss = float('inf')
        
        for epoch in range(1, num_epochs + 1):
            train_loss = trainer.train_epoch(data['train_loader'])
            val_metrics = trainer.validate(data['val_loader'])
            val_loss = val_metrics['val_loss']
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                trainer.patience_counter = 0
            else:
                trainer.patience_counter += 1
                
            trial.report(val_loss, epoch)
            if trial.should_prune():
                if nested_run:
                    try:
                        mlflow.end_run()
                    except Exception:
                        pass
                raise optuna.TrialPruned()
                
            if trainer.patience_counter >= config.EARLY_STOPPING_PATIENCE:
                break
                
        if nested_run:
            try:
                mlflow.end_run()
            except Exception:
                pass
            
    finally:
        # Restore config
        config.LEARNING_RATE = orig_lr
        config.TFT_HIDDEN_SIZE = orig_tft_hidden
        config.MAMBA_D_MODEL = orig_mamba_d
        config.TFT_DROPOUT = orig_tft_dropout
        config.BATCH_SIZE = orig_batch
        config.STOCKTAN_ALPHA = orig_alpha
        config.STOCKTAN_LAMBDA = orig_lambda
        config.TFT_NUM_LAYERS = orig_layers
        config.EARLY_STOPPING_PATIENCE = orig_patience

    return best_val_loss

def run_tuning(n_trials=30):
    """Run Optuna hyperparameter tuning."""
    try:
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    except Exception:
        pass
        
    study = optuna.create_study(
        direction='minimize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner()
    )
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    with open(os.path.join(config.RESULTS_DIR, 'best_hyperparams.json'), 'w') as f:
        json.dump(best_params, f, indent=2)
        
    logger.info(f"Best hyperparameters: {best_params}")
    
    try:
        with mlflow.start_run(run_name="optuna_summary"):
            mlflow.log_params(best_params)
            mlflow.log_metric("best_val_loss", study.best_value)
    except Exception:
        pass
        
    return study

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-trials', type=int, default=30)
    args = parser.parse_args()
    run_tuning(args.n_trials)
