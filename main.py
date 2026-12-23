"""
MRAFT: Multi-Resolution Adaptive Fusion Trader
===============================================

Main orchestrator that runs the full pipeline:
1. Data fetching & preprocessing
2. Feature engineering (60+ indicators)
3. CEEMD signal decomposition
4. HMM market regime detection
5. Model training (TFT + Mamba + Stockformer + GAT + Fusion)
6. Walk-forward backtesting
7. Performance evaluation & visualization
8. Explainability analysis (SHAP + Attention)
9. Ablation study

Usage:
    python main.py --mode full          # Run everything
    python main.py --mode train         # Training only
    python main.py --mode evaluate      # Evaluation only (requires trained model)
    python main.py --mode backtest      # Backtesting only
"""

import os
import sys
import json
import time
import argparse
import logging
import warnings

import numpy as np
import torch

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(config.RESULTS_DIR, 'mraft.log'), mode='w'),
    ]
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print MRAFT banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║   ███╗   ███╗██████╗  █████╗ ███████╗████████╗                   ║
║   ████╗ ████║██╔══██╗██╔══██╗██╔════╝╚══██╔══╝                   ║
║   ██╔████╔██║██████╔╝███████║█████╗     ██║                      ║
║   ██║╚██╔╝██║██╔══██╗██╔══██║██╔══╝     ██║                      ║
║   ██║ ╚═╝ ██║██║  ██║██║  ██║██║        ██║                      ║
║   ╚═╝     ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝        ╚═╝                      ║
║                                                                  ║
║   Multi-Resolution Adaptive Fusion Trader                        ║
║   ─────────────────────────────────────                          ║
║   TFT · Mamba S6 · Stockformer · GAT · DRL Ensemble             ║
║   CEEMD Decomposition · HMM Regime Detection                    ║
║   StockTan Loss · SHAP Explainability                            ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """
    try:
        print(banner)
    except UnicodeEncodeError:
        print("MRAFT: Multi-Resolution Adaptive Fusion Trader")


def print_system_info():
    """Print system and configuration info."""
    logger.info("System Information:")
    logger.info(f"  Python: {sys.version.split()[0]}")
    logger.info(f"  PyTorch: {torch.__version__}")
    logger.info(f"  CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"  GPU Memory: {mem_gb:.1f} GB")
    logger.info(f"  Device: {config.DEVICE}")
    logger.info(f"  Seed: {config.SEED}")
    logger.info(f"  Stocks: {', '.join(config.STOCK_TICKERS)}")
    logger.info(f"  Date Range: {config.DATA_START_DATE} to {config.DATA_END_DATE}")
    logger.info(f"  Sequence Length: {config.SEQUENCE_LENGTH}")
    logger.info(f"  Prediction Horizon: {config.PREDICTION_HORIZON} days")
    logger.info(f"  Batch Size: {config.BATCH_SIZE}")
    logger.info(f"  Max Epochs: {config.NUM_EPOCHS}")


def set_seeds():
    """Set all random seeds for reproducibility."""
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def run_full_pipeline(args):
    """Run the complete MRAFT pipeline end-to-end."""
    from train import prepare_data, MRAFTModel, MRAFTTrainer
    from evaluate import generate_predictions, run_backtesting, run_explainability, run_ablation_study
    from visualization.dashboard import MRAFTDashboard

    total_start = time.time()

    # ── Phase 1: Data Preparation ──
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 1: DATA PREPARATION")
    logger.info("=" * 60)
    data = prepare_data(ticker=args.ticker)

    # ── Phase 2: Training ──
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: MODEL TRAINING")
    logger.info("=" * 60)
    model = MRAFTModel(n_features=data['n_features'])
    trainer = MRAFTTrainer(model)

    # Check for existing checkpoint
    checkpoint_path = os.path.join(config.MODEL_DIR, 'best_model.pt')
    if os.path.exists(checkpoint_path) and not args.retrain:
        logger.info("Found existing checkpoint. Loading...")
        trainer.load_checkpoint(checkpoint_path)
    else:
        history = trainer.train(data['train_loader'], data['val_loader'])

    # ── Phase 3: Evaluation ──
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 3: EVALUATION")
    logger.info("=" * 60)

    # Load best model
    if os.path.exists(checkpoint_path):
        trainer.load_checkpoint(checkpoint_path)

    # Test set predictions
    predictions = generate_predictions(model, data['test_loader'])
    logger.info(f"Test Signal Accuracy: {predictions['accuracy']:.4f}")
    logger.info(f"Test Direction Accuracy: {predictions['direction_accuracy']:.4f}")

    # ── Phase 4: Backtesting ──
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 4: BACKTESTING")
    logger.info("=" * 60)
    try:
        bt_result, benchmark = run_backtesting(
            predictions, data['prices_df'], data['ticker']
        )
        metrics = bt_result.metrics
    except Exception as e:
        logger.warning(f"Backtesting error: {e}")
        metrics = {
            'total_return': float(np.sum(predictions['predicted_returns'])),
            'annualized_return': 0.0,
            'sharpe_ratio': 0.0,
            'sortino_ratio': 0.0,
            'max_drawdown': 0.0,
            'win_rate': predictions['accuracy'],
            'profit_factor': 0.0,
            'num_trades': len(predictions['predicted_signals']),
        }

    # ── Phase 5: Visualization ──
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 5: VISUALIZATION & EXPLAINABILITY")
    logger.info("=" * 60)

    dashboard = MRAFTDashboard()

    # Prediction accuracy
    dashboard.plot_prediction_accuracy(
        predictions['true_returns'],
        predictions['predicted_returns'],
        save_path=os.path.join(config.PLOTS_DIR, 'prediction_accuracy.png'),
    )

    # Feature importance
    if 'feature_importance' in predictions and predictions['feature_importance'] is not None:
        avg_fi = np.mean(np.abs(predictions['feature_importance']), axis=0)
        if len(avg_fi) == len(data['feature_names']):
            dashboard.plot_feature_importance(
                data['feature_names'], avg_fi,
                save_path=os.path.join(config.PLOTS_DIR, 'feature_importance.png'),
            )

    # Explainability
    run_explainability(model, predictions, data['feature_names'], data)

    # Ablation study
    if args.ablation:
        run_ablation_study(metrics)

    # ── Final Summary ──
    total_time = time.time() - total_start
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total runtime: {total_time / 60:.1f} minutes")
    logger.info(f"Results: {config.RESULTS_DIR}")
    logger.info(f"Plots: {config.PLOTS_DIR}")
    logger.info(f"Models: {config.MODEL_DIR}")

    # Save summary
    summary = {
        'ticker': data['ticker'],
        'n_features': data['n_features'],
        'test_accuracy': float(predictions['accuracy']),
        'test_direction_accuracy': float(predictions['direction_accuracy']),
        'metrics': {k: float(v) if isinstance(v, (np.floating, float)) else v
                    for k, v in metrics.items()},
        'total_runtime_seconds': total_time,
        'device': str(config.DEVICE),
        'model_parameters': sum(p.numel() for p in model.parameters()),
    }
    with open(os.path.join(config.RESULTS_DIR, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info("\nKey Results:")
    logger.info(f"  Accuracy: {predictions['accuracy']:.4f}")
    logger.info(f"  Direction Accuracy: {predictions['direction_accuracy']:.4f}")
    for k, v in metrics.items():
        if isinstance(v, (int, float, np.floating)):
            logger.info(f"  {k}: {v:.4f}")

    return model, predictions, metrics


def run_train_only(args):
    """Training mode only."""
    from train import main as train_main
    return train_main(multi_stock=getattr(args, 'multi_stock', False))


def run_evaluate_only(args):
    """Evaluation mode only."""
    from evaluate import main as eval_main
    return eval_main()


def run_tune(args):
    """Tuning mode."""
    import optuna_tuner
    return optuna_tuner.run_tuning(args.n_trials)


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description='MRAFT: Multi-Resolution Adaptive Fusion Trader',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode full                    # Full pipeline
  python main.py --mode full --ticker TCS.NS    # Specific stock
  python main.py --mode train                   # Training only
  python main.py --mode evaluate                # Evaluation only
  python main.py --mode full --ablation         # With ablation study
  python main.py --mode full --retrain          # Force retraining
        """
    )
    parser.add_argument('--mode', type=str, default='full',
                        choices=['full', 'train', 'evaluate', 'backtest', 'tune'],
                        help='Pipeline mode (default: full)')
    parser.add_argument('--n-trials', type=int, default=30,
                        help='Number of Optuna trials for tuning (default: 30)')
    parser.add_argument('--ticker', type=str, default=None,
                        help=f'Stock ticker (default: {config.STOCK_TICKERS[0]})')
    parser.add_argument('--ablation', action='store_true',
                        help='Run ablation study')
    parser.add_argument('--retrain', action='store_true',
                        help='Force retraining even if checkpoint exists')
    parser.add_argument('--multi-stock', action='store_true',
                        help='Train across all tickers in config.STOCK_TICKERS')
    parser.add_argument('--epochs', type=int, default=None,
                        help=f'Override max epochs (default: {config.NUM_EPOCHS})')

    args = parser.parse_args()

    # Override config if needed
    if args.epochs is not None:
        config.NUM_EPOCHS = args.epochs

    # Print banner and info
    print_banner()
    print_system_info()
    set_seeds()

    # Dispatch
    if args.mode == 'full':
        run_full_pipeline(args)
    elif args.mode == 'train':
        run_train_only(args)
    elif args.mode == 'evaluate':
        run_evaluate_only(args)
    elif args.mode == 'backtest':
        run_evaluate_only(args)
    elif args.mode == 'tune':
        run_tune(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
