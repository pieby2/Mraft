import os
import pandas as pd
from typing import Dict, Any, Tuple
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
import config

class DriftDetector:
    """
    Detects data and prediction drift using Evidently AI.
    """
    def __init__(self, drift_threshold: float = 0.1):
        self.drift_threshold = drift_threshold
        self.report_dir = os.path.join(config.RESULTS_DIR, "drift_reports")
        os.makedirs(self.report_dir, exist_ok=True)
        
    def check_data_drift(self, reference_df: pd.DataFrame, current_df: pd.DataFrame) -> Tuple[bool, str]:
        """
        Compares feature distributions between training data and latest live data.
        Returns (is_drifted, report_path)
        """
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df, current_data=current_df)
        
        # Save HTML report
        report_path = os.path.join(self.report_dir, f"data_drift_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.html")
        report.save_html(report_path)
        
        # Parse JSON results for automated decision
        results = report.as_dict()
        dataset_drift = results['metrics'][0]['result']['dataset_drift']
        
        is_drifted = dataset_drift
        
        return is_drifted, report_path
        
    def check_prediction_drift(self, reference_preds: pd.DataFrame, current_preds: pd.DataFrame) -> Tuple[bool, str]:
        """
        Monitors if prediction distribution has shifted.
        reference_preds and current_preds should have a 'prediction' column.
        """
        report = Report(metrics=[TargetDriftPreset()])
        report.run(reference_data=reference_preds, current_data=current_preds)
        
        report_path = os.path.join(self.report_dir, f"target_drift_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.html")
        report.save_html(report_path)
        
        results = report.as_dict()
        drift_detected = results['metrics'][0]['result']['drift_detected']
        
        return drift_detected, report_path
        
    def should_retrain(self, reference_df: pd.DataFrame, current_df: pd.DataFrame) -> bool:
        """
        High level wrapper to determine if retraining is needed.
        """
        is_drifted, _ = self.check_data_drift(reference_df, current_df)
        return is_drifted
