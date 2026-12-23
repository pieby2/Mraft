import os
import glob
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, List

import config
from train import MRAFTModel

class EnsemblePredictor:
    """
    Loads top-K model checkpoints and averages their predictions 
    for more robust and stable trading signals.
    """
    def __init__(self, n_features: int, k: int = 3):
        self.device = config.DEVICE
        self.n_features = n_features
        self.k = k
        self.models = []
        self.load_top_k_checkpoints()
        
    def load_top_k_checkpoints(self):
        """Finds all model checkpoints and loads the top K."""
        # For simplicity, we just load anything in saved_models that ends with .pt
        # In a real scenario, we'd rank them by validation loss from MLflow or a metadata file
        model_files = glob.glob(os.path.join(config.MODEL_DIR, "*.pt"))
        
        # Sort by modification time to get the newest (or if we had loss embedded in filename, parse it)
        model_files.sort(key=os.path.getmtime, reverse=True)
        top_files = model_files[:self.k]
        
        if not top_files:
            print("No model checkpoints found for ensemble!")
            return
            
        for file in top_files:
            model = MRAFTModel(n_features=self.n_features).to(self.device)
            checkpoint = torch.load(file, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            self.models.append(model)
            
        print(f"Loaded {len(self.models)} models for ensemble.")
        
    @torch.no_grad()
    def predict_ensemble(self, features, trend, cycle, regime) -> Dict[str, Any]:
        """Runs inference through all K models and averages the output."""
        if not self.models:
            raise ValueError("No models loaded in ensemble.")
            
        all_logits = []
        all_returns = []
        
        for model in self.models:
            outputs = model(features, trend, cycle, regime)
            all_logits.append(outputs['signal']) # Shape: (batch, 3)
            all_returns.append(outputs['predicted_return']) # Shape: (batch, 1)
            
        # Average the logits and returns
        avg_logits = torch.stack(all_logits).mean(dim=0)
        avg_returns = torch.stack(all_returns).mean(dim=0)
        
        probs = F.softmax(avg_logits, dim=-1)
        confidences, predictions = torch.max(probs, dim=-1)
        
        # Calculate ensemble agreement (how many models predicted this exact class)
        # 1.0 means all models agreed, 0.33 means complete disagreement
        individual_preds = [torch.argmax(logits, dim=-1) for logits in all_logits]
        agreement_count = sum([1 for p in individual_preds if torch.equal(p, predictions)])
        agreement_ratio = agreement_count / len(self.models)
        
        return {
            'signal_logits': avg_logits,
            'signal': predictions,
            'confidence': confidences,
            'predicted_return': avg_returns,
            'ensemble_agreement': agreement_ratio
        }
