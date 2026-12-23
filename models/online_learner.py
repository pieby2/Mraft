import os
import torch
from torch.utils.data import DataLoader
from typing import Dict, Any, List
import copy
import config

class OnlineLearner:
    """
    Handles incremental fine-tuning of the model on new data 
    without requiring a full retraining from scratch.
    """
    def __init__(self, model, optimizer=None):
        self.device = config.DEVICE
        self.model = model.to(self.device)
        self.optimizer = optimizer
        
        # Save path for versioning
        self.models_dir = config.MODEL_DIR
        
    def incremental_update(self, new_data_loader: DataLoader, n_epochs: int = 3, lr_scale: float = 0.1):
        """
        Fine-tunes the model on a small batch of new data.
        lr_scale reduces the original learning rate to prevent catastrophic forgetting.
        """
        if self.optimizer is None:
            # Recreate optimizer if not provided
            # Standard config learning rate is 1e-4, scaled down
            scaled_lr = config.LEARNING_RATE * lr_scale
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=scaled_lr, weight_decay=config.WEIGHT_DECAY)
            
        # Freeze early feature extraction layers to prevent catastrophic forgetting
        # In a real scenario, we might freeze specific sub-modules
        # For simplicity, we just train with a very small learning rate
        
        self.model.train()
        criterion = torch.nn.CrossEntropyLoss()
        
        best_loss = float('inf')
        best_state = copy.deepcopy(self.model.state_dict())
        
        for epoch in range(n_epochs):
            epoch_loss = 0.0
            for batch in new_data_loader:
                features = batch['features'].to(self.device)
                trend = batch['trend'].to(self.device)
                cycle = batch['cycle'].to(self.device)
                regime = batch['regime'].to(self.device)
                labels = batch['label'].to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(features, trend, cycle, regime)
                
                loss = criterion(outputs['signal'], labels)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                
            avg_loss = epoch_loss / len(new_data_loader)
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_state = copy.deepcopy(self.model.state_dict())
                
        # Restore best state from the update
        self.model.load_state_dict(best_state)
        return best_loss
        
    def save_versioned_model(self, version: int):
        """Saves the fine-tuned model as a new version."""
        path = os.path.join(self.models_dir, f"model_v{version}.pt")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'version': version
        }, path)
        print(f"Saved model version {version} to {path}")
