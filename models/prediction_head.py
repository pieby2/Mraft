import torch
import torch.nn as nn
import config

class StockTanLoss(nn.Module):
    """
    Custom StockTan Loss for financial return prediction.
    Combines a directional loss (tanh) with MSE.
    """
    def __init__(self, alpha=None, lam=None):
        super(StockTanLoss, self).__init__()
        self.alpha = alpha if alpha is not None else config.STOCKTAN_ALPHA
        self.lam = lam if lam is not None else config.STOCKTAN_LAMBDA
        self.mse = nn.SmoothL1Loss(beta=0.01)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor):
        """
        Args:
            y_pred: Predicted return magnitude, shape (B, 1) or (B,)
            y_true: Actual return magnitude, shape (B, 1) or (B,)
            
        Returns:
            total_loss, stocktan_loss, mse_loss
        """
        # Directional loss component
        # Rewards correct sign prediction with higher magnitude
        l_stocktan = -torch.mean(torch.tanh(self.alpha * y_pred * y_true))
        
        # Magnitude loss component
        l_mse = self.mse(y_pred, y_true)
        
        # Combined loss
        l_total = self.lam * l_stocktan + (1.0 - self.lam) * l_mse
        
        return l_total

class PredictionHead(nn.Module):
    """
    Prediction Head for MRAFT.
    Takes fused representation and outputs classification signal, 
    predicted return, and confidence score.
    """
    def __init__(self, in_dim=None, num_classes=None, dropout=None):
        super(PredictionHead, self).__init__()
        
        self.in_dim = in_dim if in_dim is not None else config.FUSION_HIDDEN_DIM
        self.num_classes = num_classes if num_classes is not None else config.NUM_CLASSES
        dropout = dropout if dropout is not None else config.FUSION_DROPOUT
        
        # Classification head: BUY/HOLD/SELL (3 classes)
        self.clf_head = nn.Sequential(
            nn.Linear(self.in_dim, self.in_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.in_dim // 2, self.num_classes)
        )
        
        # Regression head: predicted return magnitude
        self.reg_head = nn.Sequential(
            nn.Linear(self.in_dim, self.in_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.in_dim // 2, 1)
        )

    def forward(self, fused_rep: torch.Tensor):
        """
        Args:
            fused_rep: (B, FUSION_HIDDEN_DIM) - output from CrossAttentionFusion
            
        Returns:
            dict containing:
                - 'signal': (B, NUM_CLASSES) - raw logits for BUY/HOLD/SELL (for CrossEntropyLoss)
                - 'signal_probs': (B, NUM_CLASSES) - softmax probabilities for BUY/HOLD/SELL
                - 'predicted_return': (B, 1) - regression output
                - 'confidence': (B, 1) - max probability score
        """
        # Classification output
        clf_logits = self.clf_head(fused_rep)
        signal_probs = torch.softmax(clf_logits, dim=-1)
        
        # Regression output
        pred_return = self.reg_head(fused_rep)
        
        # Confidence score (max class probability)
        confidence, _ = torch.max(signal_probs, dim=-1, keepdim=True)
        
        return {
            'signal': clf_logits,
            'signal_probs': signal_probs,
            'predicted_return': pred_return,
            'confidence': confidence
        }
