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

class Poly2(nn.Module):
    """Quadratic activation (x^2) for low-cost arithmetic zkML ablations."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "poly2":
        return Poly2()
    raise ValueError(f"Unsupported activation '{name}'; expected one of: gelu, relu, poly2")


class PredictionHead(nn.Module):
    """
    Prediction Head for MRAFT.
    Takes fused representation and outputs classification signal,
    predicted return, and confidence score.
    """

    def __init__(self, in_dim=None, num_classes=None, dropout=None, activation: str = "gelu"):
        super(PredictionHead, self).__init__()

        self.in_dim = in_dim if in_dim is not None else config.FUSION_HIDDEN_DIM
        self.num_classes = num_classes if num_classes is not None else config.NUM_CLASSES
        self.activation_name = activation
        dropout = dropout if dropout is not None else config.FUSION_DROPOUT

        # Classification head: BUY/HOLD/SELL (3 classes)
        self.clf_head = nn.Sequential(
            nn.Linear(self.in_dim, self.in_dim // 2),
            _make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(self.in_dim // 2, self.num_classes),
        )

        # Regression head: predicted return magnitude
        self.reg_head = nn.Sequential(
            nn.Linear(self.in_dim, self.in_dim // 2),
            _make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(self.in_dim // 2, 1),
        )

    def forward_raw(self, fused_rep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ONNX/zkML-friendly forward returning raw (clf_logits, pred_return) without softmax or dict."""
        return self.clf_head(fused_rep), self.reg_head(fused_rep)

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
        clf_logits, pred_return = self.forward_raw(fused_rep)
        signal_probs = torch.softmax(clf_logits, dim=-1)
        confidence, _ = torch.max(signal_probs, dim=-1, keepdim=True)

        return {
            'signal': clf_logits,
            'signal_probs': signal_probs,
            'predicted_return': pred_return,
            'confidence': confidence,
        }


class DistilledStudentMLP(nn.Module):
    """Compact end-to-end MLP (features -> logits) suitable for full-input zkML proving."""

    def __init__(
        self,
        in_dim: int = 62,
        hidden_dim: int = 32,
        num_classes: int = 3,
        activation: str = "relu",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.activation_name = activation
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            _make_activation(activation),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
