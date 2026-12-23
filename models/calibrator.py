import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os
import config

class TemperatureScaler(nn.Module):
    """
    Applies Temperature Scaling to model logits so that the output 
    confidence scores accurately represent true probabilities.
    """
    def __init__(self):
        super().__init__()
        # Initialize temperature to 1.5 as a starting point
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        """Scales logits by the learned temperature."""
        temperature = self.temperature.unsqueeze(1).expand(logits.size(0), logits.size(1))
        return logits / temperature

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, lr: float = 0.01, max_iter: int = 50):
        """
        Optimizes the temperature parameter using NLL (Negative Log Likelihood) 
        on a validation set.
        """
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        
        def eval_step():
            optimizer.zero_grad()
            loss = nll_criterion(self.forward(val_logits), val_labels)
            loss.backward()
            return loss
            
        # Optimize
        optimizer.step(eval_step)
        
        print(f"Optimal temperature learned: {self.temperature.item():.3f}")
        return self

    def plot_reliability_diagram(self, confidences, predictions, true_labels, n_bins=10):
        """
        Plots a reliability diagram to show calibration quality.
        Requires matplotlib.
        """
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        accuracies = []
        confs = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin.item() > 0:
                accuracy_in_bin = (predictions[in_bin] == true_labels[in_bin]).float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                accuracies.append(accuracy_in_bin.item())
                confs.append(avg_confidence_in_bin.item())
            else:
                accuracies.append(0)
                confs.append((bin_lower + bin_upper) / 2.0)
                
        plt.figure(figsize=(8, 8))
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')
        plt.plot(confs, accuracies, marker='o', linewidth=2, label='Model Calibration')
        plt.xlabel('Confidence')
        plt.ylabel('Accuracy')
        plt.title('Reliability Diagram')
        plt.legend()
        plt.grid(True)
        
        save_path = os.path.join(config.PLOTS_DIR, "reliability_diagram.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Saved reliability diagram to {save_path}")
