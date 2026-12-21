import torch
from typing import Optional
from torch import nn
import torch.nn.functional as F

def get_bce_loss(
    class_balance: bool = False,
    class_param: float = 0.5,
    device: Optional[torch.device] = None,
    y: Optional[torch.Tensor] = None
) -> nn.Module:
    """returns a loss module to calculate (optionally logit-adjusted) BCE for given labels and logits"""
    if class_balance:
        # Estimate training prior p_tr(y=1) if labels provided; otherwise use class_param.
        if y is not None:
            p_pos = y.detach().float().mean()
            device = y.device if device is None else device
            p_pos = p_pos.to(device)
        else:
            device = torch.device("cpu") if device is None else device
            p_pos = torch.tensor(float(class_param), device=device)

        # Numerical safety
        eps = 1e-6
        p_pos = torch.clamp(p_pos, eps, 1.0 - eps)

        # Binary analogue of softmax logit adjustment:
        # add log(p_tr(y=1)/p_tr(y=0)) to the single logit before sigmoid.
        logit_shift = torch.log(p_pos / (1.0 - p_pos))

        print(f"Applying logit adjustment with p_tr(y=1)={p_pos.item():.4f}, shift={logit_shift.item():.4f}")

        class LogitAdjustedBCEWithLogits(nn.Module):
            def __init__(self, shift: torch.Tensor):
                super().__init__()
                self.register_buffer("shift", shift)

            def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                # check to turn float
                adj_logits = logits + self.shift

                return F.binary_cross_entropy_with_logits(adj_logits.float(), targets.float(), reduction="mean")

        bce_loss = LogitAdjustedBCEWithLogits(logit_shift)

    else:
        print('No class-balance adjustment applied.')
        bce_loss = nn.BCEWithLogitsLoss(reduction='mean')

    return bce_loss


def get_ce_loss(
    class_balance: bool = False,
    y: Optional[torch.Tensor] = None,
) -> nn.Module:
    """Return a CrossEntropyLoss module for multiclass classification (e.g. MultiNLI).

    Args:
        class_balance: If True, weight each class inversely proportional to its frequency
                       in `y` so that rare classes are up-weighted (analogous to the
                       logit-adjustment in get_bce_loss).
        y: Training labels (long tensor, shape (n,)).  Required when class_balance=True.

    Returns:
        nn.CrossEntropyLoss instance (possibly with per-class weights).
    """
    if class_balance:
        if y is None:
            raise ValueError("y must be provided when class_balance=True for get_ce_loss.")
        classes, counts = torch.unique(y, return_counts=True)
        # weight = total / (num_classes * count)  — standard inverse-frequency weighting
        num_classes = len(classes)
        weights = y.shape[0] / (num_classes * counts.float())
        # build a weight tensor indexed by class id (assumes classes are 0..K-1)
        weight_vec = torch.zeros(num_classes, dtype=torch.float32)
        for cls, w in zip(classes, weights):
            weight_vec[int(cls)] = w.item()
        print(f"CrossEntropyLoss class weights: { {int(c): round(w, 4) for c, w in zip(classes.tolist(), weight_vec.tolist())} }")
        return nn.CrossEntropyLoss(weight=weight_vec, reduction='mean')
    else:
        print('No class-balance adjustment applied (CrossEntropyLoss).')
        return nn.CrossEntropyLoss(reduction='mean')
