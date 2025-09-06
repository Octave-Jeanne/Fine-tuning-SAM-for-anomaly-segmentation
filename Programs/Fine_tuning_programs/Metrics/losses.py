from torch import nn
import torch
import torch.nn.functional as F

# Adaptation from : https://pytorch.org/vision/stable/_modules/torchvision/ops/focal_loss.html
class Focal_loss(nn.Module):
    def __init__(self, gamma, alpha):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha


    def forward(self, predicted_mask, ground_truth_mask):

        ce_loss = F.binary_cross_entropy_with_logits(predicted_mask, ground_truth_mask, reduction="none")
        p_t = predicted_mask * ground_truth_mask + (1 - predicted_mask) * (1 - ground_truth_mask)
        loss = ce_loss * ((1 - p_t) ** self.gamma)

        if self.alpha == "Adaptive":
            nb_0 = (ground_truth_mask == 0).int().sum()
            nb_1 = (ground_truth_mask == 1).int().sum()
            alpha = nb_0 / (nb_0 + nb_1)
            alpha_t = alpha * ground_truth_mask + (1 - alpha) * (1 - ground_truth_mask)
            loss = alpha_t * loss

        elif self.alpha >= 0:
            alpha_t = self.alpha * ground_truth_mask + (1 - self.alpha) * (1 - ground_truth_mask)
            loss = alpha_t * loss 
        
        return loss

# Adaptation from : https://github.com/hubutui/DiceLoss-PyTorch/blob/master/loss.py
class Dice_loss(nn.Module):
    def __init__(self, smooth = 1):
        super().__init__()
        self.smooth = smooth

    def forward(self, predicted_mask, ground_truth_mask):
        num = 2*((predicted_mask*ground_truth_mask).sum()) + self.smooth
        denom = ((predicted_mask**2).sum() + (ground_truth_mask**2).sum()) + self.smooth
        dice_coef = num / denom
        return 1 - dice_coef
