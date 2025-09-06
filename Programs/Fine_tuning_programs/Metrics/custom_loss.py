from torch import nn
from .losses import Focal_loss, Dice_loss
import torchvision.ops.focal_loss


class Custom_loss(nn.Module):
    def __init__(self, focal_loss_gamma = 2,
                        focal_loss_alpha = 1,
                        focal_loss_weight = 0.2,
                        dice_loss_smooth = 1,
                        dice_loss_weight = 0.01,
                        reduction = 'mean'):
                        
        super().__init__()
        self.focal_loss = Focal_loss(gamma = focal_loss_gamma,
                                    alpha = focal_loss_alpha)
        self.focal_loss_weight = focal_loss_weight

        self.dice_loss = Dice_loss(dice_loss_smooth)
        self.dice_loss_weight = dice_loss_weight

        self.reduction = reduction
        self.sigmoid = nn.Sigmoid()
        

    def forward(self, predicted_mask, ground_truth_mask):
        probabilistic_predicted_mask = self.sigmoid(predicted_mask)

        focal_loss = self.focal_loss(probabilistic_predicted_mask, ground_truth_mask)
        dice_loss = self.dice_loss(probabilistic_predicted_mask, ground_truth_mask)

        if self.reduction == 'mean':
            focal_loss = focal_loss.mean()
            dice_loss = dice_loss.mean()

        else:
            focal_loss = focal_loss.sum()
            dice_loss = dice_loss.sum()

        loss = self.focal_loss_weight*focal_loss + self.dice_loss_weight*dice_loss

        return focal_loss, dice_loss, loss