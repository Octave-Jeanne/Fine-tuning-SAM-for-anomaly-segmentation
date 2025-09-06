import lightning as L
import torch
import numpy as np
import wandb
from torch.nn.functional import threshold, normalize
from torch.optim.sgd import SGD
import torch
import matplotlib.pyplot as plt
import os

class Model_module(L.LightningModule):
    def __init__(self, model = None, loss_function = None, optimization_configurator = None, save_dir = ''):
        super().__init__()
        self.model = model
        self.loss_function = loss_function
        self.optimization_configurator = optimization_configurator
        self.save_dir = save_dir

        #self.watching_model = False
        
    def configure_optimizers(self):
        return self.optimization_configurator.configure_optimization(self.model)

    def on_fit_start(self):
        #self.watch_model()
        self.logger.watch(self.model)
        pass
    
    def training_step(self, batch, batch_idx):
        self.stage = 'train'
        focal_loss = 0
        dice_loss = 0
        loss = 0
        for data_index in range(len(batch[-1])):
            data = [batch[data_item][data_index] for data_item in range(len(batch))]

            theoretical_mask = data[1][0]

            upscaled_masks = self.model(data)

            data_focal_loss, data_dice_loss, data_loss = self.loss_function(upscaled_masks.squeeze(), theoretical_mask.float())
            focal_loss += data_focal_loss
            dice_loss += data_dice_loss
            loss += data_loss

        focal_loss = focal_loss / (data_index+1)
        dice_loss = dice_loss / (data_index+1)
        loss = loss / (data_index+1)
        self.log('train_focal_loss', focal_loss)
        self.log('train_dice_loss', dice_loss)
        self.log('train_loss', loss)
        return loss


    def on_after_backward(self):
        #self.log_gradients()
        pass
    
    
    def validation_step(self, batch, batch_idx):
        self.stage = 'val'
        focal_loss = 0
        dice_loss = 0
        loss = 0
        for data_index in range(len(batch[-1])):
            data = [batch[data_item][data_index] for data_item in range(len(batch))]

            theoretical_mask = data[1][0]

            upscaled_masks = self.model(data)

            data_focal_loss, data_dice_loss, data_loss = self.loss_function(upscaled_masks.squeeze(), theoretical_mask.float())
            focal_loss += data_focal_loss
            dice_loss += data_dice_loss
            loss += data_loss

        focal_loss = focal_loss / (data_index+1)
        dice_loss = dice_loss / (data_index+1)
        loss = loss / (data_index+1)
        self.log('val_focal_loss', focal_loss)
        self.log('val_dice_loss', dice_loss)
        self.log('val_loss', loss)

    def on_test_start(self):
        self.iou_scores = []

    def test_step(self, batch, batch_idx):
        for data_index in range(len(batch[-1])):
            data = [batch[data_item][data_index] for data_item in range(len(batch))]
            iou_score = self.model.forward_for_test(data, self.save_dir)
            self.iou_scores.append(iou_score)
        
    def on_test_end(self):
        plt.hist(self.iou_scores, bins=10, color='blue', edgecolor='black', alpha=0.7)
        plt.xlabel("iou value")
        plt.ylabel("Number of data")
        plt.title("Test set iou distribution")
        save_path = os.path.join(self.save_dir, 'test_iou_distribution')
        plt.savefig(save_path)
        plt.clf()


    def on_save_checkpoint(self, checkpoint):
        #self.unwatch_model()
        self.logger.experiment.unwatch(self.model)
        self.model.save(self.save_dir, self.stage)
        #self.watch_model()


    def watch_model(self):
        if not self.watching_model:
            self.watching_model = True 
            self.model = self.model.clone_model()
            self.logger.watch(self.model, log_freq=1)


    def unwatch_model(self):
        if self.watching_model:
            self.watching_model = False
            self.logger.experiment.unwatch(self.model)

    
if __name__ == '__main__':
    pass

        
