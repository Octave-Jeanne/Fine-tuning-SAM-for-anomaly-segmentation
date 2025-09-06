import lightning as L
from torch.utils.data import random_split, DataLoader
import torch
import numpy as np
import importlib
import os

current_directory = __name__
current_directory = current_directory.strip('__main__')
current_directory = current_directory.strip('datamodule')

Custom_dataset = importlib.import_module(current_directory+'Custom_dataset')
Custom_subset = importlib.import_module(current_directory+'Custom_subset')


class Custom_Datamodule(L.LightningDataModule):
    def __init__(self, database_path, splitting, batch_size, debug_mode = False):
        super().__init__()
        self.database_path = database_path
        self.splitting = splitting
        self.batch_size = batch_size

        self.available_cpus = os.cpu_count()

        #Debug mode is a use mode where we only use a small part of the database
        #It is used to have fast prediction steps so the training code can be debugged
        self.debug_mode = debug_mode





    #Get the full database
    def prepare_data(self):
        #Get the database and put in a "torch.utils.data" dataset object
        self.full_dataset = Custom_dataset.Custom_dataset(self.database_path, debug_mode = self.debug_mode)

    #Pre-process the datas
    def setup(self, stage):
        #Split the full dataset into the train, validation and test sets
        #splitting is a list organized by [validation_ratio, test_ratio]
        
        
        validation_set_size = self.splitting[0]
        test_set_size = self.splitting[1]
        train_set_size = 1 - validation_set_size - test_set_size


        train_set, validation_set, test_set = random_split(
    self.full_dataset, [train_set_size, validation_set_size, test_set_size], 
    generator=torch.Generator().manual_seed(42)) 

        #Get the standardisation features from the train_set
        train_set_total_element_number = torch.tensor(0, dtype = torch.float32)
        train_set_image_sum = torch.tensor(0, dtype = torch.float32)
        train_set_image_sum_squared = torch.tensor(0, dtype = torch.float32)

        for data in train_set:
            #image_tensor = data["input"]["image"]
            #image_tensor = data[0]["image"]
            image_tensor = data[0][0]
            train_set_total_element_number += image_tensor.numel()
            train_set_image_sum += image_tensor.sum()
            train_set_image_sum_squared += (image_tensor**2).sum()

        train_set_mean = train_set_image_sum/train_set_total_element_number
        train_set_std = (train_set_image_sum_squared/train_set_total_element_number - (train_set_image_sum/train_set_total_element_number)**2)**0.5

        #Create the subsets with the pre-processing
        #Since the image was initially a grey image, the RGB means and stds are the same

        self.train_set = Custom_subset.Custom_subset(subset = train_set,
                                                    R_mean = train_set_mean,
                                                    G_mean = train_set_mean,
                                                    B_mean = train_set_mean,
                                                    R_std = train_set_std,
                                                    G_std = train_set_std,
                                                    B_std = train_set_std)

        self.validation_set = Custom_subset.Custom_subset(subset = validation_set,
                                                        R_mean = train_set_mean,
                                                        G_mean = train_set_mean,
                                                        B_mean = train_set_mean,
                                                        R_std = train_set_std,
                                                        G_std = train_set_std,
                                                        B_std = train_set_std)

        self.test_set = Custom_subset.Custom_subset(subset = test_set,
                                                    R_mean = train_set_mean,
                                                    G_mean = train_set_mean,
                                                    B_mean = train_set_mean,
                                                    R_std = train_set_std,
                                                    G_std = train_set_std,
                                                    B_std = train_set_std)


        
            

    
    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size = self.batch_size, num_workers = self.available_cpus - 1)

    def val_dataloader(self):
        return DataLoader(self.validation_set, batch_size = self.batch_size, num_workers = self.available_cpus - 1)

    def test_dataloader(self):
        return DataLoader(self.test_set, batch_size = self.batch_size, num_workers = self.available_cpus - 1)


if __name__ == '__main__':
    database_path = '/teamspace/studios/this_studio/Armand_Valentine/tout_sauf_csv'
    splitting = [0.1, 0.1]
    batch_size = 3
    datamodule = Custom_Datamodule(database_path, splitting, batch_size)
    datamodule.prepare_data()
    datamodule.setup('')


    print("Done")