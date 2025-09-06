from torch.utils.data import Dataset
import os
from PIL import Image
from torchvision import transforms
import torch
import numpy as np

import importlib

current_directory = __name__
current_directory = current_directory.strip('__main__')
current_directory = current_directory.strip('Custom_dataset')

Custom_transforms = importlib.import_module(current_directory+'Custom_transforms')


#Custom dataset for the datas
class Custom_dataset(Dataset):
    def __init__(self, database_path, x_point_number = 31, y_point_number = 31, sam_x_expected_size = 1024, sam_y_expected_size = 1024, debug_mode = False):
        super().__init__()
        #Debug mode is a use mode where we only use a small part of the database
        #It is used to have fast prediction steps so the training code can be debugged
        self.get_datas(database_path, debug_mode)

        #Image pre-processing
        self.image_transforms =  transforms.Compose([
    transforms.ToTensor(), 
    Custom_transforms.Grey_to_RGB_transform()                                         #Convert the image to a tensor
])
        #Mask pre-processing
        self.mask_transforms = transforms.Compose([
                                                            transforms.ToTensor(),
                                                            #Custom_transforms.Mask_to_binary_transform(), #Convert the float mask to a binary mask
                                                            Custom_transforms.Grey_to_RGB_transform()
])
    

    def __len__(self):
        return len(self.data_names)

    def __getitem__(self, idx):
        image = Image.open(self.images_paths[idx])
        mask = Image.open(self.masks_paths[idx])
        name = self.data_names[idx]

        
        prediction_input = self.image_transforms(image)
        theoretical_mask = self.mask_transforms(mask)

        return [prediction_input, theoretical_mask, name]
        


    def get_datas(self, database_path, debug_mode):
        self.masks_paths = []
        self.images_paths = []
        self.data_names = []

        if debug_mode:
            count = 0

        for data_folder_name in os.listdir(database_path):
            if debug_mode:
                count += 1
                if count > 10:
                    return
            

            data_folder_path = os.path.join(database_path, data_folder_name)
            image_path = ''
            mask_path = ''
            
            if os.path.isdir(data_folder_path):
                for datafile_name in os.listdir(data_folder_path):
                    if datafile_name.endswith(".jpg"):

                        if 'Melting' in datafile_name:
                            image_path = os.path.join(data_folder_path, datafile_name)

                        elif datafile_name.endswith('Visible_Mask.jpg'):
                            mask_path = os.path.join(data_folder_path, datafile_name)

                if len(image_path)==0 or len(mask_path) ==0:
                    print(f'No valid image pair found in {data_folder_path}\nThis data will not be taken into account.')
                    
                else:
                    self.masks_paths.append(mask_path)
                    self.images_paths.append(image_path)
                    self.data_names.append(data_folder_name)

            else:
                print(f'{data_folder_path} is not recognized as a valid data folder.\nHence, it will not be taken into account')

        


                




        



