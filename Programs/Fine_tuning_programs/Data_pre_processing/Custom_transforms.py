import torch
import numpy as np


class Mask_to_binary_transform():
    def __init__(self):
        pass

    def __call__(self, mask):
        #All values above 255/2 are taken as 1 the other are taken as 0
        binary_mask = (mask > 255/2).int()
        
        return binary_mask


class Grey_to_RGB_transform():
    def __init__(self):
        pass

    def __call__(self, image):
        image = image.squeeze()
        RGB_image = image.repeat(3,1,1)
        return RGB_image


