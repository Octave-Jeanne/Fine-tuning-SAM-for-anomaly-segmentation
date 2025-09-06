from torch.utils.data import Subset
from torchvision import transforms


class Custom_subset(Subset):
    def __init__(self, subset, R_mean, G_mean, B_mean, R_std, G_std, B_std):
        super().__init__(subset.dataset, subset.indices)
        
        #Image pre-processing
        self.image_normalisation =  transforms.Compose([                                      
    transforms.Normalize(mean=[R_mean, G_mean, B_mean], std=[R_std, G_std, B_std])        # Standardisation on the train set properties
])
        
    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        
        #data["input"]["image"] = self.image_normalisation(data["input"]["image"])
        #data[0]["image"] = self.image_normalisation(data[0]["image"])
        data[0] = self.image_normalisation(data[0])

        return data