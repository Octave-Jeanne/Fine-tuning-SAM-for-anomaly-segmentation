import torch

class Mask_to_promt_transform():
    def __init__(self, x_point_number, y_point_number):
        self.x_point_number = x_point_number
        self.y_point_number = y_point_number

    def __call__(self, binary_mask):
        binary_mask = binary_mask.squeeze()
        _, x_size, y_size = binary_mask.size()

        x_sample_indexes = torch.linspace(0,x_size-1, steps=self.x_point_number, device = binary_mask.device).int()
        y_sample_indexes = torch.linspace(0,y_size-1, steps=self.y_point_number, device = binary_mask.device).int()
        
        prompt_points_values = binary_mask[0][x_sample_indexes,:].int()
        prompt_points_values = prompt_points_values[:, y_sample_indexes].int()
        prompt_points_values = torch.flatten(prompt_points_values).int()
        
        #prompt_points_x_coordinates = x_sample_indexes
        #for i in range(1,self.y_point_number):
        #    prompt_points_x_coordinates = torch.cat((prompt_points_x_coordinates, x_sample_indexes),0)
        #prompt_points_x_coordinates = torch.transpose(prompt_points_x_coordinates.unsqueeze(0),0,1)

        #y_sample_indexes = torch.transpose(y_sample_indexes.unsqueeze(0),0,1)
        #prompt_points_y_coordinates = y_sample_indexes
        #for i in  range(1,self.x_point_number):
        #    prompt_points_y_coordinates = torch.cat((prompt_points_y_coordinates, y_sample_indexes),1)
        #prompt_points_y_coordinates = prompt_points_y_coordinates.flatten(0)
        #prompt_points_y_coordinates = torch.transpose(prompt_points_y_coordinates.unsqueeze(0),0,1)

        #prompt_points_coordinates = torch.cat((prompt_points_x_coordinates,prompt_points_y_coordinates),1)

        x_sample_indexes = torch.transpose(x_sample_indexes.unsqueeze(0),0,1)
        prompt_points_x_coordinates = x_sample_indexes
        for i in  range(1,self.y_point_number):
            prompt_points_x_coordinates = torch.cat((prompt_points_x_coordinates, x_sample_indexes),1)
        prompt_points_x_coordinates = prompt_points_x_coordinates.flatten(0)
        prompt_points_x_coordinates = torch.transpose(prompt_points_x_coordinates.unsqueeze(0),0,1)


        prompt_points_y_coordinates = y_sample_indexes
        for i in range(1,self.x_point_number):
            prompt_points_y_coordinates = torch.cat((prompt_points_y_coordinates, y_sample_indexes),0)
        prompt_points_y_coordinates = torch.transpose(prompt_points_y_coordinates.unsqueeze(0),0,1)

        
        prompt_points_coordinates = torch.cat((prompt_points_x_coordinates,prompt_points_y_coordinates),1)
        

        

        return (prompt_points_coordinates.unsqueeze(0), prompt_points_values.unsqueeze(0))