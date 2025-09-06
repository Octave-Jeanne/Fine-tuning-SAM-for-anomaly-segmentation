import torch
from torch import nn
from segment_anything import sam_model_registry
from .adaptation_transforms import Mask_to_promt_transform
from torchvision import transforms
from torch.nn.functional import threshold, normalize
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

class SAM_1_wrapper(nn.Module):
    def __init__(self, checkpoint_path, checkpoint_from_sam_registry = True, x_prompt_point_number = 31, y_prompt_point_number = 31, sam_x_expected_size = 1024, sam_y_expected_size = 1024):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self.x_prompt_point_number = x_prompt_point_number
        self.y_prompt_point_number = y_prompt_point_number
        self.sam_x_expected_size = sam_x_expected_size
        self.sam_y_expected_size = sam_y_expected_size

        if checkpoint_from_sam_registry:
            self.sam = sam_model_registry["vit_h"](checkpoint = checkpoint_path)
        else:
            self.sam = torch.load(checkpoint_path, map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

        self.mask_to_prompt = Mask_to_promt_transform(x_prompt_point_number, y_prompt_point_number)

        self.compatible_size_transform =  transforms.Compose([
    transforms.Resize((sam_x_expected_size, sam_y_expected_size))
    ])

        self.sam_input_size = (sam_x_expected_size, sam_y_expected_size)


    def adapt_data(self, data):
        prediction_input, theoretical_mask, name = data
        _ , original_height, original_width = prediction_input.size()

        original_size = (original_height, original_width)
        input_size = self.sam_input_size

        resized_prediction_input = self.compatible_size_transform(prediction_input)
        resized_theoretical_mask = self.compatible_size_transform(theoretical_mask)

        prompt_points = self.mask_to_prompt(resized_theoretical_mask)

        return resized_prediction_input, prompt_points, original_size, input_size

    def forward(self, data):
        resized_prediction_input, prompt_points, original_size, input_size = self.adapt_data(data)
        
        with torch.no_grad():
            # Encode the input image
            image_embedding = self.sam.image_encoder(resized_prediction_input.unsqueeze(0))

            # Encode the input prompt
            sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
                                                    points = prompt_points,
                                                    boxes = None,
                                                    masks = None)
               

        with torch.enable_grad():
            low_res_masks, iou_predictions = self.sam.mask_decoder(
                                                                    image_embeddings = image_embedding,
                                                                    image_pe = self.sam.prompt_encoder.get_dense_pe(),
                                                                    sparse_prompt_embeddings = sparse_embeddings,
                                                                    dense_prompt_embeddings = dense_embeddings,
                                                                    multimask_output = False,
                                                                    )

            upscaled_masks = self.sam.postprocess_masks(low_res_masks, input_size, original_size)
            #segmentation_masks = normalize(threshold(upscaled_masks, 0.0, 0))

        return upscaled_masks


    #@torch.no_grad()
    #def fast_forward(self, data):
    #    resized_prediction_input, prompt_points, original_size, input_size = self.adapt_data(data)

        # Encode the input image
        #image_embedding = self.sam.image_encoder(resized_prediction_input.unsqueeze(0))

        # Encode the input prompt
        #sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
        #                                        points = prompt_points,
        #                                        boxes = None,
        #                                        masks = None)
            

        #low_res_masks, iou_predictions = self.sam.mask_decoder(
        #                                                        image_embeddings = image_embedding,
        #                                                        image_pe = self.sam.prompt_encoder.get_dense_pe(),
        #                                                        sparse_prompt_embeddings = sparse_embeddings,
        #                                                        dense_prompt_embeddings = dense_embeddings,
        #                                                        multimask_output = False,
        #                                                        )

        #upscaled_masks = self.sam.postprocess_masks(low_res_masks, input_size, original_size)

        #return upscaled_masks

    def forward_for_test(self, data, save_folder_path):
        resized_prediction_input, prompt_points, original_size, input_size = self.adapt_data(data)

        with torch.no_grad():
            # Encode the input image
            image_embedding = self.sam.image_encoder(resized_prediction_input.unsqueeze(0))

            # Encode the input prompt
            sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
                                                    points = prompt_points,
                                                    boxes = None,
                                                    masks = None)
               

            low_res_masks, iou_predictions = self.sam.mask_decoder(
                                                                    image_embeddings = image_embedding,
                                                                    image_pe = self.sam.prompt_encoder.get_dense_pe(),
                                                                    sparse_prompt_embeddings = sparse_embeddings,
                                                                    dense_prompt_embeddings = dense_embeddings,
                                                                    multimask_output = False,
                                                                    )

            upscaled_masks = self.sam.postprocess_masks(low_res_masks, input_size, original_size)

        prediction_input, theoretical_mask, name = data

        iou_score = self.compute_iou(upscaled_masks, theoretical_mask)

        if iou_score < 0.3 or iou_score > 0.9:
            
                
            print(f"Prédiction avec un IoU de {iou_score} détectée : {name}")
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))  # 1 ligne, 3 colonnes
            
            # Premier sous-graphe (image avec annotations)
            axes[0].imshow(resized_prediction_input.cpu().numpy().transpose(1, 2, 0))
            self.plot_prompt(resized_prediction_input, prompt_points, axes[0])
            axes[0].axis('off')
            axes[0].set_title(f'{name}')  # Utiliser le nom de la pièce
            

            # Deuxième sous-graphe (image avec annotations)
            axes[1].imshow(theoretical_mask.cpu().numpy().transpose(1, 2, 0))
            axes[1].axis('off')
            axes[1].set_title('Ground truth mask')
            
            # Troisième sous-graphe (image avec annotations)
            axes[2].imshow(prediction_input.cpu().numpy().transpose(1, 2, 0))
            self.plot_mask(upscaled_masks, axes[2])
            axes[2].axis('off')
            axes[2].set_title('SAM Mask')
            
            plt.tight_layout()
            plt.subplots_adjust(top=0.80)  # Ajouter de l'espace en haut pour le score IoU

    # Ajouter le score IoU en haut de l'image complète
            fig.text(0.5, 0.95, f'IoU score : {iou_score:.4f}', ha='center', fontsize=12)
            # Ajuster manuellement l'espace pour éviter la coupure des titres
            #plt.subplots_adjust(top=0.85)  # Ajuste l'espace en haut pour que les titres ne soient pas coupés
            save_path = os.path.join(save_folder_path, f'iou_{iou_score}_{name}.png')
            plt.savefig(save_path)
            plt.close()

        return iou_score


    def plot_mask(self, mask, axis, mask_color = np.random.random(3)):
        boolean_mask = (mask > 0).squeeze()
        
        axis.set_autoscale_on(False)
        boolean_mask = boolean_mask.cpu().numpy()

        # Convertir le mask en image binaire
        img = np.ones((boolean_mask.shape[0], boolean_mask.shape[1], 4))
        img[:, :, 3] = 0

        # Random RGB color creation
        color_mask = np.concatenate([mask_color, [0.5]])
        img[boolean_mask] = color_mask 
        contours, _ = cv2.findContours(boolean_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
        # Lissage des contours
        contours = [cv2.approxPolyDP(contour, epsilon=0.01 * cv2.arcLength(contour, True), closed=True) for contour in contours]
        cv2.drawContours(img, contours, -1, (0, 0, 1, 0.4), thickness=1) 
        
        axis.imshow(img)

    def plot_prompt(self, resized_prediction_input, prompt_points, axis):
        coordinates, foreground_labels = prompt_points
        #coordinates = coordinates.squeeze()
        #foreground_labels = foreground_labels.squeeze()

        #foreground_coordinates = coordinates[foreground_labels==1]
        #foreground_points_mask = -torch.ones((resized_prediction_input.size()[-2], resized_prediction_input.size()[-1]))
        #foreground_points_mask[foreground_coordinates[:,0], foreground_coordinates[:,1]] = 1

        #self.plot_mask(foreground_points_mask.unsqueeze(0).unsqueeze(0), axis, mask_color = np.array([0,0.9,0]))


        #background_labels = (foreground_labels == 0).int()
        #background_coordinates = coordinates[background_labels==1]
        #background_points_mask = -torch.ones((resized_prediction_input.size()[-2], resized_prediction_input.size()[-1]))
        #background_points_mask[background_coordinates[:,0], background_coordinates[:,1]] = 1

        #self.plot_mask(background_points_mask.unsqueeze(0).unsqueeze(0), axis, mask_color = np.array([0.9,0,0]))

       
        # Iterate over the coordinates and labels to draw the dots
        for i in range(foreground_labels.shape[1]):
            if foreground_labels[0, i] == 0:
                dot_color = "red"
            else:
                dot_color = "green"
            
            # Draw a dot at each specified coordinate
            y, x = coordinates[0, i]  # (y, x) to match image coordinates
            dot_radius = 5
            axis.add_patch(plt.Circle((x, y), dot_radius, color=dot_color, fill=True))

        


    def compute_iou(self, predicted_mask, ground_truth_mask):
        hard_predicted_mask = (predicted_mask>0).int()
        intersection = torch.sum(hard_predicted_mask * ground_truth_mask)
        union = torch.sum(hard_predicted_mask + ground_truth_mask) - intersection
        iou = intersection / union
        return iou.item()


    def save(self, save_dir, stage):
        save_path = os.path.join(save_dir, f'best_{stage}.pth')
        torch.save(self.sam, save_path)

    def clone_model(self):
        # Create a default SAM_1_wrapper
        clone = SAM_1_wrapper(checkpoint_path = self.checkpoint_path,
                                x_prompt_point_number = self.x_prompt_point_number,
                                y_prompt_point_number = self.y_prompt_point_number,
                                sam_x_expected_size = self.sam_x_expected_size,
                                sam_y_expected_size = self.sam_y_expected_size)

        # Modify the clone to have the same properties as self
        clone.load_state_dict(self.state_dict())
        return clone
