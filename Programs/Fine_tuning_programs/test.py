# Standard python modules imports (the custom modules import will be done below
# because the import command depends on from where the script file is called)
import os
from pytorch_lightning.loggers import WandbLogger
from segment_anything.modeling.sam import Sam
import lightning.pytorch as L
import yaml

def test_setup(config_path):
    #Load config from config file
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Configure datamodule
    database_path = config['data_config']['database_path']
    splitting = config['data_config']['splitting']
    batch_size = config['data_config']['batch_size']
    debug_mode = config['data_config']['debug_mode']
    datamodule = Custom_Datamodule(database_path, splitting, batch_size, debug_mode = debug_mode)

    # Configure logging
    os.environ["WANDB_API_KEY"] = config['logging_config']['wandb_key']
    logger = WandbLogger(project = config['logging_config']['project_name'])

    # Configure saving direction
    save_folder_path = config['saving_config']['saving_folder_path']
    os.makedirs(save_folder_path, exist_ok = True)
    save_folder_path = os.path.join(save_folder_path, f'{logger.experiment.name}')
    os.makedirs(save_folder_path, exist_ok = True)
    save_folder_path = os.path.join(save_folder_path, 'test_saves')
    os.makedirs(save_folder_path, exist_ok = True)

    # Configure model
    checkpoint_path = config['model_config']['sam_checkpoint']
    checkpoint_from_sam_registry = config['model_config']['checkpoint_from_sam_registry']
    sam_version = config['model_config']['sam_version']

    if sam_version == "SAM_1":
        model = SAM_1_wrapper(checkpoint_path = checkpoint_path,
                            checkpoint_from_sam_registry = checkpoint_from_sam_registry)

    #################################################
    # Add more "if" if there more sam variant to test
    #################################################

    # Configure model_module for test ( /!\ this module will not be able to be used for training)
    model_module = Model_module(model = model,
                                save_dir = save_folder_path)

    # Configure trainer for test
    trainer = L.Trainer(logger = logger, log_every_n_steps = 1)

    return datamodule, model_module, trainer



def test(datamodule = None, model_module = None, trainer =  None, config_path = None):
    # For testing a model checkpoint directly without training it first
    if config_path is not None:
        datamodule, model_module, trainer = test_setup(config_path)

    # For testing a model that was trained
    else:
        # Reconfigure the save folder path of the model_module
        save_folder_path = os.path.relpath(model_module.save_dir, 'train_saves')
        save_folder_path = os.path.join(save_folder_path, 'test_saves')
        os.makedirs(save_folder_path, exist_ok = True)
        model_module.save_dir = save_folder_path
         
    
    # Do the test phase using lightning's framework
    # See tutorial at : https://lightning.ai/docs/pytorch/stable/common/evaluation_intermediate.html
    # See doc at : https://lightning.ai/docs/pytorch/stable/common/trainer.html
    
    trainer.test(model = model_module, datamodule = datamodule)

# __name__ == '__main__' will return True if the script is directly called from itself
# (aka if the script is run using the play button from a python editor while it is being edited)
if __name__ == '__main__':
    # Import custom objects
    from Model.SAM_1_wrapper import SAM_1_wrapper
    from Data_pre_processing.datamodule import Custom_Datamodule
    from Model.model_module import Model_module
    

    #test(config_path = '/teamspace/studios/this_studio/Fine_tuning_SAM/config.yaml')
    test(config_path = '/teamspace/studios/this_studio/Fine_tuning_SAM/config_default_sam.yaml')

    print("Done")

# __name__ == '__main__' will return False if the script is not called from itself
# (aka if the script is run because it was imported in an other script using a command like
# "from test import *")
else:
    # Import custom objects but considering that this file was called from an other file
    from .Model.SAM_1_wrapper import SAM_1_wrapper
    from .Data_pre_processing.datamodule import Custom_Datamodule
    from .Model.model_module import Model_module
    


    