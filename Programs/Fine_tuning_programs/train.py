import lightning.pytorch as L
import os
from pytorch_lightning.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
import yaml


def train_setup(config_path):
    # Load config file
    config_path = '/teamspace/studios/this_studio/Fine_tuning_SAM/config.yaml'
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Configure datamodule
    database_path = config['data_config']['database_path']
    splitting = config['data_config']['splitting']
    batch_size = config['data_config']['batch_size']
    debug_mode = config['data_config']['debug_mode']
    datamodule = Custom_Datamodule(database_path = database_path,
                                    splitting = splitting,
                                    batch_size = batch_size,
                                    debug_mode = debug_mode)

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

    # Configure loss
    focal_loss_gamma = config['loss_config']['focal_loss']['gamma']
    focal_loss_alpha = config['loss_config']['focal_loss']['alpha']
    focal_loss_weight = config['loss_config']['focal_loss']['weight']
    dice_loss_smooth = config['loss_config']['dice_loss']['smooth']
    dice_loss_weight = config['loss_config']['dice_loss']['weight']
    loss_function = Custom_loss(focal_loss_gamma = focal_loss_gamma,
                                focal_loss_alpha = focal_loss_alpha,
                                focal_loss_weight = focal_loss_weight,
                                dice_loss_smooth = dice_loss_smooth,
                                dice_loss_weight = dice_loss_weight)

    # Configure optimization
    optimization_configurator = Optimization_configurator(optimization_config  = config['optimization_config'])

    # Configure logging
    os.environ["WANDB_API_KEY"] = config['logging_config']['wandb_key']
    logger = WandbLogger(project = config['logging_config']['project_name'])

    # Configure saving
    os.makedirs(config['saving_config']['saving_folder_path'], exist_ok = True)
    save_folder_path = os.path.join(config['saving_config']['saving_folder_path'], f'{logger.experiment.name}')
    os.makedirs(save_folder_path, exist_ok = True)
    save_folder_path = os.path.join(save_folder_path, 'train_saves')
    os.makedirs(save_folder_path, exist_ok = True)

    # Save the model who gets the minimal validation loss
    val_loss_checkpoint_callback = ModelCheckpoint(
    monitor="val_loss",                             # Metric to monitor
    mode="min",                                     # Save the best model (minimize val_loss)
    save_top_k=1,                                   # Only keep the best model
    filename="best_val_loss_model",                 # Name of the checkpoint file
    dirpath = save_folder_path
)
    # Save the model who gets the minimal train loss
    train_loss_checkpoint_callback = ModelCheckpoint(
    monitor="train_loss",                           # Metric to monitor
    mode="min",                                     # Save the best model (minimize train_loss)
    save_top_k=1,                                   # Only keep the best model
    filename="best_train_loss_model",               # Name of the checkpoint file
    dirpath = save_folder_path
)

    # Configure trainer for train (Note that the test phase requires things already given to configure the trainer for the train phase. Hence, this trainer can bu used for the test phase as well)
    max_epochs = config['train_config']['max_epochs']
    trainer = L.Trainer(logger = logger,
                        log_every_n_steps = 1,
                        check_val_every_n_epoch = 1,
                        callbacks=[val_loss_checkpoint_callback, train_loss_checkpoint_callback],
                        max_epochs = max_epochs)


    model_module = Model_module(model = model,
                                            loss_function = loss_function,
                                            optimization_configurator = optimization_configurator,
                                            save_dir = save_folder_path)

    return datamodule, model_module, trainer

def train(datamodule = None, model_module = None, trainer =  None, config_path = None):
    if config_path is not None:
        datamodule, model_module, trainer = train_setup(config_path)

    # Do the train phase using lightning's framework
    trainer.fit(model = model_module, datamodule = datamodule)

    return datamodule, model_module, trainer


# __name__ == '__main__' will return True if the script is directly called from itself
# (aka if the script is run using the play button from a python editor while it is being edited)
if __name__ == '__main__':
    from Model.SAM_1_wrapper import SAM_1_wrapper
    from Data_pre_processing.datamodule import Custom_Datamodule
    from Model.model_module import Model_module 
    from Metrics.custom_loss import Custom_loss
    from Optimization.optimization_configurator import Optimization_configurator

    train(config_path = '/teamspace/studios/this_studio/Fine_tuning_SAM/config.yaml')
    

    print("Done")

# __name__ == '__main__' will return False if the script is not called from itself
# (aka if the script is run because it was imported in an other script using a command like
# "from train import *")
else:
    from .Model.SAM_1_wrapper import SAM_1_wrapper
    from .Data_pre_processing.datamodule import Custom_Datamodule
    from .Model.model_module import Model_module 
    from .Metrics.custom_loss import Custom_loss
    from .Optimization.optimization_configurator import Optimization_configurator
