from Fine_tuning_programs.train import train
from Fine_tuning_programs.test import test

if __name__ == '__main__':
    # Get the config file direction 
    config_path = '/teamspace/studios/this_studio/Fine_tuning_SAM/config.yaml'

    # Do the train phase specified by the config file
    datamodule, model_module, trainer = train(config_path = config_path)

    # Test the model that was trained
    test(datamodule = datamodule,
        model_module = model_module,
        trainer = trainer)

    print("Done")
