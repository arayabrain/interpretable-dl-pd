import wandb
from omegaconf import OmegaConf
from kfold_validation import run

def main():
    wandb.init()

    # load config
    args = OmegaConf.load("configs/config.yaml")

    # override with sweep params
    for k, v in wandb.config.items():
        args[k] = v

    run(args)

if __name__ == "__main__":
    main()