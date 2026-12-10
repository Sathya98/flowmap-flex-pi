import os

import hydra
import torch
from omegaconf import DictConfig

from flexpi.runtime import run_training
from flexpi.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    # Diagnostic: FLEXPI_INIT_SEED=N seeds the global RNG before the model is built. The trainer seeds the data
    # order, the noise and the time pairs itself, but not the init of new parameters (the learned loss weights
    # start as random functions, the Δ path's inner layers are random): without this, two launches of one config
    # start from different loss weights, and so do the ranks of one launch until the first optimizer step.
    if os.environ.get("FLEXPI_INIT_SEED"):
        torch.manual_seed(int(os.environ["FLEXPI_INIT_SEED"]))
    run_training(cfg)


if __name__ == "__main__":
    main()
