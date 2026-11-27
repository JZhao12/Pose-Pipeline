from omegaconf import DictConfig, OmegaConf
import logging
import os
import os.path as osp
import subprocess
import hydra

# set level logging
logging.basicConfig(level=logging.INFO)


def run_download(config: DictConfig) -> None:
    local_dir = os.path.join(config.data.root_dir, config.dataset_name)
    logging.info(f"Saving dataset to {local_dir}")

    download_cmd = [
        "huggingface-cli",
        "download",
        f"bop-benchmark/{config.dataset_name}",
        "--exclude",
        "*train_pbr*",
        "--local-dir",
        local_dir,
        "--repo-type=dataset",
    ]
    logging.info(f"Running {' '.join(download_cmd)}")
    subprocess.run(download_cmd, check=True)
    logging.info(f"Dataset downloaded to {local_dir}")

    # unzip the dataset with env propagated cleanly to child shell
    env = os.environ.copy()
    env["LOCAL_DIR"] = str(config.data.root_dir)
    env["NAME"] = str(config.dataset_name)
    script_path = osp.join(osp.dirname(osp.realpath(__file__)), "extract_bop.sh")
    unzip_cmd = ["bash", script_path]
    logging.info(f"Running {' '.join(unzip_cmd)}")
    subprocess.run(unzip_cmd, env=env, check=True)
    logging.info("Dataset extracted")


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="download",
)
def download(cfg: DictConfig) -> None:
    OmegaConf.set_struct(cfg, False)
    run_download(cfg)


if __name__ == "__main__":
    download()
