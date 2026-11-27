from omegaconf import DictConfig, OmegaConf
import logging
import os
import subprocess
import hydra

# set level logging
logging.basicConfig(level=logging.INFO)


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="download",
)
def download(cfg: DictConfig) -> None:
    OmegaConf.set_struct(cfg, False)
    logging.info(f"Downloading {cfg.dataset_name}")
    local_dir = os.path.join(cfg.data.root_dir, cfg.dataset_name)

    download_cmd = [
        "huggingface-cli",
        "download",
        "bop-benchmark/datasets",
        "--include",
        f"{cfg.dataset_name}/*train_pbr*",
        "--local-dir",
        str(cfg.data.root_dir),
        "--repo-type=dataset",
    ]
    logging.info(f"Running {' '.join(download_cmd)}")
    subprocess.run(download_cmd, check=True)
    logging.info(f"Dataset downloaded to {local_dir}")

    # if zip files are split into z01, z02, ... parts, merge them first
    files = os.listdir(local_dir)
    z01_files = [f for f in files if f.endswith(".z01")]
    if z01_files:
        logging.info("Merging zip files...")
        name = z01_files[0].rsplit(".", 1)[0]
        src_zip = os.path.join(local_dir, f"{name}.zip")
        zip_to_extract = os.path.join(local_dir, f"{name}_all.zip")
        subprocess.run(["zip", "-s0", src_zip, "--out", zip_to_extract], check=True)
        logging.info("Merging done")
        if os.path.exists(src_zip):
            os.remove(src_zip)
            logging.info(f"Removed {src_zip}")
        zip_files = [zip_to_extract]
    else:
        zip_files = [os.path.join(local_dir, f) for f in sorted(files) if f.endswith(".zip")]

    if not zip_files:
        raise FileNotFoundError(f"未在 {local_dir} 找到任何可解压的 zip 文件")

    for zip_path in zip_files:
        logging.info(f"Extracting {zip_path} -> {local_dir}")
        subprocess.run(["unzip", "-o", zip_path, "-d", local_dir], check=True)
    logging.info(f"Dataset downloaded to {local_dir}")


if __name__ == "__main__":
    download()
