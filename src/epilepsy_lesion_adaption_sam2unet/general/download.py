"""
Author: Paul Korte

This script contains functions for downloading the dataset from OpenNeuro
"""



import openneuro as on
from pathlib import Path
import shutil
from epilepsy_lesion_adaption_sam2unet.general.constants import DIR_DATA_UNPROCESSED, DATASET_ID, SNAPSHOT_TAG, URL_OPENNEURO
import epilepsy_lesion_adaption_sam2unet.general.constants as c
import datalad.api as dl
import urllib.request, zipfile


# I had some problems with the library openneuro-py
# Use function with caution at the moment the library
# seems to be buggy
def download_dataset(dir_path = DIR_DATA_UNPROCESSED, dataset_id = DATASET_ID, snapshot_tag=SNAPSHOT_TAG, reload=False) -> None:
    
    dir_path = Path(dir_path)
    dir_path.mkdir(exist_ok=True, parents=True)
    
    if any(dir_path.iterdir()) and not reload:

        print("Dataset already exists. If you want to load the dataset again set parameter: reload=True")
        return
    
    if reload:
        shutil.rmtree(dir_path)
        
    on.download(dataset=dataset_id, target_dir=dir_path, tag=snapshot_tag, max_concurrent_downloads=5, max_retries=40, verify_hash=True,)
    


# This function seems to be working without any problems but you need to have "git annex" installed
# If not installed you can install it on Ubuntu via:
# sudo apt-get update
# sudo apt-get install git-annex    
def download_dataset_datalad(dir_path = DIR_DATA_UNPROCESSED, api_endpoint=URL_OPENNEURO, dataset_id = DATASET_ID, reload=False) -> None:
    
    dir_path = Path(dir_path)
    dir_path.mkdir(exist_ok=True, parents=True)
    
    if any(dir_path.iterdir()) and not reload:

        print("Dataset already exists. If you want to reload the dataset, set parameter: reload=True")
        return
    
    if reload:
        shutil.rmtree(dir_path)
    
    dl.install(
        path=dir_path,
        source=f"{api_endpoint}{dataset_id}"
    )
     
    dl.get(path=dir_path, recursive=True)






if __name__ == "__main__":
    download_dataset_datalad(dir_path=c.DIR_DATA_EVAL_IDEAS_UNPROCESSED, dataset_id="ds005602")
