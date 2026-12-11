"""
Author: Paul Korte
"""


from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from pathlib import Path
from epilepsy_lesion_adaption_sam2unet.general import constants as c






def subject_wise_split(summary_file: Path|str, test_size: float=0.2, resplit: float = False, col_name = "group", random_state = 55):
    """Applies a stratified subject wise split of thr training data.
    The assignment to either training or validation group is simply
    added to the subject wise metadata csv file generated during preprocessing.
    The function both saves the result into a csv file and returns the augmented
    dataframe.

    Parameters
    ----------
    summary_file : Path | str
        Path to subject wise metadata csv obtained during preprocessing
    test_size : float, optional
        Fraction of subjects assigned to the validation fold, by default 0.2
    resplit : float, optional
        If a split has been applied you can apply another by
        setting this function argument to True, by default False
    col_name : str, optional
        Name of the column that will be added to the csv file, by default "group"
    random_state : int, optional
        Random seed for the split function, by default 55

    Returns
    -------
    Dataframe
        Returns the dataframe containing the subject wise metadata including the
        created group assignment to either training or validation

    Raises
    ------
    ValueError
        If the column name passed to the function already exists and resplit
        argument is set to False
    """
    summary_file = Path(summary_file)
    df: pd.DataFrame = pd.read_csv(summary_file, sep=",")
    
    if resplit:
        if col_name in df.columns:
            df = df.drop([col_name], axis=1)
    
    if col_name in df.columns:
        raise ValueError(f"Apparently train/val-split was already conducted on this file!: {summary_file}")
    
    dummy_X: NDArray = np.arange(len(df))
    # Has mask is equivalent to has lesion (only patients with a lesion have mask)
    y: NDArray = df["has_mask"].to_numpy().astype(np.int8)
    
    splitter = StratifiedShuffleSplit(1, test_size=test_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(dummy_X, y))

    # Dictionary maps from the subject_id to the split group (either training set or validation)
    train_idx_mapper = {df.iloc[i]["subject_id"]: "train" for i in train_idx}
    val_idx_mapper   = {df.iloc[i]["subject_id"]: "val"   for i in val_idx}
    
    mapper = train_idx_mapper | val_idx_mapper
    
    df[col_name] = df["subject_id"].map(mapper)
    
    df.to_csv(summary_file, sep=",", index=False)
    
    return df

# Hyperparameter optim: 133
# random states: 55, 44, 33, 22, 11
if __name__ == "__main__":
    subject_wise_split(summary_file=c.PATH_METADATA_SUBJECTS, test_size=0.2, resplit=True, col_name="group_4", random_state=11)
    