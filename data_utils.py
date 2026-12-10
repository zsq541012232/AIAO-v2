# -*- coding: utf-8 -*-
from datasets import (HartmannDataset, HartmannSimDataset, Log1pTransform,
                      ZernikeDataset,
                      get_zernike_indices as get_indices_from_dir,
                      load_slope_labels, load_zernike_coeffs,
                      split_hartmann_dataset, split_zernike_dataset)

#: 旧代码按任务不同调用 split_dataset，这里按数据目录内容自动判断
def split_dataset(data_dir, test_size=0.1, val_size=0.1):
    import glob
    import os
    if glob.glob(os.path.join(data_dir, "HSSlop*.txt")):
        return split_hartmann_dataset(data_dir, test_size, val_size)
    return split_zernike_dataset(data_dir, test_size, val_size)


__all__ = ["Log1pTransform", "ZernikeDataset",
           "HartmannDataset", "HartmannSimDataset",
           "get_indices_from_dir", "load_zernike_coeffs", "load_slope_labels",
           "split_dataset"]
