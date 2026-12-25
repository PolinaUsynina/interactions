import os

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler, StandardScaler

FEATURES = ['F10.7', 'LST_sin', 'LST_cos',
            'SML', 'SMU', 'SMR', 'sin_z2', 'day_sin', 'day_cos', 'VTEC', 'F10.7_lag81', 'F10.7_lag27']       
TARGET = 'target3'
PULSAR_COLS = ['RM_real', TARGET]


class TrainDataset(Dataset):
    def __init__(self, config, mode='train', feature_scaler=None, target_scaler=None):
        super().__init__()
        self.config = config
        
        self.mode = mode
              
        ## train list
        self.file_list = self.config['train'] if (mode == 'train') else self.config[mode]
        if isinstance(self.file_list, str):
            self.file_list = [self.file_list]
            
        self.dataset = self._read_csv(self.file_list)
        ###
        
        ###  SCALING   ###
        if feature_scaler is None:
            # mode == 'train' -> fit + transform
            self.feature_scaler = RobustScaler().fit(
                self.dataset[FEATURES].to_numpy())
            self.target_scaler = StandardScaler().fit(
                self.dataset[[TARGET]].to_numpy())
        else:
            # val/test -> transform only, parameters from train
            self.feature_scaler = feature_scaler
            self.target_scaler = target_scaler

        self.dataset[FEATURES] = self.feature_scaler.transform(
            self.dataset[FEATURES].to_numpy())
        self.dataset[[TARGET]] = self.target_scaler.transform(
            self.dataset[[TARGET]].to_numpy())
            
        self.pulsar_arr = self.dataset[PULSAR_COLS].to_numpy(dtype=np.float32, copy=True)
        self.feat_arr   = self.dataset[FEATURES].to_numpy(dtype=np.float32, copy=True)

        aug = self.config.get('augmentation', {})
        self.target_noise = float(aug.get('target_noise', 0.05))
        self.feat_noise   = float(aug.get('feat_noise', 0.3))
        self.n_feat = self.feat_arr.shape[1]
        

    #def _read_csv(self, csv_path):
    #    df = pd.read_csv(csv_path, sep=' ')
    #    return df
    
    def _read_csv(self, csv_paths):
        dfs = []
        for path in csv_paths:
            full_path = os.path.join(self.config["data_path"], path)
            df = pd.read_csv(full_path, sep=' ')
            dfs.append(df)
        
        merged_df = pd.concat(dfs, axis=0, ignore_index=True)
        return merged_df

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if self.mode == 'train':
            pulsar = self.pulsar_arr[idx].copy()
            pulsar[1] += np.float32(self.target_noise * np.random.standard_normal())

            noise = np.random.standard_normal(self.n_feat).astype(np.float32)
            noise *= self.feat_noise
            features = self.feat_arr[idx] + noise
        else:
            pulsar = self.pulsar_arr[idx]
            features = self.feat_arr[idx]

        return {
            'features':    torch.from_numpy(features),   
            'pulsar_data': torch.from_numpy(pulsar),     
            'idx':         torch.as_tensor(idx, dtype=torch.long),
        }
            


def collate_fn(batch):
    features = torch.stack([b['features'] for b in batch], dim=0)
    pulsar_data = torch.stack([b['pulsar_data'] for b in batch], dim=0)
    return features, pulsar_data


def get_train_dl_ds(
        config,
        mode='train',
        feature_scaler=None,
        target_scaler=None,
):
    dataset = TrainDataset(
        config, mode=mode,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )

    dataloader = DataLoader(
        dataset,
        shuffle=(mode == "train"),
        collate_fn=collate_fn,
        **config['dataloader']
    )

    return dataloader, dataset
