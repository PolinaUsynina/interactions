#!/usr/bin/env python3
import argparse
import os
import shutil
import sys

import yaml
from lightning.pytorch import seed_everything, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.utilities import rank_zero_only

from datasets.train import get_train_dl_ds
from pl_models import TrainPipeline


def load_config(config_path):
    with open(config_path, 'r') as input_file:
        config = yaml.safe_load(input_file)
    return config


@rank_zero_only
def check_dir(dirname):
    if not os.path.exists(dirname):
        return

    print(f"Save directory - {dirname} exists")
    print("Ignore: Yes[y], No[n]")
    ans = input().lower()
    if ans == 'y':
        shutil.rmtree(dirname)
        return

    raise ValueError("Tried to log experiment into existing directory")


def parse_args(args):
    parser = argparse.ArgumentParser(description='Template for training networks with pytorch lightning.')
    parser.add_argument('config', help='path to yaml config file', default='configs/train.yaml')
    return parser.parse_args(args)



def train(config=None, callbacks=None, enable_checkpointing=True,
          logger=True, skip_dir_check=False):
    seed_everything(42)

    # --- CLI-режим (как было) ---
    if config is None or isinstance(config, str):
        if config is None:
            args = parse_args(sys.argv[1:])
            config_path = args.config
        else:
            config_path = config
        config = load_config(config_path)

    config['save_path'] = os.path.join(
        config['exp_path'], config['project'], config['exp_name']
    )

    if not skip_dir_check:
        check_dir(config['save_path'])
    os.makedirs(config['save_path'], exist_ok=True)

    tensorboard_logger = (
        TensorBoardLogger(config['save_path'], name='metrics')
        if logger else False
    )

    train_loader, train_ds = get_train_dl_ds(config, mode='train')
    val_loader, _ = get_train_dl_ds(
        config, mode="val",
        feature_scaler=train_ds.feature_scaler,
        target_scaler=train_ds.target_scaler,
    )

    model = TrainPipeline(
        config=config, train_loader=train_loader, val_loader=val_loader
    )

    all_callbacks = list(callbacks or [])
    if logger:
        all_callbacks.append(LearningRateMonitor(logging_interval='epoch'))

    checkpoint_callback = None
    if enable_checkpointing:
        checkpoint_callback = ModelCheckpoint(
            dirpath=config['save_path'],
            save_last=True,
            every_n_epochs=1,
            save_top_k=1,
            save_weights_only=False,
            save_on_train_epoch_end=False,
            **config['checkpoint'],
        )
        all_callbacks.append(checkpoint_callback)

    trainer = Trainer(
        callbacks=all_callbacks,
        logger=tensorboard_logger,
        enable_checkpointing=enable_checkpointing,
        **config['trainer'],
    )
    trainer.fit(model)

    # --- ВОЗВРАТ МЕТРИКИ ---
    monitor = config['checkpoint']['monitor']
    if checkpoint_callback is not None and checkpoint_callback.best_model_score is not None:
        return float(checkpoint_callback.best_model_score)
        
    for cb in all_callbacks:
        if isinstance(cb, EarlyStopping) and cb.best_score is not None:
            return float(cb.best_score)
            
    if monitor in trainer.callback_metrics:
        return float(trainer.callback_metrics[monitor])
    raise RuntimeError(
        f"Metric '{monitor}' not found. "
        f"Available: {list(trainer.callback_metrics.keys())}"
    )