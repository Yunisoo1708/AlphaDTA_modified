import os
import subprocess
import sys
sys.path.insert(0,os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import json
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from models.AlphaDTA import create_AlphaDTA, AlphaDTA
from utils.dataset import AffinityDataset, collate_fn
from utils.util import (set_random_seed, 
                  compute_metrics, 
                  pad_pairformer_embeddings_to_device)
from preprocess.preprocess_pt import main
import inspect
import pickle

HERE = Path(__file__).parent
Model_root = HERE/'checkpoints'/'alphadta'/'cleansplit'
Dataset_root = HERE/'tests'/'sample_data'/'SAMPLE'
device = 'mps' if torch.backends.mps.is_available() else 'cpu'


def load_model(model_path, config, device=torch.device('cpu')):
    checkpoint = torch.load(model_path, map_location=device) #Returns a dictionary. Make sure to check what it encodes
    model = create_AlphaDTA()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model

def processing_data():
    cmd = [sys.executable, str(HERE/'preprocess'/'preprocess_pt.py'), '--dataset_root', str(Dataset_root)] #sys.executable makes the child process that use the same Python as predict.py
    subprocess.run(cmd, check=True) #Check=True to stop the program when it hits error. Otherwise, it continues silently.

def run_prediction(model, emb_dataset: str, non_AF3_csv: str, root_bg: str, consider_structure:bool=True):
    samples = [torch.load(file) for file in Path(emb_dataset).iterdir()]
    single_emb = torch.cat([f['single'] for f in samples]) #Returns [B, T, dim] tensor
    pair_emb = torch.cat([f['pair'] for f in samples]) #Returns [B, T, T, dim] tensor

    df = pd.read_csv(non_AF3_csv)
    token_length = torch.tensor(df['total_length'])
    protein_length = torch.tensor(df['protein_length'])

    if consider_structure: 
        with open(f"{root_bg}/keys.bin", "rb") as f: #Using pickle to read .bin file
            keys =pickle.load(f)
        with open(f"{root_bg}/g.bin", "rb") as f:
            g = pickle.load(f)
        with open(f"{root_bg}/g3.bin", "rb") as f:
            g3 = pickle.load(f)

        affinity = model(g, g3, single_emb, pair_emb, token_length, protein_length)
    else: 
        print('No module affinity being supported now. Try later!') 
        return None
    return affinity

if __name__ == '__main__':
    #print(inspect.signature(AlphaDTA.forward)) #Inspecting the input and output to the model
    #print(AlphaDTA.forward.__doc__) #Forward with not () means just an object where you can inspect it.
    #test_dataset=HERE/'tests'/'sample_data'/'SAMPLE'/'processed_emb'/'samp1.pt'
    #sample = torch.load(test_dataset, map_location=torch.device('cpu'))
    #print(sample['single'].shape)

    root_bg = HERE/'tests'/'sample_data'/'SAMPLE'/'processed_structure'/'graph_ls'
    with open(f"{root_bg}/keys.bin", "rb") as f: #Using pickle to read .bin file
        keys=pickle.load(f)
    with open(f"{root_bg}/g.bin", "rb") as f:
        g = pickle.load(f)
    with open(f"{root_bg}/g3.bin", "rb") as f:
        g3 = pickle.load(f)

    print(g3)

