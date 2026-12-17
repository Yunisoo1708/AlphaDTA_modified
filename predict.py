import os
import subprocess
import sys
sys.path.insert(0,os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import json
import argparse
import csv
from datetime import datetime
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import re
import dgl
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
Dataset_root = HERE/'SKEMPI_v1'
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model(model_path, config_path: str, device=device):
    with open(config_path) as f:
        config = json.load(f)

    model = create_AlphaDTA(
        fusion_output_dim=config["ign_config"]["outdim_g3"] * 2,
        init_ign_weight=config.get("init_ign_weight", 0.5),
        fusion_dropout=config.get("fusion_dropout", 0.2),

        emb_encoder_single_dim=config["emb_encoder_config"]["single_in_dim"],
        emb_encoder_pair_dim=config["emb_encoder_config"]["pair_in_dim"],
        emb_encoder_hidden_dim=config["emb_encoder_config"]["hidden_dim"],
        emb_encoder_num_heads=config["emb_encoder_config"]["num_heads"],
        emb_encoder_num_protein_layers=config["emb_encoder_config"]["num_protein_layers"],
        emb_encoder_num_ligand_layers=config["emb_encoder_config"]["num_ligand_layers"],
        emb_encoder_ff_mult=4,
        emb_encoder_dropout=config["emb_encoder_config"]["dropout"],

        graph_node_feat_size=config["ign_config"]["node_feat_size"],
        graph_edge_feat_size=config["ign_config"]["edge_feat_size"],
        graph_hidden_dim=config["ign_config"]["graph_feat_size"],
        graph_num_layers=config["ign_config"]["num_layers"],
        graph_dropout=config.get("graph_dropout", 0.2),

        fc_hidden_dim=config.get("fc_hidden_dim", 128),
        fc_num_layers=config.get("fc_num_layers", 2),
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device) #Returns a dictionary. Make sure to check what it encodes
    state = {k.replace('deep_', 'fine_').replace('shallow_', 'coarse_'): v
         for k, v in checkpoint['model_state_dict'].items()} #Some naming bug
    model.load_state_dict(state)
    model.eval()

    return model

def processing_data():
    cmd = [sys.executable, str(HERE/'preprocess'/'preprocess_pt.py'), '--dataset_root', str(Dataset_root)] #sys.executable makes the child process that use the same Python as predict.py
    subprocess.run(cmd, check=True) #Check=True to stop the program when it hits error. Otherwise, it continues silently.

def run_prediction(model, emb_dataset: str, non_AF3_csv: str, root_bg: str, consider_structure:bool=True, batch_size:int=4):
    #Return list [b, ] for binding affinity (pK), in the same order as the rows of non_AF3_csv
    df = pd.read_csv(non_AF3_csv) #Read the csv FIRST: its row order is the master order for everything below
    names = df['output_name'].tolist() #Name of the job, one per row. Same name as the .pt file

    if consider_structure: 
        with open(f"{root_bg}/keys.bin", "rb") as f: #Using pickle to read .bin file
            keys =pickle.load(f)
        with open(f"{root_bg}/g.bin", "rb") as f:
            g = pickle.load(f)
        with open(f"{root_bg}/g3.bin", "rb") as f:
            g3 = pickle.load(f)
        key_to_idx = {k: i for i, k in enumerate(keys)} #Graph name -> position of its graph inside g.bin. keys.bin order is NOT the csv order

        pred = {} #Job name -> predicted pK
        with torch.no_grad(): #Only predicting, so no gradients needed
            for start in range(0, len(df), batch_size): #Small batches so the GPU does not run out of memory
                batch = df.iloc[start:start+batch_size]
                batch = batch[batch['output_name'].str.lower().isin(key_to_idx)] #Skip complexes whose graph was not built (their prediction stays empty)
                if batch.empty: continue
                batch_names = batch['output_name'].tolist()

                samples = [torch.load(Path(emb_dataset)/f"{n}.pt") for n in batch_names] #Load by NAME, not by iterdir() order
                #Complexes have different sizes, so torch.cat fails. Pad them to the longest one in the batch instead
                single_emb, pair_emb = pad_pairformer_embeddings_to_device(
                    [f['single'] for f in samples], [f['pair'] for f in samples], device)

                token_length = torch.tensor(batch['total_length'].tolist(), device=device)
                protein_length = torch.tensor(batch['protein_length'].tolist(), device=device)

                bg = dgl.batch([g[key_to_idx[n.lower()]] for n in batch_names]).to(device) #Graphs picked by name, then merged into one batch graph
                bg3 = dgl.batch([g3[key_to_idx[n.lower()]] for n in batch_names]).to(device)

                out = model(bg, bg3, single_emb, pair_emb, token_length, protein_length)
                for n, value in zip(batch_names, out.detach().cpu().tolist()): #Affinity is a torch object. shape [B, ]
                    pred[n] = value

        affinity = [pred.get(n, float('nan')) for n in names] #Same order as names. NaN for the complexes that were skipped

        #Appending the result into the original file skempi_part1_reuslts.csv file
        pred_df = pd.DataFrame({'job': [n.lower() for n in names], 'pred_pK': affinity}) #Lowercase both sides so the names match

        results = pd.read_csv('processed_skempi_part1_results.csv')
        results['job'] = results['mutant_location'].map(lambda n: re.sub(r'[^A-Za-z0-9_.-]', '', Path(n).stem).lower()) #note map takes in a function. re is a Python function that changes the name of file. r'' means raw string

        results = results.merge(pred_df, how='left', on='job') #merge returns a NEW table, so it must be assigned
        results.to_csv('processed_skempi_part1_results_v2.csv', index=False) #New file, so the original csv is not overwritten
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
    model = load_model(str(Model_root/'fold_4'/'best_model.pth'), str(Model_root/'config.json'))
    #processing_data()
    run_prediction(model, emb_dataset=str(Dataset_root/'processed_emb'), non_AF3_csv=str(Dataset_root/'csv'/'SKEMPI_v1.csv'), root_bg=str(Dataset_root/'processed_structure'/'graph_ls'))
