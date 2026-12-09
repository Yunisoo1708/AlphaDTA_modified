import json
import os
import subprocess
from Bio.PDB import MMCIFParser, PDBParser
from pathlib import Path

HOME = Path.home()
AF3_python = HOME/ "binder/envs/af3/bin/python"
AF3_script = HOME / "binder/tools/alphafold3/run_alphafold.py"
AF3_model = HOME / "af3_models"

three_to_one = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 
                "CSO": "_CSO_",
                "SMC": "_SMC_",
                "CSD": "_CSD_",
                "OCS": "_OCS_",
                "SNC": "_SNC_",
                "CSU": "_CSU_"}

List_ncaa_parents = {"CSO": "C", "SMC": "C", "CSD": "C", "OCS": "C", "SNC": "C", "CSU": "C"}

HERE = Path(__file__).parent

def jsonify_pose(training_folder: str, out_dir: str):
    out_dir = HERE/out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for file in Path(training_folder).iterdir(): #Convert each file into json format to run AF3
        parser = MMCIFParser(QUIET=True) if file.suffix == '.cif' else PDBParser(QUIET=True)
        structure = parser.get_structure(file.stem.split('_')[0], file) #Split already returns a string 
        name = file.stem.split('_')[0]
        chains = list(structure.get_chains())
        residues = {}
        for chain in chains:
            residues_inside = list(chain.get_residues())
            residues[chain.get_id()] = ''.join([three_to_one.get(res.get_resname()) for res in residues_inside])

        sequences = []
        ncaa_label = []

        for c, seq in residues.items():
            if len(seq) < 30:
                seq_splited = seq.split('_')
                mods  = []
                plain_seq = "" #Rewritten sequence in canonical language
                for idx, res in enumerate(seq_splited): #separating ncaa from the sequence
                    if idx % 2 == 0: 
                        plain_seq += res # += can work with [] if list is the target or simply str to make it into words
 
                    else: 
                        plain_seq += List_ncaa_parents[res]
                        mods.append({"ptmType": res, "ptmPosition": len(plain_seq)})
                        ncaa_label += [c+res+str(len(plain_seq))]

                sequences.append({"protein": {"id": [c], "sequence": plain_seq, "modifications": mods, "templates": []}})
            else: 
                sequences.append({"protein": {"id": [c], "sequence": seq, "templates": []}})

        if ncaa_label: #Short form of if len(ncaa_label) > 0 (checking whether the list is not empty)
            ncaa_name = "_".join(ncaa_label)
            name += '_' + ncaa_name

        json_info = {"name": name, "sequences": sequences, "modelSeeds": [42], "dialect": "alphafold3", "version": 3} #AlphaDTA requires this for seed = 42
        with open(f"{out_dir}/{name}.json", "w") as f:
            json.dump(json_info, f, indent=2)

def run_af3(json_repo: str, out_dir: str, db_dir: str = None,
            run_data_pipeline: bool = True, run_inference: bool = True):
    """Run AlphaFold3 on every .json in json_repo with a single CLI call.

    AF3 is not a Python library; run_alphafold.py is a script. Passing --input_dir
    makes it load the model once and loop over all JSONs. Each job writes to
    out_dir/<json "name">/, which is the layout preprocess_pt.py expects:
        <name>_model.cif   and   seed-42_embeddings/embeddings.npz
    """
    json_repo, out_dir = Path(json_repo).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(AF3_python), str(AF3_script),
        f"--input_dir={json_repo}",
        f"--output_dir={out_dir}",
        f"--model_dir={AF3_model}",
        f"--run_data_pipeline={run_data_pipeline}",   # MSA search (CPU, needs genetic databases)
        f"--run_inference={run_inference}",           # diffusion/trunk (GPU)
        "--save_embeddings=true",                     # AlphaDTA needs single + pair embeddings
        "--num_diffusion_samples=1",                  # 5 is the default; AlphaDTA reads one model.cif
    ]
    if db_dir:
        cmd.append(f"--db_dir={db_dir}")

    env = os.environ.copy()
    # 8 GB GPU: let JAX spill to host RAM instead of OOM-ing
    env.update({
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "TF_FORCE_UNIFIED_MEMORY": "true",
        "XLA_CLIENT_MEM_FRACTION": "3.2",
    })
    subprocess.run(cmd, env=env, check=True)

    # Sanity check: did every JSON produce the files AlphaDTA needs?
    for js in sorted(json_repo.glob("*.json")):
        name = json.load(open(js))["name"]
        # This AF3 version names the file <name>_seed-42_embeddings.npz; older ones wrote embeddings.npz
        emb = list((out_dir / name / "seed-42_embeddings").glob("*embeddings.npz"))
        cif = out_dir / name / f"{name}_model.cif"
        print(f"{name}: embeddings={[e.name for e in emb] or 'MISSING'} cif={'ok' if cif.exists() else 'MISSING'}")



if __name__ ==  '__main__':
    jsonify_pose(str(HERE/'training_folder_draft'), 'af3_json_repo')
    run_af3(HERE/'af3_json_repo', HERE/'af3_output', db_dir=HOME/'public_databases')