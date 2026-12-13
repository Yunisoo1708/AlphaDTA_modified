# File Name: select_residues.py
# E-mail: jiang_dj@zju.edu.cn
import os
from rdkit import Chem
import pickle
import multiprocessing
from itertools import repeat
import argparse
import shutil #Used to check whether the 'chimera' program is installed
import numpy as np
path_marker = '/'


def select_pocket_without_chimera(protein_file, ligand_file, pocket_file, cutoff=10.0):
    # Does the same job as the Chimera command 'select #1 & #0 z < 10':
    # keep every protein atom that lies within `cutoff` Angstrom of ANY ligand atom.

    # Read the ligand only to get its atom coordinates. sanitize=False because we do not need
    # chemistry checks here, and a big ligand (like a whole protein chain) can fail them.
    ligand = Chem.MolFromMolFile(ligand_file, removeHs=False, sanitize=False)
    ligand_xyz = ligand.GetConformer().GetPositions() #Array of shape [number of ligand atoms, 3]

    kept_lines = []
    with open(protein_file) as f:
        for line in f:
            if not line.startswith(('ATOM', 'HETATM')): continue #Skip header/END lines

            # In a PDB file the x, y, z coordinates always sit in fixed columns 31-54
            atom_xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])

            # Distance from this protein atom to every ligand atom. Keep it if the closest is near enough
            distances = np.linalg.norm(ligand_xyz - atom_xyz, axis=1)
            if distances.min() < cutoff:
                kept_lines.append(line)

    # Write the kept atoms as the pocket file, the same file Chimera would have written
    with open(pocket_file, 'w') as f:
        f.writelines(kept_lines)
        f.write('END\n')


def generate_complex(protein_file, ligand_file):
    # get the pocket of protein
    # protein = Chem.MolFromPDBFile(receptor)
    # the content of python file for Chimera
    pocket_file = pocketpath + path_marker + ligand_file.split('/')[-1].replace('.sdf', '_pocket.pdb')
    filecontent = "from chimera import runCommand \n"
    filecontent += "runCommand('open 0 %s') \n" % ligand_file
    filecontent += "runCommand('open 1 %s') \n" % protein_file
    # filecontent += "runCommand('select #1 & #0 z < 5') \n"
    filecontent += "runCommand('select #1 & #0 z < 10') \n"
    filecontent += "runCommand('write format pdb selected 1 %s') \n" % pocket_file
    filecontent += "runCommand('close 0') \n"
    filecontent += "runCommand('close 1')"
    filename = pypath + path_marker + ligand_file.split('/')[-1].replace('.sdf', '.py')
    with open(filename, 'w') as f:
        f.write(filecontent)

    try:
        # Use Chimera when it is installed (original behaviour). Otherwise select the pocket with numpy
        if shutil.which('chimera') is not None: #which() returns None when the program is not found
            cmdline = 'chimera --nogui --silent --script %s' % filename
            os.system(cmdline)
        else:
            select_pocket_without_chimera(protein_file, ligand_file, pocket_file)

        # ligand = Chem.SDMolSupplier(ligand_file)[0]
        ligand = Chem.MolFromMolFile(ligand_file)
        pocket = Chem.MolFromPDBFile(pocket_file)
        # pocket = Chem.MolFromPDBFile(pocket_file, proximityBonding=False)
        # pocket = Chem.MolFromPDBFile(pocket_file, sanitize=False)
        # write the ligand and pocket to pickle object
        # ComplexFileName = ''.join(['./ign_input/', ligand_file.split('/')[-1].strip('.sdf')])
        ComplexFileName = ''.join([finalpath+path_marker, ligand_file.split('/')[-1][:-4]])
        with open(ComplexFileName, 'wb') as ComplexFile:
            pickle.dump([ligand, pocket], ComplexFile)
    except:
        print('complex %s generation failed...' % ligand_file)


if __name__ == '__main__':
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--proteinfile', type=str, default='./examples/protein_6exw.pdb',
                           help="protein file (pdb format)")
    argparser.add_argument('--sdfpath', type=str, default='./examples/sdf_files',
                           help="the relative path for storing converted sdf files")
    argparser.add_argument('--pocketpath', type=str, default='./examples/chimera_pocket',
                           help="the relative path for storing pocket files (temporary files)")
    argparser.add_argument('--pypath', type=str, default='./examples/chimera_py',
                           help="the relative path for storing .py files for running chimera(temporary files)")
    argparser.add_argument('--finalpath', type=str, default='./examples/ign_input',
                           help="the relative path for storing files for ign input")
    argparser.add_argument('--num_process', type=int, default=12,
                           help="the number of process for generating ign inputs")
    args = argparser.parse_args()
    proteinfile, sdfpath, pocketpath, pypath, finalpath = args.proteinfile, args.sdfpath, args.pocketpath, args.pypath, args.finalpath
    num_process = args.num_process
    if not os.path.exists(pocketpath):
        os.makedirs(pocketpath)
    if not os.path.exists(pypath):
        os.makedirs(pypath)
    if not os.path.exists(finalpath):
        os.makedirs(finalpath)

    ligands = os.listdir(sdfpath)
    ligandfiles = [sdfpath + path_marker+ligand for ligand in ligands]
    proteinfiles = repeat(proteinfile, len(ligandfiles))

    pool = multiprocessing.Pool(num_process)
    pool.starmap(generate_complex, zip(proteinfiles, ligandfiles))
    pool.close()
    pool.join()
    # remove the temporary files
    cmdline = 'rm -rf %s &&' % (pocketpath + path_marker + '*')
    cmdline += 'rm -rf %s' % (pypath + path_marker + '*')
    os.system(cmdline)
