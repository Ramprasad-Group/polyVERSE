#!/usr/bin/env python3
"""Portable input preparation based on archived ETKDGv3/UFF and ORCA templates.
This is not recovery of historical conformers. No ORCA process is started.
"""
import argparse
import csv
import re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem

OPT_HEADER = "! B3LYP def2-SVP Opt TightSCF\n%scf\n   maxiter 500\nend\n* xyz 0 1\n"


def ring_opened(smiles, i, j):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    if not (0 <= i < mol.GetNumAtoms() and 0 <= j < mol.GetNumAtoms() and i != j):
        raise ValueError("Invalid atom indices")
    bond = mol.GetBondBetweenAtoms(i, j)
    if bond is None or not bond.IsInRing() or bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.DOUBLE or any(mol.GetAtomWithIdx(k).GetSymbol() != 'C' for k in (i,j)):
        raise ValueError("Choose a nonaromatic ring C=C bond")
    mol = Chem.AddHs(mol)
    edit = Chem.RWMol(mol)
    edit.RemoveBond(i, j)
    for k in (i,j):
        edit.AddBond(k, edit.AddAtom(Chem.Atom('C')), Chem.BondType.DOUBLE)
    out = edit.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(Chem.RemoveHs(out), isomericSmiles=True)


def prepare(smiles, seed):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("Expected a connected neutral closed-shell molecule")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.maxIterations = 1000
    params.enforceChirality = True
    if AllChem.EmbedMolecule(mol, params) < 0:
        raise RuntimeError("3D embedding failed; no 2D fallback")
    if not AllChem.UFFHasAllMoleculeParams(mol):
        raise RuntimeError("Missing UFF parameters")
    if AllChem.UFFOptimizeMolecule(mol, maxIters=1000) != 0:
        raise RuntimeError("UFF did not converge")
    return mol


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True,type=Path,help='CSV with ID and SMILES (or Monomer_smiles)')
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--open-ring',action='store_true',help='Prepare terminal-methylene fragments instead; requires reactive_atom_i_0based and reactive_atom_j_0based columns')
    args=ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('Choose an empty output directory')
    args.out.mkdir(parents=True,exist_ok=True)
    with args.input.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows: raise ValueError('Empty input')
    seen=set()
    for row in rows:
        mid=row['ID']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',mid) or mid in seen: raise ValueError(f'Invalid/duplicate ID: {mid!r}')
        seen.add(mid)
        smi=row.get('SMILES') or row['Monomer_smiles']
        if args.open_ring:
            smi=ring_opened(smi,int(row['reactive_atom_i_0based']),int(row['reactive_atom_j_0based']))
            mid='ROMP_'+mid
        mol=prepare(smi,args.seed)
        Chem.MolToMolFile(mol,str(args.out/f'{mid}.mol'))
        conf=mol.GetConformer()
        coordinates=[]
        for atom in mol.GetAtoms():
            x,y,z=conf.GetAtomPosition(atom.GetIdx())
            coordinates.append(f'{atom.GetSymbol():2s} {x:.8f} {y:.8f} {z:.8f}')
        (args.out/f'{mid}.inp').write_text(OPT_HEADER+'\n'.join(coordinates)+'\n*\n')
    print(f'Prepared {len(rows)} geometries and optimization inputs (ORCA not run).')

if __name__=='__main__': main()
