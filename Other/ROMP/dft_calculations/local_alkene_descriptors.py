#!/usr/bin/env python3
"""Selected local descriptors with explicit atom correspondence.
Charge aggregation and optional 3-Angstrom Vbur follow the later conformer
validation approach; historical training-table equivalence is not established.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from rdkit import Chem


def extract(mol_path, chg_path, i, j, vbur=False):
    mol=Chem.MolFromMolFile(str(mol_path),removeHs=False)
    if mol is None or not mol.GetNumConformers() or not mol.GetConformer().Is3D():
        raise ValueError('Expected optimized 3D Molfile with explicit H atoms')
    if not (0 <= i < mol.GetNumAtoms() and 0 <= j < mol.GetNumAtoms() and i != j):
        raise ValueError('Invalid atom indices')
    bond=mol.GetBondBetweenAtoms(i,j)
    if bond is None or not bond.IsInRing() or bond.GetIsAromatic() or bond.GetBondType()!=Chem.BondType.DOUBLE or any(mol.GetAtomWithIdx(k).GetSymbol()!='C' for k in (i,j)):
        raise ValueError('Expected explicitly selected nonaromatic ring C=C')
    elements=[a.GetSymbol() for a in mol.GetAtoms()]
    xyz=mol.GetConformer().GetPositions()
    lines=[l.split() for l in chg_path.read_text().splitlines() if l.strip()]
    if len(lines)!=len(elements) or any(len(l)!=5 for l in lines):
        raise ValueError('Expected one element x y z charge row per atom, including H')
    if [l[0] for l in lines]!=elements:
        raise ValueError('Element order differs between Molfile and charge file')
    charge_xyz=np.array([[float(v) for v in l[1:4]] for l in lines]); charges=np.array([float(l[4]) for l in lines])
    if not np.isfinite(charges).all() or not np.allclose(charge_xyz,xyz,rtol=0,atol=0.002):
        raise ValueError('Nonfinite charges or inconsistent optimized coordinates/atom order')
    pair=charges[[i,j]]
    result={'Bond_length':float(np.linalg.norm(xyz[i]-xyz[j])), 'charge_ave':float(pair.mean()), 'charge_min':float(pair.min()), 'charge_max':float(pair.max())}
    if vbur:
        from morfeus import BuriedVolume
        vals=[100*BuriedVolume(elements,xyz,k+1,radius=3.0).fraction_buried_volume for k in (i,j)]
        result.update(vbur_min=min(vals),vbur_max=max(vals))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mol',type=Path,required=True);p.add_argument('--chg',type=Path,required=True)
    p.add_argument('--atom-i',type=int,required=True);p.add_argument('--atom-j',type=int,required=True)
    p.add_argument('--vbur',action='store_true',help='Optional later validation convention; requires morfeus-ml')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=extract(a.mol,a.chg,a.atom_i,a.atom_j,a.vbur)
    with a.out.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerow(r)

if __name__=='__main__': main()
