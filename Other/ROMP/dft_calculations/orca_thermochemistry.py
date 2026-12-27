#!/usr/bin/env python3
"""Frequency preparation and thermochemistry helpers from recovered ORCA workflows.
The delta formula is the recovered NORBOR validation implementation, not a
verified reconstruction of every original training descriptor.
"""
import argparse
import csv
import math
import re
from pathlib import Path

FREQ_HEADER = "! B3LYP def2-SVP Freq\n%scf\n   maxiter 500\nend\n* xyz 0 1\n"
EH_TO_KCAL=627.509
NUM=r'([+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)'


def completed(path):
    text=path.read_text(errors='replace')
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'{path}: normal termination not found')
    return text


def frequency_input(path):
    text=completed(path)
    if 'THE OPTIMIZATION HAS CONVERGED' not in text:
        raise ValueError(f'{path}: optimization convergence not found')
    block=text.rsplit('CARTESIAN COORDINATES (ANGSTROEM)',1)
    if len(block)!=2: raise ValueError('Coordinate block missing')
    coords=[]
    for line in block[-1].splitlines():
        parts=line.split()
        if len(parts)==4 and re.fullmatch(r'[A-Z][a-z]?',parts[0]):
            xyz=[float(x) for x in parts[1:]]
            if not all(map(math.isfinite,xyz)): raise ValueError('Nonfinite coordinate')
            coords.append(f'{parts[0]:2s} '+' '.join(f'{x:.8f}' for x in xyz))
        elif coords:
            break
    if not coords: raise ValueError('No coordinates parsed')
    return FREQ_HEADER+'\n'.join(coords)+'\n*\n'


def parse_thermo(path):
    text=completed(path)
    values=[]
    for key in (r'Total enthalp[^\n]*?',r'Final Gibbs free energy[^\n]*?'):
        hits=re.findall(key+NUM+r'\s+Eh',text,re.I)
        if not hits: raise ValueError(f'{path}: missing H/G')
        values.append(float(hits[-1]))
    if not all(map(math.isfinite,values)): raise ValueError('Nonfinite H/G')
    return tuple(values)


def delta(hg_open,hg_closed,hg_baseline):
    return tuple((a-b-c)*EH_TO_KCAL for a,b,c in zip(hg_open,hg_closed,hg_baseline))


def read_summary(path):
    out={}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            key=row['File']; val=tuple(float(row[k]) for k in ('Enthalpy (Eh)','Gibbs Free Energy (Eh)'))
            if key in out or not all(map(math.isfinite,val)): raise ValueError(f'{path}: duplicate/nonfinite {key}')
            out[key]=val
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='command',required=True)
    for cmd in ('freq','extract'):
        s=sub.add_parser(cmd); s.add_argument('--input',type=Path,required=True);s.add_argument('--out',type=Path,required=True)
    s=sub.add_parser('delta');s.add_argument('--closed',type=Path,required=True);s.add_argument('--opened',type=Path,required=True);s.add_argument('--baseline',default='ROMP_ene_open');s.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists(): raise FileExistsError(f'Output already exists: {a.out}')
    if a.command in ('freq','extract'):
        paths=sorted(a.input.glob('*.out'))
        if not paths: raise ValueError('No ORCA outputs found')
        if a.command=='freq':
            inputs=[(p.stem,frequency_input(p)) for p in paths]
            a.out.mkdir(parents=True)
            for name,inp in inputs: (a.out/f'{name}.inp').write_text(inp)
            return
        header=['File','Enthalpy (Eh)','Gibbs Free Energy (Eh)'];rows=[(p.stem,*parse_thermo(p)) for p in paths]
    else:
        closed=read_summary(a.closed); opened=read_summary(a.opened);baseline=opened.pop(a.baseline)
        header=['ID','Delta_Enthalpy','Delta_Gibbs'];rows=[]
        for key,v in opened.items():
            if not key.startswith('ROMP_') or key[5:] not in closed: raise ValueError(f'No matched closed monomer for {key}')
            rows.append((key[5:],*delta(v,closed[key[5:]],baseline)))
        if not rows: raise ValueError('No matched species')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',newline='') as f:
        writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)

if __name__=='__main__': main()
