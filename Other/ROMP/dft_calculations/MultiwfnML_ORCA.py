#!/usr/bin/env python3
import argparse
from pathlib import Path
import datetime
import os
import re
import subprocess
import time
import resource

import pandas as pd



def call_Multiwfn(all_target_files, log_dir):
    result_file_list = []
    total_num_files = len(all_target_files)
    assert total_num_files > 0, "No target file was found!"
    print(f"Total {total_num_files} '*{os.path.splitext(all_target_files[0])[1]}' files were found.")
    print('Using Multiwfn to calculate various descriptors...')

    input_stream_command = [
        0, 100, 21, 'size', 0, 'MPP', 'a', 'n', 'q', 0,
        300, 5, 0, 8, 8, 1, 'h-1', 'h', 'l', 'l+1', 0, -10,
        12, 0, -1, 2, 2, 0, -1, 2, 4, 0, -1, -1, 'q'
    ]
    input_stream = "\n".join(map(str, input_stream_command))

    for i, target_file in enumerate(all_target_files, start=1):
        view_bar(i, total_num_files)
        result_file = log_dir / (Path(target_file).stem + ".txt")
        with result_file.open('x') as handle:
            subprocess.run(["Multiwfn", target_file], input=input_stream+"\n", text=True,
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
        result_file_list.append(result_file)
    print("\n")
    return result_file_list


def search(ini_path, target_file_name):
    target_list = []
    for root, dirs, files in os.walk(ini_path):
        for f in files:
            if re.search(target_file_name, f):
                target_list.append(os.path.join(root, f))
    return target_list


def data_extraction(file_list, output):
    data = []
    for file in file_list:
        with open(file, 'r') as f:
            content = f.read()
            lines = content.splitlines()

        sample_name = os.path.splitext(os.path.basename(file))[0]

        odi_values = [float(v) for v in re.findall(r'Orbital delocalization index:\s*([\d.]+)', content)]
        if len(odi_values) < 4:
            print(f"Warning: 无法解析 {file} 中的 ODI 数据，跳过。")
            continue
        odi_homo_1, odi_homo, odi_lumo, odi_lumoadd1 = odi_values[:4]
        odi_mean = sum(odi_values) / len(odi_values)
        odi_std = (sum((x - odi_mean)**2 for x in odi_values) / len(odi_values))**0.5

        atom_num = weight = homo = homo_number = lumo = homo_lumo_gap = None
        farthest_distance = mol_radius = None
        mol_size_short = mol_size_2 = mol_size_l = None
        length_ratio = len_div_diameter = None
        mpp = sdp = dipole_moment = quadrupole_moment = octopole_moment = None
        volume = density = espmin = espmax = None
        overall_surf_area = pos_surf_area = neg_surf_area = None
        overall_ave = pos_ave = neg_ave = None
        Over_var = nu = Pi = MPI = nonpolar_area = polar_area = None
        aliemin = aliemax = alie_ave = alie_var = None
        leamin = leamax = lea_ave = lea_var = None

        partindex = 0
        for idx, line in enumerate(lines):
            if ' Atoms:' in line:
                atom_num = int(line.split(':')[1].split(',')[0])
            elif ' Molecule weight:' in line:
                weight = float(line.split(':')[1].split(' Da')[0])
            elif 'Orbital' in line and 'HOMO' in line:
                homo = float(re.search(r'energy:\s+([\d.-]+)', line).group(1))
                homo_number = int(re.search(r'Orbital\s+(\d+)', line).group(1))
            elif 'Orbital' in line and 'LUMO' in line:
                lumo = float(re.search(r'energy:\s+([\d.-]+)', line).group(1))
            elif 'HOMO-LUMO gap:' in line:
                homo_lumo_gap = float(re.search(r'gap:\s+([\d.-]+)', line).group(1))
            elif 'Farthest distance:' in line:
                farthest_distance = float(re.search(r'---\s+([\d.]+)', line).group(1))
            elif ' Radius of the system:' in line:
                mol_radius = float(re.search(r'system:\s+([\d.]+)', line).group(1))
            elif ' Length of the three sides:' in line:
                sizes = list(map(float, re.findall(r'([\d.]+)', line)))
                sizes.sort()
                mol_size_short, mol_size_2, mol_size_l = sizes
                length_ratio = mol_size_l / sum(sizes)
                len_div_diameter = mol_size_l / (2 * mol_radius)
            elif 'Molecular planarity parameter (MPP) is' in line:
                mpp = float(re.search(r'is\s+([\d.]+)', line).group(1))
            elif ' Span of deviation from plane (SDP) is' in line:
                sdp = float(re.search(r'is\s+([\d.]+)', line).group(1))
            elif 'Magnitude of dipole moment:' in line:
                dipole_moment = float(re.search(r'a.u.\s+([\d.]+)', line).group(1))
            elif 'Magnitude: |Q_2|=' in line:
                quadrupole_moment = float(re.search(r'\|Q_2\|=\s+([\d.]+)', line).group(1))
            elif 'Magnitude: |Q_3|=' in line:
                octopole_moment = float(re.search(r'\|Q_3\|=\s+([\d.]+)', line).group(1))

            if '       ================= Summary of surface analysis =================' in line:
                partindex += 1
                if partindex == 1:
                    start_idx = idx + 2
                    line = lines[start_idx]
                    volume = float(line.split('Volume: ')[1].split('Bohr^3')[0])
                    line = lines[start_idx+1]
                    density = float(line.split('(M/V):')[1].split('g/cm^3')[0])
                    line = lines[start_idx+2]
                    espmin = float(line.split(' Minimal value:  ')[1].split('kcal/mol   Maximal')[0])
                    espmax = float(line.split('Maximal value: ')[1].split('kcal/mol')[0])
                    line = lines[start_idx+3]
                    overall_surf_area = float(line.split('Overall surface area:')[1].split('Bohr^2 ')[0])
                    line = lines[start_idx+4]
                    pos_surf_area = float(line.split('area:')[1].split('Bohr^2 ')[0])
                    line = lines[start_idx+5]
                    neg_surf_area = float(line.split('area:')[1].split('Bohr^2 ')[0])
                    line = lines[start_idx+6]
                    overall_ave = float(line.split('value:')[1].split('a.u. ')[0])
                    line = lines[start_idx+7]
                    pos_ave = float(line.split('value:')[1].split('a.u. ')[0])
                    line = lines[start_idx+8]
                    neg_ave = float(line.split('value:')[1].split('a.u.')[0])
                    line = lines[start_idx+9]
                    Over_var = float(line.split(':')[1].split('a.u.')[0])
                    line = lines[start_idx+12]
                    nu = float(line.split(':')[1])
                    line = lines[start_idx+14]
                    Pi = float(line.split(':')[1].split('a.u.')[0])
                    line = lines[start_idx+15]
                    MPI = float(line.split(':')[1].split('eV')[0])
                    line = lines[start_idx+16]
                    nonpolar_area = float(line.split('Angstrom^2  (')[1].split('%)')[0])
                    line = lines[start_idx+17]
                    polar_area = float(line.split('Angstrom^2  (')[1].split('%)')[0])
                elif partindex == 2:
                    start_idx = idx + 4
                    line = lines[start_idx]
                    aliemin = float(line.split(' Minimal value:  ')[1].split('eV,  ')[0])
                    aliemax = float(line.split('Maximal value: ')[1].split('eV')[0])
                    line = lines[start_idx+4]
                    alie_ave = float(line.split('value:')[1].split('a.u. ')[0])
                    line = lines[start_idx+5]
                    alie_var = float(line.split(':')[1].split('a.u.')[0])
                elif partindex == 3:
                    start_idx = idx + 4
                    line = lines[start_idx]
                    leamin = float(line.split(' Minimal value:  ')[1].split('eV,  ')[0])
                    leamax = float(line.split('Maximal value: ')[1].split('eV')[0])
                    line = lines[start_idx+4]
                    lea_ave = float(line.split('value:')[1].split('a.u. ')[0])
                    line = lines[start_idx+7]
                    lea_var = float(line.split(':')[1].split('a.u.')[0])

        data.append([
            sample_name, atom_num, weight, homo, homo_number, lumo, homo_lumo_gap,
            odi_homo_1, odi_homo, odi_lumo, odi_lumoadd1, odi_mean, odi_std,
            farthest_distance, mol_radius, mol_size_short, mol_size_2, mol_size_l,
            length_ratio, len_div_diameter, mpp, sdp, dipole_moment, quadrupole_moment,
            octopole_moment, volume, density, espmin, espmax,
            overall_surf_area, pos_surf_area, neg_surf_area,
            overall_ave, pos_ave, neg_ave, Over_var, nu, Pi, MPI,
            nonpolar_area, polar_area, aliemin, aliemax, alie_ave, alie_var,
            leamin, leamax, lea_ave, lea_var
        ])

    df = pd.DataFrame(data, columns=[
        'SampleName', 'AtomNum', 'Weight', 'HOMO', 'HOMO_number', 'LUMO', 'HOMO_LUMO_Gap',
        'ODI_HOMO_1', 'ODI_HOMO', 'ODI_LUMO', 'ODI_LUMO_Add1', 'ODI_Mean', 'ODI_Std',
        'Farthest_Distance', 'Mol_Radius', 'Mol_Size_Short', 'Mol_Size_2', 'Mol_Size_L',
        'Length_Ratio', 'Len_Div_Diameter', 'MPP', 'SDP', 'Dipole_Moment', 'Quadrupole_Moment',
        'Octopole_Moment', 'Volume', 'Density', 'ESPmin', 'ESPmax',
        'Overall_Surface_Area', 'Pos_Surface_Area', 'Neg_Surface_Area',
        'Overall_Average', 'Pos_Average', 'Neg_Average', 'Overall_Variance', 'Nu', 'Pi', 'MPI',
        'Nonpolar_Area', 'Polar_Area', 'ALIEmin', 'ALIEmax', 'ALIE_Ave', 'ALIE_Var',
        'LEAmin', 'LEAmax', 'LEA_Ave', 'LEA_Var'
    ])
    print(df)
    if df.empty or len(df) != len(file_list):
        raise ValueError('Incomplete Multiwfn extraction')
    if df.isna().any().any():
        raise ValueError('Incomplete Multiwfn descriptors: ' + ', '.join(df.columns[df.isna().any()]))
    df.to_csv(output, index=False, mode='x')
    print(f'Info: Results saved to {output}')


def view_bar(current, total):
    p = int(100 * current / total)
    a = "#" * int(p / 2)
    b = "-" * (50 - int(p / 2))
    print(f"\r[{a}{b}] {current/total:5.2%} ({current}/{total})", end='')


def total_running_time(end_time, start_time):
    tot_seconds = round(end_time - start_time, 2)
    days = tot_seconds // 86400
    hours = (tot_seconds % 86400) // 3600
    minutes = (tot_seconds % 3600) // 60
    seconds = tot_seconds % 60
    print(f">> Elapsed time: {int(days):2d} day(s) {int(hours):2d} hour(s) {int(minutes):2d} minute(s) {seconds:5.2f} second(s) <<")


def descriptor_info():
    print('\n=================================   Descriptor Information   =================================')
    print('> Size:')
    print('    + AtomNum: Number of Atoms                     + Weight: Molecular Weight')
    print('\n> Frontier Orbitals:')
    print('    + HOMO: Highest Occupied Molecular Orbital     + HOMO_number: HOMO Number')
    print('    + LUMO: Lowest Unoccupied Molecular Orbital    + HOMO_LUMO_Gap: HOMO-LUMO Gap')
    print('\n> Orbital Delocalization Index (ODI):')
    print('    + ODI_HOMO_1: ODI of HOMO-1                    + ODI_HOMO: ODI of HOMO')
    print('    + ODI_LUMO: ODI of LUMO                        + ODI_LUMO_Add1: ODI of LUMO+1')
    print('    + ODI_Mean: Mean of ODI                         + ODI_Std: Standard Deviation of ODI')
    print('\n> Shape:')
    print('    + Farthest_Distance: Farthest Distance between Atoms')
    print('    + Mol_Radius: Molecular Radius                 + Mol_Size_Short: Shortest Molecular Size')
    print('    + Mol_Size_2: Medium Molecular Size            + Mol_Size_L: Longest Molecular Size')
    print('    + Length_Ratio: Length Ratio                   + Len_Div_Diameter: Length Divided by Diameter')
    print('    + MPP: Maximum Positive Potential              + SDP: Surface-Derived Polarization')
    print('\n> Moment:')
    print('    + Dipole_Moment: Dipole Moment                 + Quadrupole_Moment: Quadrupole Moment')
    print('    + Octopole_Moment: Octopole Moment')
    print('\n> Quantitative Analysis of Molecular Surface:')
    print('    + Volume: Molecular Volume                     + Density: Molecular Density')
    print('    + ESPmin: Minimum Electrostatic Potential      + ESPmax: Maximum Electrostatic Potential')
    print('    + Pos_Surface_Area: Positive ESP Surface Area  + Neg_Surface_Area: Negative ESP Surface Area')
    print('    + Overall_Surface_Area: Overall Surface Area   + Overall_Average: Overall ESP Average')
    print('    + Pos_Average: Positive ESP Average            + Neg_Average: Negative ESP Average')
    print('    + Overall_Variance: Overall ESP Variance (sigma^2_tot)')
    print('    + Nu: Balance of charges                       + Pi: Internal charge separation')
    print('    + Polar_Area: Polar Area                       + Nonpolar_Area: Nonpolar Area')
    print('    + MPI: Molecular Polarizability Index')
    print('    + ALIEmin: Minimum ALIE (Average Localized Ionization Energy)')
    print('    + ALIEmax: Maximum ALIE                        + ALIE_Ave: ALIE Average')
    print('    + ALIE_Var: ALIE Variance')
    print('    + LEAmin: Minimum LEA (Local Electron Affinity)')
    print('    + LEAmax: Maximum LEA                          + LEA_Ave: LEA Average')
    print('    + LEA_Var: LEA Variance')
    print('==============================================================================================')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Recovered Multiwfn menu sequence and parser (POSIX; verify version/settings).")
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New CSV file')
    parser.add_argument('--parse-only', action='store_true', help='Parse existing Multiwfn text logs; no executable invocation')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    files = sorted(args.input_dir.glob('*.txt' if args.parse_only else '*.molden'))
    if not files:
        raise ValueError('No matching input files')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.parse_only:
        result_files = files
    else:
        os.environ.setdefault('OMP_STACKSIZE', '1G')
        soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
        resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
        log_dir = args.out.parent / (args.out.stem + '_logs')
        log_dir.mkdir(exist_ok=False)
        result_files = call_Multiwfn([str(p.resolve()) for p in files], log_dir)
    data_extraction(result_files, args.out)
