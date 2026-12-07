import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from rdkit.Chem import rdFingerprintGenerator

DESCRIPTORS = [
        'TPSA',
        'MolLogP',
        'NumAromaticRings',
        'MolWt',
        'NumHDonors',
        'NumHAcceptors'
        ]
calculator = MolecularDescriptorCalculator(DESCRIPTORS)
FP_SIZE = 1024
RADIUS = 2
fp_column_names = [f'FP_{i}' for i in range(FP_SIZE)]
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS ,fpSize= FP_SIZE)

def build_features(mols):
    properties = mols.apply(calculator.CalcDescriptors)
    fingerprints = [mfpgen.GetFingerprintAsNumPy(m) for m in mols]
    fp_array = np.array(fingerprints)
    df_fps = pd.DataFrame(fp_array, columns=fp_column_names, index=mols.index)
    df_properties = pd.DataFrame(properties.tolist(), columns=DESCRIPTORS, index=mols.index)
    full_df = pd.concat([df_fps, df_properties], axis=1)
    return full_df

if __name__ == '__main__':
    user_sm = input('Enter SMILES or Draw SMILES: ')
    user_mol = Chem.MolFromSmiles(user_sm)
    user_mol_build = pd.Series([Chem.MolFromSmiles(user_sm)])
    full = build_features(user_mol_build)
    print(Chem.Descriptors.MolLogP(user_mol))
    print(full)
    print(full['MolLogP'].iloc[0])
    print(full.shape)
