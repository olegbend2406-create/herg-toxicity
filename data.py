import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from chem import prepare_smiles

def prepare_chem(df):

    results = df['smiles'].apply(prepare_smiles)
    df_res = pd.DataFrame(results.tolist(), index=df.index, columns=['cleaned_mol', 'reason'])
    full_df = pd.concat([df_res, df], axis=1)
    return full_df

def canonical_without_duplicates(df):

    df_copy = df.copy()
    before_n = len(df_copy)
    df_copy['canonical_smiles'] = df_copy['cleaned_mol'].apply(lambda mol: Chem.MolToSmiles(mol, isomericSmiles=False) if mol else None)

    activity_per_smiles = df_copy.groupby('canonical_smiles')['ACTIVITY'].nunique()
    conflict_smiles = activity_per_smiles[activity_per_smiles > 1].index
    conf_n = len(conflict_smiles)
    clean_dataset = df_copy[~df_copy['canonical_smiles'].isin(conflict_smiles)].copy()
    after_conflicts_n = len(clean_dataset)
    clean_dataset = clean_dataset.drop_duplicates(subset=['canonical_smiles']).reset_index(drop=True)
    after_n = len(clean_dataset)
    dict = {'conflicts': conf_n, 'before': before_n, 'after_conflicts': after_conflicts_n, 'after_duplicates': after_n}

    return clean_dataset, dict

def scaffold_split(mols, frac_train, frac_val, frac_test):
    total = sum([frac_train, frac_val, frac_test])
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Grand total should be equal 1, we've gotten {total}")
    #Creating scaffolds and grouping by quantities
    scaffolds = mols.apply(lambda mol:MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality = False) if mol else None)
    groups = mols.groupby(scaffolds).groups
    sorted_groups = sorted(groups.values(), key=len, reverse=True)
    #Calculating range of scaffolds
    n = len(scaffolds)
    train_cutoff = frac_train * n
    valid_cutoff = (frac_train + frac_val) * n
    #Forming lists
    idx_train = []
    idx_valid = []
    idx_test = []
    for group in sorted_groups:
        if len(idx_train) + len(group) <= train_cutoff:
            idx_train.extend(group)
        elif len(idx_train) + len(idx_valid) + len(group) <= valid_cutoff:
            idx_valid.extend(group)
        else:
            idx_test.extend(group)

    return scaffolds, idx_train, idx_valid, idx_test