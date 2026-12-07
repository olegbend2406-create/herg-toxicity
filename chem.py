from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import Descriptors

chooser = rdMolStandardize.LargestFragmentChooser()
uncharger = rdMolStandardize.Uncharger()


def prepare_smiles(smiles):
    #Primary cleaning
    if not isinstance(smiles, str):
        return None, 'The Enter field is empty - please write SMILES or draw your molecule first.'
    smiles = smiles.strip()
    if smiles == '':
        return None, 'The Enter field is empty - please write SMILES or draw your molecule first.'
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, f'This SMILES string could not be parsed — please correct the syntax'
    #Cleaning of the salts, charges, broken valencies
    salt = fragment_chooser(mol)
    neutralized = uncharge(salt)
    RadEl = count_radical_electrons(neutralized)
    if RadEl != 0:
        return None, f'This SMILES has an unexpected number of Radical Electrons - please correct the syntax'
    return neutralized, None

#Function for the cleaning SMILES from the salts and charges
def fragment_chooser(mol):
    chosen_fragment = chooser.choose(mol)
    return chosen_fragment


def uncharge(mol):
    uncharged_molecule = uncharger.uncharge(mol)
    return uncharged_molecule


def count_radical_electrons(mol):
    RadEl = Descriptors.NumRadicalElectrons(mol)
    return RadEl

def lipinski_validation(mol):
    props = []

    MolWt = round(Chem.Descriptors.MolWt(mol), 2)
    LogP = round(Chem.Descriptors.MolLogP(mol), 2)
    Hdon = Chem.Descriptors.NumHDonors(mol)
    Hacc = Chem.Descriptors.NumHAcceptors(mol)

    MolWt_c = MolWt <= 500
    props.append({'name': 'MolWt','value':MolWt,'limit':500,'ok': MolWt_c})
    LogP_c = LogP <= 5
    props.append({'name': 'LogP', 'value': LogP, 'limit': 5, 'ok': LogP_c})
    Hdon_c = Hdon <= 5
    props.append({'name': 'H-Donors', 'value': Hdon, 'limit': 5, 'ok': Hdon_c})
    Hacc_c = Hacc <= 10
    props.append({'name': 'H-Acceptors', 'value': Hacc, 'limit': 10, 'ok': Hacc_c})

    return props

if __name__ == '__main__':
    user_sm = input('Enter SMILES or Draw SMILES: ')
    mol, error = prepare_smiles(user_sm)
    print(mol, error)
