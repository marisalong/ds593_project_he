"""
experiments.py

Hold experiments so that they are easy to re-run
"""
import pandas as pd
import operations as op
from schema import DataDictionary, CategoricalColumn, NumericColumn

from ingestor import download_and_clean_ascincome
import data_owner as do
import collaborator as colab

CATEGORY_DOMAINS = {
    "INCOME_BRACKET": [0, 1],          # 0: <= $50k, 1: > $50k
    "SCHL": list(range(0, 25)),        # educational attainment
    "RAC1P": list(range(1, 10)),       # race
    "SEX": [1, 2],                     # sex
    "COW": list(range(0, 10)),         # class of worker
    "MAR": list(range(1, 6)),          # marital status
}
GROUP_VARS = ["INCOME_BRACKET", "SCHL", "RAC1P", "SEX", "COW"]

# Variables for which you want to calculate the mean
MEAN_TARGETS = ["PINCP", "AGEP", "WKHP"]


# TODO: update this with everything that we want to be included in the data dictionary
DATA_DICT = DataDictionary({
    "AGEP": NumericColumn(bounds=(0, 99)),
    "WKHP": NumericColumn(bounds=(0, 99)),
    "PINCP": NumericColumn(bounds=(-20_000, 2_000_000)),
    "INCOME_BRACKET": CategoricalColumn(levels=(0, 1)),
    "SEX": CategoricalColumn(levels=(1, 2)),
    "MAR": CategoricalColumn(levels=(1, 2, 3, 4, 5)),
})

""" Queries """
# Means 
MEANS = {

}
pincp_mean = {"op":"mean", "target":"PINCP"}
agep_mean = op.Query(op="mean", target="AGEP")
wkhp_mean = op.Query(op="mean", target="WKHP")


""" Experiments """

def run_plain(df, q, dd):
    """
    Ground truth on unencrypted data, 
    driven by the same query.
    """
    op.validate_query(q, dd)
    return pd.DataFrame(op.OPS[q.op].plain(q, dd, df), columns=["query", "target", "group", 'level', 'value'])

def run_fhe(df, q, dd, verbose=False):
    """
    Runs fully homomorphic encryption experiment
    """
    # Initialize the data owner
    data_owner = do.DataOwner(dd)
    # Generate public context so that we can give it to the collaborator
    public_context = data_owner.public_context()
    # Initialize the collaborator
    collaborator = colab.Collaborator(public_context, dd)
    ## TODO: turn this into a loop later to do multiple queries
    op.validate_query(q, dd)
    # query = collaborator.make_query(**pincp_mean)
    if verbose:
        print('Query')
        print(q)

    # TODO: We aren't using this yet, since this should check
    # that the query isn't requesting anything that is 
    # restricted
    # data_owner.validate_query()

    # encrypt the query:
    encrypted_package = data_owner.package(df, q)
    if verbose:
        print('Encrypted Package')

    # sends to collaborator (right now, running on the same server)
    encrypted_response = collaborator.compute(encrypted_package, q)
    encrypted_stats = encrypted_response['stats']
    finalize_query = encrypted_response['query']
    if verbose:
        print('Stats Calculated with FHE')

    # sends back to the data owner for decryption and post-processing
    # (right now, running on the same server)
    decrypted_stats = data_owner.decrypt(encrypted_stats)
    if verbose:
        print('Decrypted stats')
        print(decrypted_stats)

    # finalize the result by pefroming any finishing operations
    result = data_owner.finalize_result(encrypted_response, len(df))
    return result


def test1():
    """
    Simple test to compare mean PINCP
    """
    print('Running Test 1')
    df = download_and_clean_ascincome(states=['MA'], 
                             year=2018, 
                             horizon='1-Year', 
                             features='all', 
                             min_age=18,
                             download=True)
    df_processed = df[["AGEP", "COW", "SCHL", "MAR", "RELP", "WKHP", "SEX", "RAC1P", "PINCP", "PWGTP", "income_over_50k"]]
    df_processed = pd.get_dummies(df_processed, columns=["COW", "SCHL", "MAR", "RELP", "SEX", "RAC1P"], dtype=int)
    # print(df_processed.head())
    df_processed = df_processed.dropna()
    df_sampled = df_processed.sample(n=1000, random_state=42)

    # test with query for Mean PINCP
    q = op.Query(op="mean", target="PINCP")
    features_raw = run_plain(df_sampled, q, DATA_DICT)
    print("RAW")
    print(features_raw)

    # test fhe with Mean PINCP
    result = run_fhe(df_sampled, q, DATA_DICT, verbose=True)
    print(result)

if __name__ == "__main__":
    test1()


