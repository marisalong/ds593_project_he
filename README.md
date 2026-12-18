# SECRT: Statistical Encrypted Computation for Research Teams

This repo captures our prototype of SECRT, which was developed as a semester project for Boston University's DS 593: Privacy Conscious Systems. The goal of SECRT is to increase the collaborative capacity of research teams by providing a framework that gives data owners predictable and repeatable pre- and post-processing tasks, while outsourcing computation to the collaborator. 

## How it works

![SECRT pipeline](plots/architecture.png)

1. **Receive Query:** The collaborator defines a query from the list of accepted operations.
2. **Initialize Backend:** Based on the operations required by the query and any memory constraint, the data owner initializes the backend with Paillier or CKKS and shares the public context with the collaborator.
3. **Package:** the owner encrypts the terms the collaborator may need and sends the ciphertexts, term count, and optionally the centers (means).
4. **Compute:** the collaborator evaluates sums and dot products under encryption and returns encrypted sufficient statistics along with the query spec.
5. **Finalize:** the owner decrypts and does the plaintext post-processing (division, square root, rounding), returning a results table.

The owner only ever runs its own copy of the shared operation library, so no collaborator-supplied code is executed.

### Key concepts

- **Terms:** the unit of encryption. They can be numeric columns, categorical levels, or products, if the data owner pre-computes dot products.
- **Data dictionary:** public metadata (column names, levels, numeric bounds) shared by both parties.
- **Operations:** each op (`mean`, `count`, `corr`) is split into an encrypted stage (`compute`) and a plaintext stage (`finalize`), plus a plaintext reference (`plain`) that we used as a baseline in testing.

## Supported backends

We explored 4 variants (2 for CKKS, 2 for Paillier). Our backend class is set up to be able to flexibly change parameters such as `server_dots` and CKKS or Paillier-specific parameters.

| Name | Scheme | Server multiplies ciphertexts? | Notes |
|---|---|---|---|
| A | CKKS | Yes | Approximate arithmetic |
| B | CKKS, precomputed products | No | Data owner precomputes product terms |
| C | Paillier | No | One ciphertext per row per term |
| D | Paillier + vector packing | No | Many fixed-point values per ciphertext |

## Supported queries

| Query | Description |
|---|---|
| `mean` | Mean of a numeric target, optionally grouped by a categorical column |
| `count` | Row count, optionally grouped by a categorical column |
| `corr` | Pearson correlation of two terms |

## Repository layout

All code needed to replicate our experiments or to write your own can be found in `src/`
| File | Purpose |
|---|---|
| `schema.py` | Data dictionary, column types, term parsing and validation (currently headed `terms.py`; align the name) |
| `operations.py` | `Query` spec and the op library (`MeanOp`, `CountOp`, `CorrOp`) |
| `backends.py` | `CKKSBackend`, `PaillierBackend`, fixed-point encoding |
| `data_owner.py` | `DataOwner`: packaging, decryption, finalization |
| `collaborator.py` | `Collaborator`: encrypted computation |
| `benchmark.py` | Benchmarking code |
| `experiments.py` | Experiments defined specifically for debugging during development |
| `ingestor.py` | Ingestion and cleaning for the ACSIncome dataset |
| `metrics.py` | Class used to wrap sections of the code to measure latency and memory |
| `lr_experiment.py` | Logistic Regression experiment, needs further iteration  |

## Installation

This code was developed using python version 3.14.9.
Please use this version of python to run the code or adjust the requirements.txt file to match your python version.

Run the following command to download the repo and install the required packages:

```bash
git clone https://github.com/marisalong/ds593_project_he.git
cd ds593_project_he
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install gmpy2
```

## Dataset

We used the ACSIncome dataset to evaluate our framework, which can be found here:
- [ACS Income Dataset](https://fairlearn.org/main/user_guide/datasets/acs_income.html)


## Example

To run a simple example using the experiment helper methods from experiments.py, please see the following code snippet.

Ensure that you are within the src/ directory when running the sample below.
```bash
cd src
```

```python
import experiments as ex
from ingestor import download_and_clean_ascincome

# Load a sample of the ACS income data
df = download_and_clean_ascincome(states=["MA"], year=2018, horizon="1-Year",
                                  features="all", min_age=18, download=True)
df = df[["AGEP", "SEX", "PINCP"]].dropna().sample(n=5000, random_state=42)

# Set up the data owner and collaborator (CKKS, server computes dot products)
owner, collaborator = ex.setup_fhe(
    ex.DATA_DICT,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=(60, 40, 40, 60),
)

# Collaborator builds a query from the public data dictionary
query = collaborator.make_query(op="mean", target="PINCP", by="SEX")

# Data Owner encrypts only what the query needs and sends the package
package = owner.package(df, query)

# Collaborator computes on ciphertexts and returns encrypted statistics
response = collaborator.compute(package, query)

# Owner decrypts and finalizes the result
print(owner.finalize_result(response, n=len(df)))

# Compare with the plaintext ground truth
print(ex.run_plaintext(df, query, ex.DATA_DICT))exit
```

You may experiment with running different queries under different configurations (server_dots=True or False, different backends and backend parameters) by changing query or setup lines in the sample above. Please see [src/experiments.py](./src/experiments.py) for other simple examples.


## Evaluation

We benchmark the 9 queries below on every variant against a plaintext baseline, on random samples of 1k, 2k, 5k, 10k and 20k rows and on the full dataset (57,513 rows), and record latency per stage, peak memory, communication size and error vs. plaintext.

| Query | Description |
|---|---|
| `count_by_SEX` | number of people of each sex |
| `count_by_INCOME_BRACKET` | number of people with income ≤ $50k and > $50k |
| `mean_AGEP` | average age |
| `mean_PINCP` | average personal income |
| `mean_PINCP_by_SEX` | average income for each sex |
| `mean_WKHP_by_MAR` | average weekly work hours for each marital status |
| `corr_AGEP_WKHP` | age vs. weekly work hours |
| `corr_AGEP_PINCP` | age vs. income |
| `corr_WKHP_SEX==1` | weekly work hours vs. being male |

### Results used in the report

`results/final/` holds the exact runs behind every table and figure in our report (run on 2026-12-08; `run.log` is the console log). Each `*_runs.csv` has one row per run (latency per stage, memory, bytes, error), and each `*_values.csv` has every decrypted statistic next to its plaintext value.

To rebuild the tables and figures, open and run `results_summary.ipynb`. It reads `results/final/` and saves the figures to `plots/final/`.

### Reproducing the experiments

First download the ACS data (Massachusetts, 2018) once. This writes to `data/` in the repo root:

```bash
python -c "import sys; sys.path.insert(0, 'src'); from ingestor import download_and_clean_ascincome as d; d(states=['MA'], year=2018, horizon='1-Year', features='all', min_age=18, download=True)"
```

Then run the five steps below from the repo root. Every call also runs the plaintext baseline, and `--isolate` starts each run in a fresh process so that memory does not carry over between runs. C (Paillier without packing) is very slow, so we only run it up to 5k rows. The whole batch takes about 1 hour 40 minutes on a laptop, and more than half of that is C.

```bash
OUT=results/my_run   # use a new folder; do not write into results/final

# 1. plaintext + A + B: 1k, 2k, 5k, 10k, 20k and all rows, 3 repeats (~30 min)
python src/benchmark.py --isolate --variants A B --repeats 3 --out-dir $OUT --tag ckks

# 2. D: 1k-20k rows, 3 repeats (~12 min)
python src/benchmark.py --isolate --variants paillier_packed --rows 1000 2000 5000 10000 20000 \
    --repeats 3 --out-dir $OUT --tag D

# 3. D: all rows, 1 run (~5 min)
python src/benchmark.py --isolate --variants paillier_packed --rows 57513 --repeats 1 \
    --out-dir $OUT --tag D_full

# 4. C: 1k and 2k rows, 3 repeats (~35 min)
python src/benchmark.py --isolate --variants paillier --rows 1000 2000 --repeats 3 \
    --paillier-max-rows 2000 --out-dir $OUT --tag C

# 5. C: 5k rows, 1 run (~20 min)
python src/benchmark.py --isolate --variants paillier --rows 5000 --repeats 1 \
    --paillier-max-rows 5000 --out-dir $OUT --tag C_5000
```

To plot your own runs, set `RES = Path("results/my_run")` in the first cell of `results_summary.ipynb`. Timings depend on the machine, so expect different latencies but the same errors and sizes.

Note on versions: the `git_commit` column in `results/final` says `2fbbfdd`, because the benchmark script was not yet committed when we ran it. That script was committed right after the run, in `d69bed7`. Later commits change only the logistic regression code and how `PaillierPackedBackend` unpacks its slots (same output), so the current code runs the same experiment.

### Summary of results

All four variants match plaintext closely: the worst relative error is 1e-4 for A, 2e-7 for B and 6e-9 for C and D, and packing (D) returns exactly the same values as C. Packing makes Paillier 33–44× faster, which makes D the fastest variant at 1k rows, though B is still much faster on the full dataset (0.6–3 s vs. 8.5–84 s per query).

## Limitations

- Closed set of operations (no custom queries supported)
- No verification that returned ciphertexts match the declared query, and no check that decrypted values are aggregates, making it not secure against a malicious collaborator.
- No release policy (minimum group size, query budget) and no differential privacy yet.
- CKKS is approximate; Paillier uses fixed-point precision (6 decimals) and needs value and row bounds for packing.
- Paillier cannot multiply ciphertexts, so correlation needs owner-side precomputation or needs centers to be sent.

## Future work

To extend the work done in this project, there are three avenues we recommend.

1. To protect against output and package privacy, we recommend implementing phase two of SECRT, which uses differential privacy (DP) to mask exact results from each collaborator query. Implementing DP would also include performing a sensitivity analysis for each query, which would then be deducted from that collaborator’s privacy budget for the requested columns. This would reduce re-identification risk associated with reconstruction attacks.

2. Our current system does not allow for much collaborator flexibility with the queries they run, which is limiting in an exploratory research environment. To increase flexibility, we recommend creating computation units that can be combined to compose a query. These units would still inform the data owner of the multiplicative depth and post-processing required to perform a composed query.

3. A final extension would be to create a query evaluation system that collaborators could use to estimate the runtime and check the feasibility of custom queries. 

## License
This project uses:
- [TenSEAL](https://github.com/OpenMined/TenSEAL), licensed under Apache 2.0
- [python-paillier](https://github.com/data61/python-paillier), developed by CSIRO's Data61 and licensed under GPLv3

## AI Usage Statement
Due to the short timeline for this project, we used Claude to assist with the implementation of this project. Please see the table below for a record of our chats and reasons for each. Sessions run in Claude Code (inside VS Code) have no share links, so we exported them as Markdown files to a [shared Google Drive folder](https://drive.google.com/drive/folders/1prr44t63h8GcQbBbwwGzNWxV9k9DWZ7x?usp=share_link); the Link column gives the file name in that folder.

| Chat Summary | Reason | Link |
|--|--|--|
| Adjusting the implementation of Op classes to be flexible for different experiments | Iterating more quickly on an idea | https://claude.ai/share/7c55b8b1-0e78-4315-bea4-abbb5f0f4804 |
| Code refactor to split code by responsibility | Cleaning existing code quickly | https://claude.ai/share/d9c256bb-1f5e-4808-bccb-3dcce95e5778 |
| Understanding the project plan and the evaluation tasks, and setting up git branches | Getting started on the evaluation work quickly | [`2026-12-03_055e95ea.md`](https://drive.google.com/drive/folders/1prr44t63h8GcQbBbwwGzNWxV9k9DWZ7x?usp=share_link) |
| Benchmark script and Variant A baseline, merging branches, and planning the logistic regression features | Building the evaluation code and coordinating merges quickly | [`2026-12-03_5e0c0245.md`](https://drive.google.com/drive/folders/1prr44t63h8GcQbBbwwGzNWxV9k9DWZ7x?usp=share_link) |
| Explaining the CKKS `global_scale` parameter | Understanding a library parameter | [`2026-12-09_a4837d0f.md`](https://drive.google.com/drive/folders/1prr44t63h8GcQbBbwwGzNWxV9k9DWZ7x?usp=share_link) |
