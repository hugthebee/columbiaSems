# ECBM E4040 Fall 2026 Assignment 2

Assignment 2 is a sequence of experiments in how neural networks learn. You
will begin with a small CIFAR-10 setting where optimizer behavior is easy to
inspect. Then you will carry one EuroSAT dataset through three views of the
problem: generalization, spatial structure, and label-preserving augmentation.
Task 5 removes most of the scaffolding and asks you to run an independent
bottle-classification competition workflow.

Treat the notebooks as a field record. When a curve surprises you, keep it.
Explain what happened from the evidence instead of smoothing it into the answer
you expected.

Assignment 2 is distributed through Classroom 50. Complete the five task
notebooks and the requested Python TODOs in this repository, commit your work,
and submit the repository through Gradescope. Follow the course's repository
naming and cloud-evidence instructions on CourseWorks.

## Environment Setup on GCP

Once you have setup your GCP VM execute the following command in the conda environment to install libraries required for the assignment. 

You can setup the GCP using the instructions provided [here](https://github.com/ecbme4040/GCPSetup_E4040Fall2026_repo.git) 

```
pip install -r requirements.txt
```

## Prepare EuroSAT for Tasks 2 through 4

Tasks 2, 3, and 4 share one prepared EuroSAT RGB package. From the `assignment2`
directory, run:

```bash
python scripts/fetch_eurosat.py
```

The setup script downloads approximately 221 MB to the ignored path
`data/eurosat_rgb_e4040_seed4040.npz`. It streams through a temporary `.part`
file, verifies the pinned byte size and SHA-256 digest, and installs the file
atomically. If you run the command again, it accepts an already-valid local copy
without using the network.

Expected SHA-256:

```text
580c3cb5394e407bd38fb86e8ae1cb50cfb182746ce78675f83469422a9ea205
```

The notebooks never download data. If one reports that the package is missing
or invalid, run the setup command again. If setup still fails, remove only a
stale `.part` file, confirm that at least 250 MB of disk space is free, and
contact the course staff with the complete error message.

## Attribution

EuroSAT comes from Zenodo record `7711810` (DOI `10.5281/zenodo.7711810`).
Dataset licensing, paper citations, and Copernicus attribution are recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
