[![codecov](https://codecov.io/gh/MIT-LAE/AEIC/graph/badge.svg?token=oOnGuSTTVm)](https://codecov.io/gh/MIT-LAE/AEIC)

# AEIC

Aviation Emissions Inventory Code (AEIC) is used to estimate aviation emissions using an aircraft performance model and a set of missions. It produces inventories that can be sliced by aircraft type, time period, or operating scenario to support analysis and reporting. Core modules cover mission definitions, trajectories, performance models, emissions estimation, gridding, and weather.

## Installation

`AEIC` is not currently available on PyPI, but you can install releases from
GitHub. The latest available version is v3.0.0. If you are using `pip`, do

```shell
pip install git+https://github.com/MIT-LAE/AEIC.git@v3.0.0
```

If you are using `uv`, do

```shell
uv add git+https://github.com/MIT-LAE/AEIC.git@v3.0.0
```

## Local Development

If you intend to develop `AEIC` itself, see the
[developer setup guide](docs/src/developer/tools.md) for the recommended
`uv`-based workflow, test runner configuration, and pre-commit hooks.

## Units and Non-Dimensionals

`AEIC` works in SI units. The only exception is the pressure altitude, which has both SI and imperial flight level representations. All non-dimensional quantities are treated internally as SI.

## Container build

The repository contains an [Apptainer](https://apptainer.org/) container
definition. Assuming that you have Apptainer installed, you can build a
container suitable for running AEIC with:

```
apptainer build aeic.sif Apptainer.def
```

Copy the resulting `aeic.sif` SIF file to the machine where you want to run
AEIC (probably MIT's Engaging cluster). You can the run the AEIC executable
with something like the following Slurm script, which was used to produce AEIC
emissions for OAG flight data. Note how data directories are mounted into the
container using Apptainers `--bind` option:

```
#!/bin/bash

#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8000MB
#SBATCH --hint=nomultithread
#SBATCH --nodes=1
#SBATCH --partition=mit_preemptable
#SBATCH --mail-user=iross@mit.edu
#SBATCH --mail-type=BEGIN,END
#SBATCH --job-name=aeic-run
#SBATCH --output=log/run-%j.out

# This script is designed to run as a job array. It should be submitted with a
# command like:
#
# sbatch --array=1-250 run.sh

if [[ -z $SLURM_ARRAY_JOB_ID ]]
then
    echo NOT RUNNING AS A JOB ARRAY!!!
    exit 1
fi

YEAR=2019
TOTAL_SLICES=1000

OAG=/home/iross/shared/oag-schedules-sqlite
RUN_BASE=/home/iross/data/AEIC
RUN=$RUN_BASE/oag-$YEAR
apptainer run \
  --bind $RUN_BASE/shared-inputs:/inputs --bind $RUN:/job --bind $OAG:/oag \
  $RUN_BASE/aeic.sif run \
  --config-file /inputs/config.toml \
  --performance-selector-dir /inputs/performance \
  --mission-db-file /oag/oag-$YEAR.sqlite \
  --output-store /job/run/slice \
  --slice-count $TOTAL_SLICES \
  --slice-index $((SLURM_ARRAY_TASK_ID - 1))
```
