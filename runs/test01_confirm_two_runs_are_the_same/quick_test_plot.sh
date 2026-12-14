#!/bin/bash

python3 runs/test01_confirm_two_runs_are_the_same/plot_output.py \
    --simulation-differentiable output/test01_differentiable_run \
    --simulation-original output/test01_original_run/
