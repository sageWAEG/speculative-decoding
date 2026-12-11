#!/bin/bash

export PROJECT_DIR=/scratch/$USER/speculative-decoding

export CONTAINER_DIR=/scratch/$USER/containers

export APPTAINER_BIN="$CONTAINER_DIR/apptainer/bin/apptainer"

export SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif

export OVERLAY="$CONTAINER_DIR/speculative.ext3"

export APPTAINER_TMPDIR="$PROJECT_DIR/cache/apptainer-tmp"
export APPTAINER_CACHEDIR="$PROJECT_DIR/cache/apptainer-cache"

export HF_HOME="$PROJECT_DIR/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

export TRITON_CACHE_DIR="$PROJECT_DIR/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_DIR/cache/torchinductor"
export CUDA_CACHE_PATH="$PROJECT_DIR/cache/cuda"

unset SINGULARITY_BINDPATH
unset SINGULARITY_TMPDIR
unset SINGULARITY_CACHEDIR

mkdir -p \
    "$APPTAINER_TMPDIR" \
    "$APPTAINER_CACHEDIR" \
    "$HF_HOME" \
    "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" \
    "$CUDA_CACHE_PATH"

chmod 700 "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
