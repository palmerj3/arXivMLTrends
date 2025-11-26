#!/bin/bash

conda create -n arxiv-viz python=3.11 -y
conda activate arxiv-viz
pip install -r requirements.txt
echo "Environment 'arxiv-viz' set up and activated."