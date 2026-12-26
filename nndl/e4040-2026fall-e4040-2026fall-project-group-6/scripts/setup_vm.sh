#!/usr/bin/env bash
# One-time setup of the GCP GPU VM (follows the course GCP guide, steps 12-15).
# Run on the VM:  bash scripts/setup_vm.sh
set -e
cd ~

# 1. Miniconda (guide step 12)
if [ ! -d ~/miniconda3 ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
  bash miniconda.sh -b -p ~/miniconda3
  rm miniconda.sh
  ~/miniconda3/bin/conda init bash
fi
source ~/miniconda3/etc/profile.d/conda.sh
conda config --set always_yes yes
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true

# 2. Course environment (guide step 13-14)
conda env list | grep -q '^e4040 ' || conda create -n e4040 python=3.13
conda activate e4040
pip install -q --upgrade pip
pip install -q ipykernel jupyter
python -m ipykernel install --user --name e4040 --display-name "Python (e4040)"

# 3. Project packages
pip install -q "tensorflow[and-cuda]" opencv-python-headless pillow numpy scipy scikit-image matplotlib pandas pyyaml

# 4. Cornell dataset (Kaggle mirror) -> ~/data/cornell
mkdir -p ~/data
if [ ! -d ~/data/cornell/01 ]; then
  cd ~/data
  [ -f cornell.zip ] || curl -sL -o cornell.zip https://www.kaggle.com/api/v1/datasets/download/oneoneliu/cornell-grasp
  # unzip with Python (the VM has no unzip). The raw point clouds (pcdNNNN.txt) are not needed: depth is in d.tiff.
  python -c "
import zipfile
z = zipfile.ZipFile('cornell.zip')
keep = [n for n in z.namelist() if n.endswith(('cpos.txt', 'cneg.txt', 'r.png', 'd.tiff'))]
z.extractall('cornell', members=keep)
print('extracted', len(keep), 'files')
"
  rm cornell.zip
  cd ~
fi
ls ~/data/cornell

# 5. Check the GPU is visible to TensorFlow
python -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
echo SETUP_DONE
