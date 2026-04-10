# DiffSyynth-Studio MUSA Patch
## Installation

DiffSynth-Studio-musa-patch is a patch for DiffSynth-Studio accelerating on Moore Threads graphics cards.Some environmental dependencies are needed:

```bash
# torch_musa
git clone <TORCH_MUSA_REPO_URL>
cd torch_musa
bash build.sh # main branch is fine now

# clone DiffSynth-Studio
git clone https://github.com/modelscope/DiffSynth-Studio
git checkout -b dev/musa

# clone DiffSynth-Studio-musa-patch
cd DiffSynth-Studio
git clone https://<REPOSITORY_URL> DiffSynth-Studio-musa-patch

uv venv --python 3.10 --system-site-packages
source .venv/bin/activate
uv pip install --no-deps -r requirements.txt
cd ..
uv pip install -e DiffSynth-Studio-musa-patch --no-deps
uv  pip install -e . --no-deps
```