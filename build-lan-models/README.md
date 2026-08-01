# build-lan-models

Building language models from scratch — character-level models trained on a names dataset,
following the "makemore" progression (bigram counts → MLP → deeper nets).

## Contents

| File | Description |
| --- | --- |
| `names.txt` | Training data. 32,032 first names, one per line, lowercase-able ASCII. |
| `Solution.ipynb` | Working notebook. Currently empty. |
| `environment.yml` | Conda environment definition (Python 3.13, PyTorch ≥ 2.6). |

## Setup

```bash
conda env create -f environment.yml
conda activate build-lan-models
```

The Python version is pinned to **3.13** so the environment doesn't drift between
machines. PyTorch declares `requires_python >=3.10` and ships wheels through 3.14;
3.13 has been fully supported (including `torch.compile`) since PyTorch 2.6, hence the
`torch>=2.6` floor.

Register the kernel so the notebook can select it:

```bash
python -m ipykernel install --user --name build-lan-models --display-name "build-lan-models"
```

Launch:

```bash
jupyter lab Solution.ipynb
```

### GPU notes

`environment.yml` installs the default PyTorch wheel:

- **macOS (Apple Silicon)** — MPS backend works out of the box.
- **Linux/Windows + NVIDIA** — install the CUDA build instead. The right index URL
  depends on your driver's CUDA version, so grab the exact command from
  [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/):

  ```bash
  pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cuXXX
  ```

Pick the device at runtime:

```python
import torch

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
```

## Dataset

```python
words = open("names.txt").read().splitlines()
len(words)          # 32033 entries (32032 lines + trailing)
max(len(w) for w in words)
```

Vocabulary is the 26 letters plus a boundary token (`.`), giving 27 symbols for
character-level modeling.

## Adding packages

`environment.yml` is the source of truth. Add the package there, then sync — conda
packages under `dependencies:`, pip-only packages under the nested `- pip:` block:

```yaml
dependencies:
  - python=3.11
  - scikit-learn          # new conda package
  - pip:
      - torch>=2.2
      - transformers      # new pip-only package
```

```bash
conda env update -f environment.yml --prune
```

`--prune` also removes packages you deleted from the file, so the env matches it exactly.

### Ad-hoc installs

For something you're just trying out, install into the active env and add it to
`environment.yml` afterwards:

```bash
conda activate build-lan-models
conda install -c conda-forge <pkg>
pip install <pkg>                     # only if not on conda-forge
```

From inside a notebook, use the `%pip` magic — it targets the kernel's environment,
unlike `!pip`:

```python
%pip install transformers
```

### Rules of thumb

- Prefer conda-forge when the package exists there. Mixing installers for the same
  package breaks dependency resolution.
- Let conda install everything it can *before* pip runs. Conda overwrites pip-installed
  files, not the other way around.
- Snapshot what's actually installed:

  ```bash
  conda env export --from-history > environment.lock.yml
  ```

  `--from-history` records only explicitly requested packages and stays
  cross-platform; a plain export pins OS-specific build strings.

## Managing the environment

Remove it entirely:

```bash
conda env remove -n build-lan-models
```

List envs / show installed packages:

```bash
conda env list
conda list -n build-lan-models
```
