# Nas_ImpactX_on_SeedlingDataset

Quick notes to run the project on Windows:

- Dataset path is resolved automatically to `seedling dataset/` next to the scripts. Keep the three class folders inside it.
- Training/eval/visualization outputs are saved under the `result/` folder.
- Install dependencies first using the included requirements.txt.

## Setup

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; pip install --upgrade pip ; pip install -r requirements.txt
```

## Train

```powershell
python train.py
```

## Evaluate

```powershell
python evaluate.py
```

## Visualize

```powershell
python visualize.py
```

If you use CPU only, the scripts will automatically map saved checkpoints with `map_location`.
