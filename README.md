# Setup and example of use

<br>

### Create environment (anaconda)

```bash
conda create -n env-name python=3.10
conda activate env-name
pip install -r requirements.txt
```

<br>

### Save dataset
Note: dataset classifies CTL, PD by filename (files starting with CTL → CTL class, starting with PD → PD class )
```bash
# Save dataset csvs to data folder:
.
├── data/
│   └── <filename>.csv # Example: CTL1_SMP_RL_20220801163522_【task2】.csv
│   └── <filename>.csv
│   └── ...

# Data files can be nested inside folders (all files will be located and loaded)
.
├── data/
│   └── task1/
│       └── <filename>.csv # Example: CTL1_SMP_RL_20220801163522_【task1】.csv
│       └── <filename>.csv
│   └── task2/
│       └── <filename>.csv # Example: CTL1_SMP_RL_20220801163522_【task2】.csv
│       └── <filename>.csv
```

<br>

## Train model
*Update config/config.yaml to change segmenation method, model, tasks, train parameters, etc.
```bash
# inside env-name conda env (after `conda activate env-name`)
python kfold_train_val.py
```
*Note: `train.py` is deprecated - please disregard.

<br>

## View training results

```bash
# Results are appended to the following:
.
├── outputs/
│   └── <datetime of training>/ # Example: 2026-03-10_12-12-56/
│       └── debug_splits/
│           └── fold<n>_participants.csv # List of participants per fold
│           └── test_participants.csv # List of test set participants
│       └── config.yaml # Model config values
│       └── <training run name>_summary.csv # Result val/test accuracies per each fold
│   └── fold<n>/
│       └── <Training log file> # Example: events.out.tfevents... (use for Tensorboard visualizations) 
│   └── models/
│       └── <model name>.pth # Example: ConvBlockClassifier_fold1_epoch5_best.pth
```

```bash
# To view Tensorboard output:
python -m tensorboard.main --logdir=outputs/
```
<br>

## Train model using WandB Sweep
Note: This requires a Weights & Biases (wandb) account. 
Run `wandb login` and paste the API key (from wandb.ai) before training.


1. Enable WandB
In configs/config.yaml:
```
use_wandb: true
```
2. Configure sweep
Edit:
```
sweep.yaml # Set params to sweep inside this file
```
3. Start sweep
```
wandb sweep sweep.yaml
```
4. Run sweep
```
python sweep_runner.py
```
Notes:
- Training is still run via kfold_train_val.py
- Metrics (train/val loss + acc) are logged to WandB
- K-fold results (latest + best) are saved to CSV
- Model saving follows save_mode in config

<br>

## Evaluate likelihood of PD per test sample
- Save evaluation data to a folder
- Run the following (pass evaluation data folder after `--data` arg):
```bash
python eval_pd_prob.py --data <evaluation data folder> --config <model_config>.yaml --model <model>.pth
```

- Results are saved in `eval_results/<model>_pd_prob.csv`.

<br>

## Create attribution (IG, Occlusion) plots

- First, place the model weights (.pth) and corresponding config.yaml to somewhere, then edit `MODEL`, `model_path`, and `config_path` in `analyze_features.py` to point to the model you want to analyze.
- Also edit the parameter `ATTRIBUTION` to switch between Integrated Gradients (IG) and Occlusion. Explanation for other parameters are in the code comments.

- Then run:
```bash
python analyze_features.py
```

- Plots will be saved in `attribution_plots/IG/` or `attribution_plots/Occlusion/`.

<br>

## Create task rank plot

- Edit `model_path` and `config_path` in `task_rank.py` to point to the model you want to analyze.

- Then run:
```bash
python task_rank.py
```

