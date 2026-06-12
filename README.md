
# Overview

This repository contains the code for an interpretable deep learning framework for Parkinson's disease detection from digital handwriting signals. It implements a CNN with stroke-level segmentation trained on data captured via a sensor-integrated pen, and applies dual Explainable AI methods (Integrated Gradients and Occlusion analysis) to identify the kinematic features and stroke phases most discriminative of PD.

## Findings

1. CNN with stroke-level segmentation achieved high classification accuracy for PD detection
2. Pen pressure and pen angle were the most discriminative features, confirmed by both Integrated Gradients and Occlusion analysis
3. According to attribution score analysis via integrated gradients and occlusion, falling phase of pen pressure (stroke release) was the most informative feature
4. Spatial constraint tasks (writing between parallel lines) yielded the highest discriminant accuracy
5. The framework provides clinician-interpretable insights, supporting digital handwriting as a scalable tool for PD screening and monitoring

## Experiments

- Participants (50 PD patients and 50 healthy controls) completed 15 handwriting tasks on standard paper, divided into multi-stroke (repeated pen lifts) and single-stroke (continuous drawing without lifting the pen) categories
- Task 3 was excluded due to inconsistent instruction compliance, leaving 14 usable tasks
- Only the 8 multi-stroke tasks (Tasks 1–2 and 4–9) were used for analysis, as stroke-level segmentation requires discrete pen-lift event

## Data

### Data description:

The dataset consists of CSV files, with one file per participant–task pair. Each file is a time-series table where rows represent timesteps and columns represent features.

For the experiment, both the original signals from the CSV files and derived values (e.g., pairwise combinations such as products and magnitudes) were used:

| Category        | Type                | Features |
|----------------|---------------------|----------|
| Raw            | Pressure      | Pressure |
| Raw            | Angle      | Angle |
| Raw            | Acceleration       | AccelX, AccelY, AccelZ |
| Raw            | Gyro           | GyroX, GyroY, GyroZ |
| Derived (Accel)| Pairwise products   | AccelX_mul_AccelY, AccelY_mul_AccelZ, AccelZ_mul_AccelX |
| Derived (Accel)| Pairwise magnitudes| AccelXY, AccelYZ, AccelXZ |
| Derived (Accel)| Combined            | AccelXYZ_mul, AccelXYZ |
| Derived (Gyro) | Pairwise products   | GyroX_mul_GyroY, GyroY_mul_GyroZ, GyroZ_mul_GyroX |
| Derived (Gyro) | Pairwise magnitudes| GyroXY, GyroYZ, GyroXZ |
| Derived (Gyro) | Combined            | GyroXYZ_mul, GyroXYZ |

### Segmentation of data:

The experiment supports multiple data segmentation strategies based on the pressure signal. The following options are available:

- Stroke-level segmentation at `pressure=0` - keep zeroes following strokes (most effective)
  
  <img src="docs/images/image-1.png" width="600">

- Stroke-level segmentation at `pressure=0` - remove zeros between strokes

  <img src="docs/images/image-2.png" width="600">

- Word-level segmentation - per writing task, determine n written characters, and divide the file by n largest pressure=0 spaces

  <img src="docs/images/image-5.png" width="600">

- Fixed-length segmentation (default length of 200)

  <img src="docs/images/image-3.png" width="600">
  

- Stroke Phase segmentation (rising, horizontal, falling pressure sections)

  <img src="docs/images/image-4.png" width="600">

The segmentation method can be selected via the configuration file.

Note: The above plots were created using the script `sequencing_visualizations.py`, described in further detail in the section of this document titled "Create sequencing method visualizations".

<br>

## Setup for running code

### Create environment ([Anaconda](https://www.anaconda.com/download) installation required)

```bash
conda create -n env-name python=3.10
conda activate env-name
pip install -r requirements.txt
```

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

```bash
use_wandb: true
```

2. Configure sweep

Edit:

```bash
sweep.yaml # Set params to sweep inside this file
```

3. Start sweep

```bash
wandb sweep sweep.yaml
```

4. Run sweep

```bash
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

- Find the script `analyze_features.py` inside the folder `plots/main`.
- Place the model weights (.pth) and corresponding config.yaml to somewhere, then edit `MODEL`, `model_path`, and `config_path` in `analyze_features.py` to point to the model you want to analyze.
- Also edit the parameter `ATTRIBUTION` to switch between Integrated Gradients (IG) and Occlusion. Explanation for other parameters are in the code comments.

- Run:

```bash
cd plots/main
python analyze_features.py
```

- Plots will be saved in `plots/main/attribution_plots/IG/` or `plots/main/attribution_plots/Occlusion/`.

<br>

## Create task rank plot

- Find the script `task_rank.py` inside the folder `plots/main`.

- Edit `model_path` and `config_path` in `task_rank.py` to point to the model you want to analyze.

- Then run:

```bash
cd plots/main
python task_rank.py
```

Task rank plot `task_accuracies_plot.png` will be saved inside `plots/main/task_rank_results` folder.

<br>

## Create sequencing method visualizations

- Find the script `sequencing_visualizations.py` inside the folder `plots/supplementary`.

- `sequencing_visualizations.py` generates example plots demonstrating the five sequencing methods implemented in the project, described in the "Overview" section of this document under "Segmentation of data".

- Run:

```bash
cd plots/supplementary
python sequencing_visualizations.py
```

- Example visualizations for all five sequencing methods will be generated and saved to the output directory `plots/supplementary/sequencing_plots`.
- These plots can be used to compare the behavior and resulting sequence order of each method.