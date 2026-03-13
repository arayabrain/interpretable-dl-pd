# Setup and example of use

### Create environment (anaconda)

```bash
conda create -n pjt-name python=3.10
conda activate pjt-name
pip install -r requirements.txt
```

### Save dataset
```bash
.
├── data/ # Save dataset here (CTL, PD csv data into respective directories)
│   └── CTL/
│   └── PD/
├── data_ina # OPTIONAL if running with 'in air' data
│   └── CTL/
│   └── PD/
```

### Train model
*Update config/config.yaml to change segmenation method, model, tasks, train parameters, etc.
```bash
# inside pjt-name conda env
python train.py
```

### Directory structure

```bash
.
├── configs/
│   └── config.yaml
├── data/ # dataset
│   └── CTL/ 
│   └── PD/
├── data_ina # OPTIONAL dataset if running with 'in air'
│   └── CTL/ 
│   └── PD/
├── models/
│   └── model.py
├── notebooks/ # Jupyter notebooks for exploration
├── tests/ # Unit tests
├── .gitignore
├── README.md
├── LICENSE
├── requirements.txt
└── train.py
```

### View training results

```bash
python -m tensorboard.main --logdir=outputs/
```

### Create attribution (IG, Occlusion) plots

- First, place the model weights (.pth) and corresponding config.yaml to somewhere, then edit `MODEL`, `model_path`, and `config_path` in `analyze_features.py` to point to the model you want to analyze.
- Also edit the parameter `ATTRIBUTION` to switch between Integrated Gradients (IG) and Occlusion. Explanation for other parameters are in the code comments.

- Then run:
```bash
python analyze_features.py
```

- Plots will be saved in `attribution_plots/IG/` or `attribution_plots/Occlusion/`.

### Create task rank plot (slide 30 in the report)

- Edit `model_path` and `config_path` in `task_rank.py` to point to the model you want to analyze.

- Then run:
```bash
python task_rank.py
```

### Evaluate likelihood of PD per test sample

- Run the following:
```bash
python eval_pd_prob.py --config <model_config>.yaml --model <model>.pth
```

- Results saved in file `<model>_pd_prob.csv`