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
├── data/_ina # OPTIONAL if running with 'in air' data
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
├── data/_ina # OPTIONAL dataset if running with 'in air'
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