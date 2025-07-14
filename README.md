# NeuroAI Python project template

### Create environment (anaconda)

```bash
conda create -n pjt-name python=3.10
conda activate pjt-name
pip install -r requirements.txt
```

### Directory structure

```bash
.
├── configs/
│   └── config.yaml
├── data/ # Where to put your data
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