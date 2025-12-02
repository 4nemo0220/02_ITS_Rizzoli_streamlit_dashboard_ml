# save_iris_dataset.py
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris

DATA_DIR = Path("data/iris")
DATA_DIR.mkdir(parents=True, exist_ok=True)

def main():
    iris = load_iris(as_frame=True)
    df = iris.frame  # contiene le feature + colonna 'target'

    out_path = DATA_DIR / "iris.csv"
    df.to_csv(out_path, index=False)
    print(f"Iris salvato in: {out_path.resolve()}")

if __name__ == "__main__":
    main()
