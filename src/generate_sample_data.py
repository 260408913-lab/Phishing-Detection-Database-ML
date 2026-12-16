from pathlib import Path
import numpy as np
import pandas as pd

# Saves a sample dataset CSV into the empty data/ folder
OUTPUT_CSV = Path(__file__).resolve().parent.parent / "data" / "dataset_phishing.csv"


def generate_sample_csv(output_path: Path = OUTPUT_CSV, n_rows: int = 400) -> Path:
    rng = np.random.default_rng(42)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    is_phishing = rng.integers(0, 2, size=n_rows)
    urls = [
        f"http://secure-login-verify-{i}.example-check.com/auth" if flag == 1
        else f"https://www.example-portal-{i}.org/home"
        for i, flag in enumerate(is_phishing)
    ]

    df = pd.DataFrame(
        {
            "url": urls,
            "url_length": np.where(is_phishing == 1, rng.integers(55, 130, size=n_rows), rng.integers(18, 55, size=n_rows)),
            "num_dots": np.where(is_phishing == 1, rng.integers(3, 7, size=n_rows), rng.integers(1, 3, size=n_rows)),
            "has_https": np.where(is_phishing == 1, rng.choice([0, 1], size=n_rows, p=[0.75, 0.25]), rng.choice([0, 1], size=n_rows, p=[0.15, 0.85])),
            "suspicious_keywords": np.where(is_phishing == 1, rng.integers(1, 5, size=n_rows), rng.integers(0, 2, size=n_rows)),
            "status": np.where(is_phishing == 1, "phishing", "legitimate"),
        }
    )

    df.to_csv(output_path, index=False)
    print(f"Created sample dataset at: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_sample_csv()