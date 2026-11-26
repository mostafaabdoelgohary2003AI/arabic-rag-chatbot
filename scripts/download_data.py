"""Download XQuAD Arabic (google/xquad, config xquad.ar) into data/xquad_ar.parquet."""
import os
import pandas as pd
from huggingface_hub import hf_hub_download
p = hf_hub_download("google/xquad", "xquad.ar/validation-00000-of-00001.parquet", repo_type="dataset")
df = pd.read_parquet(p)
os.makedirs("data", exist_ok=True)
df[["id", "context", "question", "answers"]].to_parquet("data/xquad_ar.parquet")
print(df.shape)
