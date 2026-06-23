import sys
sys.path.insert(0, r"D:\npslop")

from npslop.config import PROJECT_ROOT, DATA_DIR, MODELS_DIR
print(f"Config OK — Root: {PROJECT_ROOT}")

from npslop.dataset import load_jsonl, clean_text, build_dataset
recs = load_jsonl(DATA_DIR / "ne_wiki_pre2020.jsonl")
print(f"Dataset OK — {len(recs)} Wikipedia articles")

from npslop.train import StatisticalBaseline, JsonlDataset
print("Train module OK")

from npslop.evaluate import in_domain_eval, cross_domain_eval
print("Evaluate module OK")

print("\nAll modules verified OK")
