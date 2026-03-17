from datasets import load_dataset
from pathlib import Path

def save_split_as_txt(dataset_name="Salesforce/wikitext", config="wikitext-2-raw-v1", out_dir="dataset/wikitext2_raw_txt"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(dataset_name, config)

    for split in ["train", "validation", "test"]:
        file_path = out_path / f"{split}.txt"
        with open(file_path, "w", encoding="utf-8") as f:
            for row in ds[split]:
                text = row["text"]
                if text is not None:
                    f.write(text)
                    f.write("\n")
        print(f"Saved {split} -> {file_path}")

if __name__ == "__main__":
    save_split_as_txt()