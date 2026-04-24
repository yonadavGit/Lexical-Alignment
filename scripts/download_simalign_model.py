from pathlib import Path
import sys

from huggingface_hub import snapshot_download


MODEL_ALIASES = {
    "bert": "bert-base-multilingual-cased",
    "xlmr": "xlm-roberta-base",
}


def main():
    model_arg = sys.argv[1] if len(sys.argv) > 1 else "bert"
    model_id = MODEL_ALIASES.get(model_arg, model_arg)
    model_dir = Path(__file__).resolve().parents[1] / "models" / model_id

    allow_patterns = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "sentencepiece.bpe.model",
    ]

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=model_id,
        local_dir=model_dir,
        allow_patterns=allow_patterns,
    )
    print(path)


if __name__ == "__main__":
    main()
