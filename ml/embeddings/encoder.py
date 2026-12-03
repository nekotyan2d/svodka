from pathlib import Path

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_DIR = Path(__file__).resolve().parent / "assets" / "model"
DIMENSIONS = 384
VERSION = f"embedding-multilingual-e5-small-{MODEL_REVISION[:12]}-mean-v1"
MAX_TOKENS = 512
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "sentencepiece.bpe.model")


def download_model():
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=MODEL_DIR,
                             allow_patterns=MODEL_FILES)


class EmbeddingEncoder:
    version = VERSION

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(2)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True).eval()
        if self.model.config.hidden_size != DIMENSIONS:
            raise ValueError(f"Embedding model must produce {DIMENSIONS} dimensions")

    def __call__(self, title, description):
        text = "\n".join(part.strip() for part in (title, description) if part and part.strip())
        if not text:
            raise ValueError("An article embedding requires a title or a description")
        inputs = self.tokenizer("passage: " + text, truncation=True, max_length=MAX_TOKENS,
                                return_tensors="pt")
        with self.torch.inference_mode():
            states = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (states * mask).sum(1) / mask.sum(1)
            vector = self.torch.nn.functional.normalize(pooled, p=2, dim=1)[0]
            if not self.torch.isfinite(vector).all() or not self.torch.any(vector):
                raise ValueError("Embedding model returned an invalid vector")
            return vector.tolist()
