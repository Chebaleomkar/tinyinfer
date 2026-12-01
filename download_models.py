"""Download the models used by the benchmarks into models/."""
from huggingface_hub import snapshot_download

FILES = ["config.json", "*.safetensors", "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json",
         "tokenizer.model", "special_tokens_map.json", "generation_config.json"]
for repo, local in [("openai-community/gpt2", "models/gpt2"),
                    ("hf-internal-testing/tiny-random-LlamaForCausalLM", "models/tiny-llama-random"),
                    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "models/tinyllama-1.1b")]:
    snapshot_download(repo, local_dir=local, allow_patterns=FILES)
    print("downloaded", repo, "->", local)
