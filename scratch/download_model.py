from huggingface_hub import hf_hub_download, snapshot_download

file_path = hf_hub_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    filename="config.json",
)
print("Single file:", file_path)

folder = snapshot_download(repo_id="sentence-transformers/all-MiniLM-L6-v2")
print("Full repo:", folder)
