import os
from huggingface_hub import hf_hub_download

# Create local directories
output_dir = "models"
os.makedirs(output_dir, exist_ok=True)
os.makedirs("test_images", exist_ok=True)

models_to_download = [
    {
        "repo_id": "killuminati1/construction-ppe-yolov8",
        "filename": "best.pt",
        "local_name": "killuminati1_ppe.pt"
    },
    {
        "repo_id": "Hansung-Cho/yolov8-ppe-detection",
        "filename": "best.pt",
        "local_name": "hansung_ppe.pt"
    },
    {
        "repo_id": "baskarmother/yolov8-ppe-construction",
        "filename": "best.pt",
        "local_name": "baskarmother_ppe.pt"
    },
    {
        "repo_id": "melihuzunoglu/ppe-detection",
        "filename": "best.pt",
        "local_name": "melihuzunoglu_ppe.pt"
    },
    {
        "repo_id": "mancalazure/construction-ppe-safety",
        "filename": "best.pt",
        "local_name": "mancalazure_ppe.pt"
    },
    {
        "repo_id": "qualcomm/PPE-Detection",
        "filename": "PPE-Detection.onnx",
        "local_name": "qualcomm_ppe.onnx"
    }
]

print("=== Resuming / Downloading PPE Models ===\n")

for item in models_to_download:
    repo_id = item["repo_id"]
    filename = item["filename"]
    local_name = item["local_name"]
    final_path = os.path.join(output_dir, local_name)
    
    # Skip if already downloaded
    if os.path.exists(final_path):
        print(f" [SKIPPED] {local_name} already exists.")
        continue

    print(f"Downloading [{filename}] from {repo_id}...")
    try:
        downloaded_file = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=os.path.join(output_dir, "_cache")
        )
        
        # Copy to final destination name
        import shutil
        shutil.copy(downloaded_file, final_path)
        print(f" [SUCCESS] Saved to -> {final_path}\n")
        
    except Exception as e:
        print(f" [ERROR] Failed to download {filename} from {repo_id}: {e}\n")

print("=== Process Complete! Check your 'models/' folder. ===")