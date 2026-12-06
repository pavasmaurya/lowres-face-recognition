from huggingface_hub import hf_hub_download
import os

# Create the directory if it doesn't exist
os.makedirs("./weights", exist_ok=True)

# This is the specific 12M ArcFace pretrained backbone you need
path = hf_hub_download(
    repo_id="kartiknarayan/PETALface", 
    filename="swin_arcface_webface12m/model.pt", 
    local_dir="./weights"
)

print(f"Model downloaded to: {path}")