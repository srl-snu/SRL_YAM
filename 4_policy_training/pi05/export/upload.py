# upload the bf16 copy to a private HF repo. Never put a token in code: use `huggingface-cli login` or the HF_TOKEN env var.
#   usage: python upload.py EXPORT_DIR [REPO_ID]
import sys
from huggingface_hub import HfApi
api=HfApi(); r=sys.argv[2] if len(sys.argv)>2 else "kyounginbaik/yam-pi05-booth-9999"
api.create_repo(r, repo_type="model", private=True, exist_ok=True)
print("private:", api.model_info(r).private)
api.upload_folder(repo_id=r, folder_path=sys.argv[1], commit_message="pi05 YAM booth step 9999, bf16 params for inference")
print("UPLOAD_DONE")
