import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 离线模式，不访问网络
from huggingface_hub import snapshot_download
# 会把仓库快照下载到 cache_dir 下，allow_patterns 用于只保留指定子路径
snapshot_download(
    repo_id="TRI-ML/prismatic-vlms",
    repo_type="model",
    revision="main",
    allow_patterns=["prism-dinosiglip-224px+7b/*"],
    local_dir="prism-dinosiglip-224px-7b",          # <-- 把下载结果写到这里（直接放文件）
    local_dir_use_symlinks=False               # 复制真实文件而不是创建符号链接
)
print("下载完成 -> /path/to/local/folder")