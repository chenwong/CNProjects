import kagglehub

# Download latest version
path = kagglehub.dataset_download("ramachandraudupa/multicancer-dataset")

print("Path to dataset files:", path)