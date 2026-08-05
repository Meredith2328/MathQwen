import os
import wandb

api = wandb.Api(api_key=os.environ["WANDB_API_KEY"])
a = api.artifact("10pi-fudan-university-school-of-management/agenticrl/chap11-experiment-bundle:latest")
print("artifact:", a.name, "version", a.version, "created", a.created_at, "size", a.size)
files = sorted(f.name for f in a.files())
print("total files:", len(files))
for f in files:
    if "paper" in f or "showcase" in f or "README" in f:
        print("  ", f)
