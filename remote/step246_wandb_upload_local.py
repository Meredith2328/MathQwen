"""Upload exp1+exp2 results from LOCAL to the agenticrl project artifact."""
import glob
import os

import wandb

KEY = os.environ["WANDB_API_KEY"]
wandb.login(key=KEY, relogin=True)
run = wandb.init(entity="10pi-fudan-university-school-of-management", project="agenticrl",
                 job_type="publish", name="exp12-bundle")
art = wandb.Artifact(name="chap11-experiment-bundle", type="experiment-bundle",
                     description="Adds Experiment 1 (QLoRA 72B) + Experiment 2 (agentic GRPO smoke) results.")
BASE = r"C:\desktoppp\hello-agent\chap11"
for p in glob.glob(os.path.join(BASE, "results", "qlora", "*.json")):
    art.add_file(p, name="results/qlora/" + os.path.basename(p))
for p in glob.glob(os.path.join(BASE, "agent", "data", "*.jsonl")):
    art.add_file(p, name="agent/data/" + os.path.basename(p))
art.add_file(os.path.join(BASE, "README.md"), name="README.md")
art.add_file(os.path.join(BASE, "results", "README.md"), name="results/README.md")
run.log_artifact(art)
run.finish()
print("LOCAL_UPLOAD_OK")
