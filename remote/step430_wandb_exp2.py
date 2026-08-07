"""Upload the Experiment 2 (Agentic tool use) bundle to wandb."""
import glob
import os

import wandb

API_KEY = os.environ.get("WANDB_API_KEY", "")
assert API_KEY, "WANDB_API_KEY not set"

wandb.login(key=API_KEY, relogin=True)
run = wandb.init(
    entity="10pi-fudan-university-school-of-management",
    project="agenticrl",
    job_type="publish",
    name="exp2-agentic-tool-bundle",
    notes="Experiment 2: multi-turn tool-calling agent RL on Qwen3-0.6B (SFT + GRPO with process rewards).",
)

artifact = wandb.Artifact(
    name="exp2-agentic-tool-bundle",
    type="experiment-bundle",
    description="Easy/Multi-step/Hard/Multi-tool calculator-agent SFT+GRPO experiments on 2x RTX 5090.",
    metadata={
        "model": "Qwen/Qwen3-0.6B",
        "task": "multi-turn-tool-agent",
        "hardware": "2x RTX 5090 (sm_120)",
        "framework": "TRL 1.9.2 GRPO (tools)",
        "methods": ["SFT warmup", "GRPO process reward", "GRPO outcome reward", "cold-start GRPO"],
    },
)

base = "/mnt/data/projects/chap11"
for p in sorted(glob.glob(f"{base}/results/agent_math/*.json")):
    rel = os.path.relpath(p, base)
    artifact.add_file(p, name=rel)
for p in sorted(glob.glob(f"{base}/agent_math/data/*.jsonl")):
    rel = os.path.relpath(p, base)
    artifact.add_file(p, name=rel)
for p in sorted(glob.glob("/mnt/data/scripts/step4*.py")) + sorted(glob.glob("/mnt/data/scripts/step4*.sh")):
    artifact.add_file(p, name=f"scripts/{os.path.basename(p)}")
if os.path.exists(f"{base}/EXPERIMENTS_EXP2.md"):
    artifact.add_file(f"{base}/EXPERIMENTS_EXP2.md", name="EXPERIMENTS_EXP2.md")
for p in sorted(glob.glob(f"{base}/agent_math/models/*/adapter_config.json"))[:12]:
    artifact.add_file(p, name=os.path.relpath(p, base))
for p in sorted(glob.glob(f"{base}/agent_math/models/*/adapter_model.safetensors"))[:8]:
    artifact.add_file(p, name=os.path.relpath(p, base))
if os.path.exists(f"{base}/showcase_agentic/index.html"):
    for p in glob.glob(f"{base}/showcase_agentic/*"):
        artifact.add_file(p, name=f"showcase_agentic/{os.path.basename(p)}")

run.log_artifact(artifact)
run.finish()
print("exp2 artifact logged OK")
