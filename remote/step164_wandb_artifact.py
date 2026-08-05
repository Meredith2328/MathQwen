"""Upload the final experiment bundle (paper + results + README) as a wandb artifact."""
import os
import glob
import wandb

API_KEY = os.environ.get("WANDB_API_KEY", "")
assert API_KEY, "WANDB_API_KEY not set"

wandb.login(key=API_KEY, relogin=True)
run = wandb.init(
    entity="10pi-fudan-university-school-of-management",
    project="agenticrl",
    job_type="publish",
    name="chap11-final-bundle",
    notes="Chapter 11 Agentic-RL four-framework experiment bundle: paper, all result JSONs, README.",
)

artifact = wandb.Artifact(
    name="chap11-experiment-bundle",
    type="experiment-bundle",
    description="HelloAgents/DeepSpeed/Megatron-LM/Verl GSM8K GRPO experiments on 2x RTX 5090: paper + results + docs.",
    metadata={
        "frameworks": ["helloagents", "deepspeed", "megatron-lm", "verl"],
        "model": "Qwen/Qwen3-0.6B",
        "task": "gsm8k-grpo",
        "hardware": "2x RTX 5090 (sm_120)",
        "final_acc": {"helloagents_sft": 0.570, "deepspeed": 0.468, "megatron": 0.526, "verl": 0.688},
    },
)

artifact.add_file("/tmp/paper.pdf", name="paper.pdf")
artifact.add_file("/tmp/wandb_final/paper.pdf", name="paper_final.pdf")
artifact.add_file("/tmp/wandb_final/README.md", name="README.md")
artifact.add_file("/tmp/wandb_final/showcase/index.html", name="showcase/index.html")
artifact.add_file("/tmp/wandb_final/showcase/showcase_data.json", name="showcase/showcase_data.json")
artifact.add_file("/tmp/wandb_final/showcase/make_showcase_v2.py", name="showcase/make_showcase_v2.py")
for f in ["fig_framework_compare.png", "fig_verl_curve.png", "fig_case_study.png",
          "fig_transition.png", "fig_improvement.png",
          "fig_cases_success.png", "fig_cases_other.png"]:
    artifact.add_file(f"/tmp/wandb_final/showcase/{f}", name=f"showcase/{f}")
for p in sorted(glob.glob("/mnt/data/projects/chap11/results/*/*.json")):
    rel = os.path.relpath(p, "/mnt/data/projects/chap11")
    artifact.add_file(p, name=rel)
artifact.add_file("/mnt/data/projects/chap11/EXPERIMENTS.md", name="EXPERIMENTS.md")

run.log_artifact(artifact)
run.finish()
print("artifact logged OK")
