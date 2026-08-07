"""Upload MultiApp-Agent artifacts (data, results, analysis) to W&B."""
import argparse
import json

import wandb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="agenticrl")
    ap.add_argument("--entity", default="10pi-fudan-university-school-of-management")
    ap.add_argument("--root", default="/mnt/data/projects/chap11/ma_bench")
    ap.add_argument("--name", default="ma_benchmark_final")
    args = ap.parse_args()

    run = wandb.init(project=args.project, entity=args.entity,
                     name=f"{args.name}-artifacts", job_type="archive", reinit=True)
    art = wandb.Artifact("multiapp-agent", type="dataset", description="MultiApp-Agent benchmark + results")
    art.add_dir(f"{args.root}/data", name="data")
    art.add_dir(f"{args.root}/results", name="results")
    art.add_dir(f"{args.root}/analysis", name="analysis")
    run.log_artifact(art)
    run.finish()
    print("MA_WANDB_ARTIFACT_OK")


if __name__ == "__main__":
    main()
