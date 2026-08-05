import os
import wandb

api = wandb.Api(api_key=os.environ["WANDB_API_KEY"])
runs = api.runs("10pi-fudan-university-school-of-management/agenticrl")
print("total runs:", len(runs))
for r in sorted(runs, key=lambda x: x.created_at):
    print(f"{r.created_at[:19]}  {r.name:32s} state={r.state} summary_acc={r.summary.get('val-core/openai/gsm8k/acc/mean@1', '')}")
