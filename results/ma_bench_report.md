# MultiApp-Agent Results

| model | pass | step_acc | args_acc | exact_plan | web_heldout | novel_combo | trained_apps | avg_calls | exec_errors |
|---|---|---|---|---|---|---|---|---|---|
| base | 10.8 | 53.1 | 31.0 | 18.3 | 0.0 | 16.2 | n/a | 4.83 | 20 |
| sft | 2.5 | 6.6 | 6.0 | 0.0 | 0.0 | 3.8 | n/a | 7.32 | 221 |
| grpo | 12.5 | 49.0 | 29.2 | 15.0 | 0.0 | 18.8 | n/a | 5.2 | 12 |

## Per-template pass rate

| tag | steps | base | sft | grpo |
|---|---|---|---|---|
| calendar_multi | 7 | 0.0 | 0.0 | 0.0 |
| multi_app_plan | 8 | 65.0 | 10.0 | 75.0 |
| terminal_fix | 6 | 0.0 | 5.0 | 0.0 |
| text_join_flow | 6 | 0.0 | 0.0 | 0.0 |
| web_db | 5 | 0.0 | 0.0 | 0.0 |
| web_research | 5 | 0.0 | 0.0 | 0.0 |