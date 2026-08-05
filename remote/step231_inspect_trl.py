from trl import SFTTrainer, SFTConfig
import inspect
from dataclasses import fields

print("SFTTrainer.__init__ params:")
print(list(inspect.signature(SFTTrainer.__init__).parameters.keys()))
print()
print("SFTConfig all fields:")
for f in fields(SFTConfig):
    print(" ", f.name)
