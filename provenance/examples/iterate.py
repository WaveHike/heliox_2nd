import os
from pathlib import Path
from provenance.runtime import asset, event
from provenance.storage import read

out = Path(os.environ["PROVENANCE_OUTPUT"])
settings = read(out.parent / "provenance/spec.json")["config"]
start = Path(__file__).with_name("numbers.json")
parents = [
    asset("initial_state", "input", start),
    asset("update_schedule", "input", Path(__file__)),
]
value = read(start)[0]
for i in range(settings["steps"]):
    value = (value + 2 / value) / 2
    checkpoint = out / ("step-%d.txt" % i)
    checkpoint.write_text(str(value))
    parents = [asset("scalar_state", "intermediate", checkpoint, parents=parents)]
    event("iteration", index=i, residual=value * value - 2)
