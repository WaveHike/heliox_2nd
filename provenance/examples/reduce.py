import json
import os
from pathlib import Path
from provenance.runtime import asset, event

out = Path(os.environ["PROVENANCE_OUTPUT"])
source = Path(__file__).with_name("numbers.json")
aid = asset("measurements", "input", source, version="fixture-1")
values = json.loads(source.read_text())
result = out / "mean.json"
result.write_text(json.dumps(sum(values) / len(values)))
asset("arithmetic_mean", "output", result, parents=[aid])
event("sample_count", count=len(values))
