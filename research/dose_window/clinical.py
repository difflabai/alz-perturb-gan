"""Calculate the absolute discontinuation difference in the LEADe trial."""

import json
import sys

from prepare import ROOT

sys.path.insert(0, str(ROOT.parent / "benefit_harm_transfer"))
from compare import difference

m = json.loads((ROOT / "clinical_source.json").read_text())
effect, lo, hi = difference(
    m["active_ae_discontinuations"],
    m["active_safety_n"],
    m["control_ae_discontinuations"],
    m["control_safety_n"],
)
result = {
    "active_fraction": m["active_ae_discontinuations"] / m["active_safety_n"],
    "placebo_fraction": m["control_ae_discontinuations"] / m["control_safety_n"],
    "risk_difference": effect,
    "newcombe_lower95": lo,
    "newcombe_upper95": hi,
}
(ROOT / "clinical.json").write_text(json.dumps(result, indent=2) + "\n")
