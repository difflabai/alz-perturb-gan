"""Read the randomized galantamine–donepezil contrasts in the original scales."""

import csv
import json
import sys
from compare import ROOT, save

sys.path.insert(0, str(ROOT.parent / "local_risk"))
from calibrate import observed_effect


def direct():
    with (ROOT / "cognitive_changes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["active"] = "galantamine"
        row["control"] = "donepezil"
        row["contrast"] = float(row["galantamine"]) - float(row["donepezil"])
    return rows


if __name__ == "__main__":
    save("direct.csv", direct())
    # Arm order is galantamine followed by donepezil. A larger ADL change is better.
    results = {
        "Zhang 2012": {
            "ADCS_ADL_change": [2.0, 3.1],
            "nausea": observed_effect(15, 116, 25, 117),
            "AE_withdrawal": observed_effect(6, 116, 10, 117),
        },
        "Jones 2004": {
            "DAD_change": [-0.4, 1.6],
            "nausea_percent": [23.2, 15.6],
        },
        "Wilcock 2003": {
            "overall_ADAS_cog_between_groups_significant": False,
            "BADLS_between_groups_significant": False,
            "alternative_signed_contrast": 1.21,
        },
    }
    (ROOT / "clinical.json").write_text(json.dumps(results, indent=2) + "\n")
