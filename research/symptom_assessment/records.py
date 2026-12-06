"""Decode the WHELD arms and the Abbey Pain Scale and agitation domain."""

import pyreadstat

FILE = "wheld.sav"
URL = "https://zenodo.org/records/4964563/files/WHELDballardetalPLOSMedicine.anonsav.sav?download=1"
SHA = "644d17079a50cfa8e66aa5b23ed556b6858f0ca46278a9b613f53436ba88f371"
N = (443, 404)
HIGH = 18


def decode(path):
    d, meta = pyreadstat.read_sav(path)
    if meta.variable_value_labels["Treat"] != {0.0: "TAU", 1.0: "WHELD"}:
        raise ValueError("Unexpected WHELD arm labels")
    return d.rename(
        columns={
            "WHELD_ID": "key",
            "Treat": "arm",
            "APS_total_0": "baseline",
            "APS_total_1": "outcome",
            "NPI_NH_C_0": "companion",
            "NPI_NH_C_1": "followup_companion",
            "Death_new": "death",
        }
    )[["key", "arm", "baseline", "companion", "outcome", "followup_companion", "death"]]
