"""WHELD nursing-home trial, proxy-rated quality of life at nine months."""

import pyreadstat

URL = "https://zenodo.org/records/4964563/files/WHELDballardetalPLOSMedicine.anonsav.sav?download=1"
SHA256 = "644d17079a50cfa8e66aa5b23ed556b6858f0ca46278a9b613f53436ba88f371"
FILENAME = "wheld.sav"
CONTROL = "usual care"


def load(path):
    cols = ["WHELD_ID", "Treat", "DEMQOL_proxy_0", "DEMQOL_proxy_1", "Death_new"]
    data, meta = pyreadstat.read_sav(path, usecols=cols)
    if meta.variable_value_labels["Treat"] != {0.0: "TAU", 1.0: "WHELD"}:
        raise ValueError("Unexpected treatment labels")
    frame = data.set_index("WHELD_ID")
    return frame.assign(
        arm=frame.Treat.map({0: CONTROL, 1: "WHELD"}),
        baseline=frame.DEMQOL_proxy_0,
        margin=frame.DEMQOL_proxy_1 - frame.DEMQOL_proxy_0,
    )
