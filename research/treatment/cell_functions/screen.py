"""Describe potential functional readouts in ChEMBL 37 without reading the activity values."""

import re

# This is a broad inventory. Qualifying a readout requires manual review.
PATTERNS = {
    "copd": {
        "cilia": r"mucociliar\w*|ciliary beat\w*|cili(?:ary|a) (?:movement|motility)|mucus (?:transport|velocity|hydration|clearance|viscosity)|airway surface liquid|ciliostatic",
        "secretion": r"muc5[ab][c]?\w*|muc 5[ab][c]?\w*|mucin (?:secretion|production|release|expression|synthesis)|mucus (?:secretion|production|release|expression|synthesis)|goblet cell (?:metaplasia|hyperplasia|differentiation)",
        "airway": r"bronchodilat\w*|bronchoprotect\w*|bronchoconstrict\w*|bronchospasm\w*|(?:airway|tracheal|bronchial|trachea|bronchus|bronchi|tracheobronchial).{0,85}(?:relax\w*|constrict\w*|contract\w*|spasm\w*|resist\w*|tone)|(?:relax\w*|constrict\w*|contract\w*|spasm\w*|antibronch\w*).{0,85}(?:airways?|trache\w*|bronch\w*)",
        "repair": r"(?=.*(?:lung|bronch\w*|airway\w*|alveolar|respiratory|copd|cigarette smoke|beas 2b|16hbe\w*|nhbe|hbec))(?=.*(?:wound|repair|barrier|permeability|trans\w* epithelial|migrat\w*|regener\w*|teer|epithelial integrity|closure|spheroid\w*|organoid\w*|bronchosphere\w*))",
        "breathing": r"fev ?1\w*|forced (?:expiratory|vital) \w*|spirometr\w*|lung function|pulmonary function|copd|emphysema\w*|chronic obstructive pulmonary|dyspn\w*|bronchitis",
    },
    "osteo": {
        "resorption": r"osteoclast\w*|osteo clast\w*|bone resor\w*|bone pit\w*|osteoly\w*|resorption (?:pit|of bone|of dentine)|dentin\w* resorption|tartrate resistant acid phosphatase|denti(?:ne|n) pit|bone degradation|anti resorptive\w*|antiresorptive\w*",
        "formation": r"osteoblast\w*|osteo blast\w*|osteogeni\w*|bone formation|osteoinduc\w*|mineralization|mineralisation|osteoid|mc3t3\w*|hmsc\w*|saos ?2|osteocyt\w*",
        "structure": r"bone (?:mineral|density|volume|mass|strength|turnover|loss|growth|healing|fracture)|bone specific alkaline|bone alkaline|osteoporosis|osteoporotic|trabecul\w+ bone|cortical bone|fragility fracture\w*|fracture healing|bmd|osteopeni\w*|procollagen type i n terminal|osteocalcin|serum ctx",
    },
    "alz": {
        "neurite": r"neurit\w*|dendritic (?:spine|branch\w*|complexity|arbor\w*|growth|length)|axon\w* (?:growth|degeneration|length|outgrowth|branching|regeneration|loss)|synaptogenesis|synap\w* (?:density|number|loss|function\w*|plasticity|potentiation|marker\w*)|long term potentiation|hippocampal ltp",
        "neuron": r"(?=.*(?:neuron\w*|neural|hippocamp\w*|neuroprotect\w*|sh sy5y|cortical|pc ?12))(?=.*(?:survival|viab\w*|protect\w*|neuroprotect\w*|rescu\w*|cell death|degeneration|atrophy))",
        "amyloid tau": r"(?=.*(?:amyloid\w*|abeta\w*|a beta\w*|a ?(?:42|40)|a ?1 (?:40|42)|tau\w*|mapt|ptau\w*))(?=.*(?:secret\w*|releas\w*|produc\w*|express\w*|reduc\w*|generat\w*|clearance|phosphor\w*|uptake|synthes\w*|accumulat\w*|level\w*|lower\w*|hyperphosphorylat\w*|free tau))",
        "memory": r"learning and memory|spatial memory|memory (?:impairment|retention|deficit\w*|enhanc\w*|performance|test\w*)|recognition memory|improv\w+ (?:cognition|memory)|cognitive (?:decline|function|impairment|performance)|alzheimer\w* disease|adas cog\w*|mini mental state|cognitive deficit\w*|memory loss|anti amnes\w*",
    },
}


def clean(s):
    return re.sub(
        "[^a-z0-9]+", " ", s.lower().replace("β", "beta").replace("α", "alpha")
    ).strip()


def compile_patterns(study):
    # Positive lookaheads need only run at the start of the normalized string.
    return [
        (
            tag,
            re.compile(pattern)
            if pattern.startswith("(?=")
            else re.compile(r"\b(?:" + pattern + r")\b"),
        )
        for tag, pattern in PATTERNS[study].items()
    ]


def topics(patterns, text):
    t = clean(text)
    return [
        tag
        for tag, reg in patterns
        if (reg.match(t) if reg.pattern.startswith("(?=") else reg.search(t))
    ]
