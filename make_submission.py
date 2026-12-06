"""Krijon skedarin JSON për dorëzim në optimise.esa.int (i njëjti format si submission_helper.py i ESA-s).

    python make_submission.py small  easy_best.json   submission_small.json
    python make_submission.py medium medium_best.json submission_medium.json
    python make_submission.py large  hard_best.json   submission_large.json
"""
import json, sys

problem, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
x = json.load(open(src))["x"]
d = {"decisionVector": [float(v) for v in x],
     "problem": problem,
     "challenge": "spoc-4-keplerian-tomato-traveling-salesperson",
     "name": "Lulaj KTTSP",
     "description": "greedy earliest-arrival Lambert search over a shell/plane-ladder route skeleton"}
json.dump([d], open(out, "w"), indent=6)
print("u shkrua", out)
