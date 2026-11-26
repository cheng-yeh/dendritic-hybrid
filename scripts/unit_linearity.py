"""How close to a straight line is each unit? For every transfer function, fit the best straight
line over the unit's working range and report the share of the output variance that the line
explains. Also the slope of NaCaK. Writes results/unit_linearity.json (used in docs/REPORT.md).

Working ranges: LeakyReLU and ReLU are scale-free, so any range symmetric about 0 gives the same
number. NaCaK is evaluated from -46 to 36 mV, the interval that holds 98% of the dendritic
voltages of the trained network (results/summary.md), and over Paper A's range of -70 to 50 mV."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from dhybrid.nacak import nacak

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def linear_share(f, lo, hi, n=4001):
    x = torch.linspace(lo, hi, n, dtype=torch.float64)
    y = f(x)
    A = torch.stack([x, torch.ones_like(x)], 1)
    res = y - A @ torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
    return round(float(1 - res.var() / y.var()) * 100, 1)


out = {"share_of_output_a_straight_line_explains_percent": {
    "linear": 100.0,
    "LeakyReLU 0.1, symmetric range": linear_share(lambda x: torch.where(x > 0, x, 0.1 * x), -1, 1),
    "ReLU, symmetric range": linear_share(lambda x: x.clamp_min(0), -1, 1),
    "NaCaK, -46 to 36 mV": linear_share(nacak, -46, 36),
    "NaCaK, -70 to 50 mV": linear_share(nacak, -70, 50),
    "conductance dendrite, excitation 0 to 5 leaks": linear_share(lambda g: 115 * g / (g + 1), 0, 5),
    "logistic (synaptic mapping), argument -4 to 4": linear_share(torch.sigmoid, -4, 4)}}
v = torch.linspace(-70, 120, 1901, dtype=torch.float64, requires_grad=True)
(slope,) = torch.autograd.grad(nacak(v).sum(), v)
v = v.detach()
work = (v >= -46) & (v <= 36)
out["nacak_slope"] = {"min": round(float(slope.min()), 2), "max": round(float(slope.max()), 2), "at_rest": round(float(slope[(v - 0).abs().argmin()]), 2),
                      "mean_-46_to_36_mV": round(float(slope[work].mean()), 2), "signal_left_after_6_stages_percent": round(float(slope[work].mean()) ** 6 * 100, 1)}
json.dump(out, open(os.path.join(ROOT, "results", "unit_linearity.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
