"""
One-At-a-Time (OAT) sensitivity analysis for output_energy.

Each input parameter is swept over its feasible range while all other
parameters are held at their baseline values. Results are plotted as
individual sensitivity curves and summarised in a tornado chart.
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Allow running from any directory
sys.path.insert(0, os.path.dirname(__file__))
from bayes_opt import output_energy

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = 'vtol_param.ini' #os.path.join(os.path.dirname(__file__), '..', 'vtol_param.ini')

BASELINE_PARAMS = {
    'acc_hover':           2.6,
    'acc_trans_to_cruise': 2.3,
    'alt_takeoff':         30,
    'acc_cruise1':         2.8,
    'alt_cruise':          200,
    'acc_cruise2':         1.6,
    'alt_trans_to_hover':  35,
    'acc_land':            2.7,
    'climb_angle':         13,
    'cruise_speed':        57.0,
    'climb_speed':         50.0,
}

BASELINE_CONSTRAINTS = {
    'payload':     0,
    'distance':    400000,
    'wind_speed':  10,
    'temperature': 288.35,
    'max_time':    None,
}

# (low, high, n_points, label, unit)
PARAM_SPECS = {
    'acc_hover':           (0.1,  3.0,  15, 'Hover acceleration',         'm/s²'),
    'acc_trans_to_cruise': (0.1,  3.0,  15, 'Transition acceleration',    'm/s²'),
    'acc_cruise1':         (0.1,  3.0,  15, 'Cruise-low acceleration',    'm/s²'),
    'acc_cruise2':         (0.1,  3.0,  15, 'Cruise-high acceleration',   'm/s²'),
    'acc_land':            (0.1,  3.0,  15, 'Landing acceleration',       'm/s²'),
    'alt_takeoff':         (30,   100,  15, 'Take-off altitude',          'm'),
    'alt_trans_to_hover':  (30,   100,  15, 'Landing altitude.',   'm'),
    'alt_cruise':          (200, 3000,  15, 'Cruise altitude',            'm'),
    'climb_angle':         (1,    14,   14, 'Climb angle',                'deg'),
    'cruise_speed':        (34,  110,   15, 'Cruise speed',               'm/s'),
    'climb_speed':         (34,  110,   15, 'Climb speed',                'm/s'),
}

# ---------------------------------------------------------------------------
# Core sweep
# ---------------------------------------------------------------------------

def sweep_one_param(key, spec, baseline_params, constraints, config):
    """Return (values, battery_pcts) for a single parameter sweep."""
    low, high, n, label, unit = spec
    if key in ('alt_takeoff', 'alt_trans_to_hover', 'alt_cruise', 'climb_angle'):
        values = np.linspace(low, high, n).astype(int)
    else:
        values = np.linspace(low, high, n)

    results = []
    for v in values:
        params = {**baseline_params, key: v}
        try:
            bpct = output_energy(params, constraints, config=config)
        except Exception as exc:
            print(f"  WARNING: {key}={v} failed ({exc}), storing NaN")
            bpct = float('nan')
        results.append(bpct)
        print(f"  {key:25s} = {v:8.3f}  →  battery = {bpct:.4f}%")

    return np.array(values, dtype=float), np.array(results)


def run_oat(baseline_params, constraints, config, param_keys=None):
    """Run OAT for all (or a subset of) parameters.

    Returns a dict keyed by param name:
        {key: {'values': ndarray, 'results': ndarray, 'spec': tuple}}
    """
    keys = param_keys or list(PARAM_SPECS.keys())
    baseline_val = None
    try:
        baseline_val = output_energy(baseline_params, constraints, config=config)
        print(f"\nBaseline battery level: {baseline_val:.4f}%\n")
    except Exception as exc:
        print(f"WARNING: baseline evaluation failed ({exc})")

    oat_results = {}
    for i, key in enumerate(keys):
        if key not in PARAM_SPECS:
            print(f"Unknown parameter '{key}', skipping.")
            continue
        spec = PARAM_SPECS[key]
        print(f"\n[{i+1}/{len(keys)}] Sweeping '{key}'  ({spec[3]}, {spec[4]})")
        values, results = sweep_one_param(key, spec, baseline_params, constraints, config)
        oat_results[key] = {'values': values, 'results': results, 'spec': spec}

    return oat_results, baseline_val


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_oat_curves(oat_results, baseline_val, save_dir=None):
    """One subplot per parameter showing battery % vs parameter value."""
    n = len(oat_results)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()

    for ax, (key, data) in zip(axes, oat_results.items()):
        label, unit = data['spec'][3], data['spec'][4]
        ax.plot(data['values'], data['results'], 'o-', color='steelblue',
                linewidth=1.8, markersize=4)
        if baseline_val is not None:
            ax.axhline(baseline_val, color='grey', linestyle='--', linewidth=1,
                       alpha=0.7, label='Baseline')
        ax.set_xlabel(f'{label} ({unit})')
        ax.set_ylabel('Battery remaining (%)')
        ax.set_title(label)
        ax.grid(True, linestyle='--', alpha=0.4)

    # Hide unused axes
    for ax in axes[len(oat_results):]:
        ax.set_visible(False)

    fig.suptitle('OAT Sensitivity — Battery % vs. Each Input Parameter', fontsize=14, y=1.01)
    plt.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, 'oat_curves.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved OAT curves to {path}")
    plt.show()


def plot_tornado(oat_results, baseline_val, save_dir=None):
    """Tornado chart: bars show min/max swing around baseline."""
    keys = list(oat_results.keys())
    swings = []
    for key in keys:
        r = oat_results[key]['results']
        valid = r[np.isfinite(r)]
        lo = np.nanmin(valid) if len(valid) else float('nan')
        hi = np.nanmax(valid) if len(valid) else float('nan')
        swings.append((lo, hi, PARAM_SPECS[key][3]))

    # Sort by total swing (largest at top)
    swings.sort(key=lambda x: x[1] - x[0])
    labels = [s[2] for s in swings]
    lows   = [s[0] for s in swings]
    highs  = [s[1] for s in swings]
    base   = baseline_val if baseline_val is not None else np.nanmean([np.nanmean(v['results']) for v in oat_results.values()])

    fig, ax = plt.subplots(figsize=(9, max(4, 0.5 * len(keys))))
    y = np.arange(len(labels))

    ax.barh(y, [h - base for h in highs], left=base, color='steelblue', alpha=0.7, label='Increase')
    ax.barh(y, [l - base for l in lows],  left=base, color='salmon',    alpha=0.7, label='Decrease')
    ax.axvline(base, color='black', linewidth=1.2, linestyle='-')

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Battery remaining (%)')
    ax.set_title('Tornado chart (OAT sensitivity)', )
    ax.legend(loc='lower left')
    ax.grid(True, axis='x', linestyle='--', alpha=0.4)
    plt.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, 'oat_tornado.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved tornado chart to {path}")
    plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='OAT sensitivity analysis for output_energy')
    parser.add_argument('--params', nargs='+', default=None,
                        metavar='PARAM',
                        help='Subset of parameters to sweep (default: all). '
                             'Choices: ' + ', '.join(PARAM_SPECS.keys()))
    parser.add_argument('--config', default=DEFAULT_CONFIG,
                        help='Path to VTOL config .ini file')
    parser.add_argument('--payload',     type=float, default=BASELINE_CONSTRAINTS['payload'])
    parser.add_argument('--distance',    type=float, default=BASELINE_CONSTRAINTS['distance'])
    parser.add_argument('--wind_speed',  type=float, default=BASELINE_CONSTRAINTS['wind_speed'])
    parser.add_argument('--temperature', type=float, default=BASELINE_CONSTRAINTS['temperature'])
    parser.add_argument('--save_dir',    default='oat_sensitivity',
                        help='Directory to save plots (default: oat_sensitivity/)')
    parser.add_argument('--no_save',     action='store_true',
                        help='Do not save plots to disk')
    args = parser.parse_args()

    constraints = {
        'payload':     args.payload,
        'distance':    args.distance,
        'wind_speed':  args.wind_speed,
        'temperature': args.temperature,
        'max_time':    None,
    }
    save_dir = None if args.no_save else args.save_dir

    oat_results, baseline_val = run_oat(
        BASELINE_PARAMS, constraints, args.config,
        param_keys=args.params
    )

    plot_oat_curves(oat_results, baseline_val, save_dir=save_dir)
    plot_tornado(oat_results, baseline_val, save_dir=save_dir)
