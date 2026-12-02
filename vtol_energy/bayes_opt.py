import json
import os
from multiprocessing import Pool
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import optuna
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm, t as t_dist
from VTOL_class import VTOLp
import time

optuna.logging.set_verbosity(optuna.logging.WARNING)

def output_energy(input_params, constraints, config='vtol_param.ini',verbose=False):
    mission_phases = [
        {'mode': 'take-off', 'acc_mag': input_params["acc_hover"], 'climb_angle': np.radians(90)},
        {'mode': 'transition_up', 'acc_mag': input_params["acc_trans_to_cruise"], 'angle_speed': np.radians(-7.5)},
        {'mode': 'cruise_low', 'acc_mag': input_params["acc_cruise1"]},
        {'mode': 'climb', 'acc_mag': 0, 'climb_angle': np.radians(input_params["climb_angle"])},
        {'mode': 'cruise_high', 'acc_mag': input_params["acc_cruise2"], 'climb_angle': np.radians(0)},
        {'mode': 'descent', 'acc_mag': 0, 'kappa': 0.9},
        {'mode': 'transition_down', 'acc_mag': 0, 'angle_speed': np.radians(7.5)},
        {'mode': 'landing', 'acc_mag': input_params["acc_land"], 'climb_angle': np.radians(-90)},
    ]
    mission_specs = {'alt_takeoff': input_params["alt_takeoff"], 'alt_cruise': input_params["alt_cruise"],
                     'distance': constraints["distance"], 'alt_trans_to_hover': input_params["alt_trans_to_hover"],
                     'wind_speed': constraints["wind_speed"], 'max_time': constraints["max_time"]}

    optimize_cruise = 'cruise_speed' not in input_params
    optimize_climb  = 'climb_speed'  not in input_params
    if not optimize_cruise:
        mission_specs['cruise_speed'] = input_params['cruise_speed']
    if not optimize_climb:
        mission_specs['climb_speed'] = input_params['climb_speed']

    vtol = VTOLp(config, payload=constraints["payload"], temp=constraints["temperature"])
    power_list, alt_list, xpos_list, time_list, temp_list, rho_list, wind_list, mode_list, bpct = vtol.predict_mission_energy(
        mission_specs, mission_phases, dt=0.05, verbose=verbose,
        optimize_cruise_speed=optimize_cruise, optimize_climb_speed=optimize_climb)
    return bpct[-1]

def output_time(input_params, constraints, config='vtol_param.ini',verbose=False):
    mission_phases = [
        {'mode': 'take-off', 'acc_mag': input_params["acc_hover"], 'climb_angle': np.radians(90)},
        {'mode': 'transition_up', 'acc_mag': input_params["acc_trans_to_cruise"], 'angle_speed': np.radians(-7.5)},
        {'mode': 'cruise_low', 'acc_mag': input_params["acc_cruise1"]},
        {'mode': 'climb', 'acc_mag': 0, 'climb_angle': np.radians(input_params["climb_angle"])},
        {'mode': 'cruise_high', 'acc_mag': input_params["acc_cruise2"], 'climb_angle': np.radians(0)},
        {'mode': 'descent', 'acc_mag': 0, 'kappa': 0.9},
        {'mode': 'transition_down', 'acc_mag': 0, 'angle_speed': np.radians(7.5)},
        {'mode': 'landing', 'acc_mag': input_params["acc_land"], 'climb_angle': np.radians(-90)},
    ]
    mission_specs = {'alt_takeoff': input_params["alt_takeoff"], 'alt_cruise': input_params["alt_cruise"],
                     'distance': constraints["distance"], 'alt_trans_to_hover': input_params["alt_trans_to_hover"],
                     'wind_speed': constraints["wind_speed"], 'max_time': None}


    mission_specs['cruise_speed'] = input_params['cruise_speed']
    mission_specs['climb_speed'] = input_params['climb_speed']

    vtol = VTOLp(config, payload=constraints["payload"], temp=constraints["temperature"])
    power_list, alt_list, xpos_list, time_list, temp_list, rho_list, wind_list, mode_list, bpct = vtol.predict_mission_energy(
        mission_specs, mission_phases, dt=0.05, verbose=verbose,
        optimize_cruise_speed=False, optimize_climb_speed=False)
    return time_list[-1]


def _compute_gp_ci(study, confidence=0.99):
    """Fit a GP surrogate to all completed trial data and return a CI at the best point.

    The GP captures epistemic uncertainty over the objective surface. WhiteKernel
    noise is initialised at a data-driven level so it can absorb the aleatoric
    variance introduced by the stochastic wind model.

    Returns (mean, std, lower, upper) in the same units as the objective (% battery),
    or None if there are too few completed trials to fit reliably.
    """
    completed = [t for t in study.trials
                 if t.value is not None and np.isfinite(t.value)]
    if len(completed) < 5:
        return None

    param_names = sorted(study.best_params.keys())
    X = np.array([[t.params[p] for p in param_names] for t in completed])
    y = np.array([t.value for t in completed])

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    noise_init = float(np.var(y))  # initialise near observed variance so the GP can absorb aleatoric noise
    kernel = Matern(nu=2.5) + WhiteKernel(noise_level=noise_init, noise_level_bounds=(1e-6, 10.0))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5)
    gp.fit(X_sc, y)

    X_best = scaler.transform([[study.best_params[p] for p in param_names]])
    mu, sigma = gp.predict(X_best, return_std=True)

    z = norm.ppf((1 + confidence) / 2)
    return float(mu[0]), float(sigma[0]), float(mu[0] - z * sigma[0]), float(mu[0] + z * sigma[0])


def _compute_empirical_ci(best_params, constraints, config, n_samples=30, confidence=0.99):
    """Estimate CI by running the stochastic simulator n_samples times at best_params.

    Uses a t-distribution CI on the sample mean to account for the finite sample size.
    Returns (mean, std, lower, upper) or None if too few valid samples were obtained.
    """
    values = []
    for _ in range(n_samples):
        try:
            v = output_energy(best_params, constraints, config=config)
            if np.isfinite(v):
                values.append(v)
        except Exception:
            pass
    if len(values) < 2:
        return None
    values = np.array(values)
    mu = np.mean(values)
    sigma = np.std(values, ddof=1)
    se = sigma / np.sqrt(len(values))
    t_crit = t_dist.ppf((1 + confidence) / 2, df=len(values) - 1)
    return float(mu), float(sigma), float(mu - t_crit * se), float(mu + t_crit * se)


def _param_stats(param_dicts):
    """Per-parameter (mean, std) across a list of parameter dicts."""
    keys = param_dicts[0].keys()
    return {k: (float(np.mean([d[k] for d in param_dicts])),
                float(np.std([d[k] for d in param_dicts], ddof=1)) if len(param_dicts) > 1 else 0.0)
            for k in keys}


def _near_optimal_param_stats(study, threshold_pct=1.0, min_samples=5):
    """Per-parameter stats from trials within threshold_pct battery-% of the best.

    Falls back to the top min_samples trials if fewer than min_samples qualify.
    Returns (stats_dict, n_used).
    """
    best_val = study.best_value
    completed = [t for t in study.trials if t.value is not None and np.isfinite(t.value)]
    near_opt = [t for t in completed if t.value >= best_val - threshold_pct]
    if len(near_opt) < min_samples:
        near_opt = sorted(completed, key=lambda t: t.value, reverse=True)[:min_samples]
    return _param_stats([t.params for t in near_opt]), len(near_opt)


def _loop_worker(args):
    """Module-level worker for parallel outer loops (must be picklable)."""
    constraints, n_trials, config, optimize_speeds, seed = args
    params, val, _ = run_bayesian_opt(
        constraints, n_trials=n_trials, config=config,
        optimize_speeds=optimize_speeds, n_loops=1, seed=seed, _quiet=True
    )
    return params, val


def run_bayesian_opt(constraints, n_trials=100, config='vtol_param.ini',
                     optimize_speeds=False, n_loops=1, compute_eci=False, seed=42,
                     parallel_loops=False, n_workers=None, _quiet=False):
    """Bayesian optimization over input_params to maximize final battery level.

    When optimize_speeds=True, cruise_speed and climb_speed are included as search
    dimensions (33.3–125 m/s) and the physics-based speed optimiser is bypassed.

    When n_loops > 1, the full optimization is repeated n_loops times with different
    random seeds. The distribution of best-found values across loops quantifies
    optimization-level uncertainty (how sensitive the optimum is to the random
    exploration path), on top of the aleatoric uncertainty already captured by the
    empirical CI at the best point.  Returns the overall best params plus a summary
    CI computed across loop bests.
    """

    if n_loops > 1:
        loop_results = []
        if parallel_loops:
            n_w = n_workers or min(n_loops, os.cpu_count() or n_loops)
            print(f"\nRunning {n_loops} outer loops in parallel ({n_w} workers, {n_trials} trials each)...")
            tasks = [(constraints, n_trials, config, optimize_speeds, seed + i) for i in range(n_loops)]
            with Pool(processes=n_w) as pool:
                for i, result in enumerate(pool.imap_unordered(_loop_worker, tasks)):
                    loop_results.append(result)
                    print(f"  Loop done ({i+1}/{n_loops})  best={result[1]:.4f}%")
        else:
            for i in range(n_loops):
                print(f"\n{'='*60}")
                print(f"Loop {i+1}/{n_loops}  (seed={seed+i})")
                print(f"{'='*60}")
                params, val, study = run_bayesian_opt(
                    constraints, n_trials=n_trials, config=config,
                    optimize_speeds=optimize_speeds, n_loops=1, seed=seed + i
                )
                loop_results.append((params, val))

        best_vals = np.array([r[1] for r in loop_results])
        mu_loops  = float(np.mean(best_vals))
        std_loops = float(np.std(best_vals, ddof=1)) if n_loops > 1 else 0.0
        se_loops  = std_loops / np.sqrt(n_loops)
        t_crit    = t_dist.ppf(0.995, df=max(n_loops - 1, 1))  # 99% two-sided

        best_idx   = int(np.argmax(best_vals))
        if compute_eci:
            best_params, best_val, best_eci = loop_results[best_idx]
        else:
            best_params, best_val = loop_results[best_idx]
            best_eci = None

        print(f"\n{'='*60}")
        print(f"Multi-loop summary  ({n_loops} independent runs, {n_trials} trials each)")
        print(f"{'='*60}")
        print(f"  Best-found values per loop : {np.array2string(best_vals, precision=4, separator=', ')}")
        print(f"  Mean  best-found           : {mu_loops:.4f}%")
        print(f"  Std   best-found           : {std_loops:.4f}%")
        if n_loops >= 3:
            lo_l = mu_loops - t_crit * se_loops
            hi_l = mu_loops + t_crit * se_loops
            print(f"  99% CI on mean best-found  : [{lo_l:.4f}%, {hi_l:.4f}%]")
        print(f"  Overall best value         : {best_val:.4f}%  (loop {best_idx+1})")
        if best_eci is not None:
            mu_e, std_e, lo_e, hi_e = best_eci
            print(f"  Empirical CI at best point : {mu_e:.4f}% ± {std_e:.4f}% std  "
                  f"(99% CI: [{lo_e:.4f}%, {hi_e:.4f}%])")
        print(f"  Best parameters (loop {best_idx+1})  :")
        for k, v in best_params.items():
            print(f"    {k:<25s} = {v:.4f}")
        param_unc = _param_stats([r[0] for r in loop_results])
        print(f"  Parameter uncertainty across {n_loops} loops (mean ± std) :")
        for k, (mu, std) in param_unc.items():
            print(f"    {k:<25s} = {mu:.4f} ± {std:.4f}")

        loop_ci = (mu_loops, std_loops,
                   float(mu_loops - t_crit * se_loops),
                   float(mu_loops + t_crit * se_loops))
        return best_params, best_val, loop_ci

    # --- single-loop path ---
    min_trans_h  = constraints.get('min_transition_height', 30)
    min_cruise   = constraints.get('min_cruise_alt', 200)
    max_cruise   = constraints.get('max_cruise_altitude', 5000)
    min_cruise_speed = constraints.get('min_cruise_speed', 34)

    def objective(trial):
        alt_cruise        = trial.suggest_int('alt_cruise',         int(min_cruise),  int(max_cruise),step=100)

        # Keep transition altitudes strictly below cruise altitude
        alt_ceiling       = min(alt_cruise - 1, 500)
        alt_takeoff       = trial.suggest_int('alt_takeoff',        int(min_trans_h), int(alt_ceiling))
        alt_trans_to_hover= trial.suggest_int('alt_trans_to_hover', int(min_trans_h), int(alt_ceiling))

        acc_hover          = trial.suggest_float('acc_hover',          0.1, 3.0, step = 0.1)
        acc_trans_to_cruise= trial.suggest_float('acc_trans_to_cruise',0.1, 3.0, step = 0.1)
        acc_cruise1        = trial.suggest_float('acc_cruise1',        0.1, 3.0, step = 0.1)
        acc_cruise2        = trial.suggest_float('acc_cruise2',        0.1, 3.0, step = 0.1) 
        acc_land           = trial.suggest_float('acc_land',           0.1, 3.0, step = 0.1)
        climb_angle        = trial.suggest_int('climb_angle',                     1, 14)

        input_params = {
            'acc_hover':           acc_hover,
            'acc_trans_to_cruise': acc_trans_to_cruise,
            'alt_takeoff':         alt_takeoff,
            'acc_cruise1':         acc_cruise1,
            'alt_cruise':          alt_cruise,
            'acc_cruise2':         acc_cruise2,
            'alt_trans_to_hover':  alt_trans_to_hover,
            'acc_land':            acc_land,
            'climb_angle':         climb_angle
        }

        if optimize_speeds:

            input_params['cruise_speed'] = trial.suggest_float('cruise_speed', int(min_cruise_speed), 125.0, step=1.0)
            input_params['climb_speed']  = trial.suggest_float('climb_speed',  34, 125.0, step=1.0)

        try:
            return output_energy(input_params, constraints, config=config)
        except Exception:
            return float('-inf')

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction='maximize', sampler=sampler)

    best_so_far = [float('-inf')]

    def _callback(study, trial):
        if trial.value is not None and trial.value > best_so_far[0]:
            best_so_far[0] = trial.value
        if not _quiet:
            pct = (trial.number + 1) / n_trials * 100
            print(f"\r  Trial {trial.number+1:>4}/{n_trials}  "
                  f"current={trial.value:6.2f}%  best={best_so_far[0]:6.2f}%  [{pct:5.1f}%]",
                  end='', flush=True)

    if not _quiet:
        print(f"\nRunning Bayesian optimisation ({n_trials} trials, seed={seed})...")
    study.optimize(objective, n_trials=n_trials, callbacks=[_callback])
    if not _quiet:
        print()  # newline after progress line

    best = study.best_params
    best_val = study.best_value

    if not _quiet:
        print(f"\nOptimisation complete.")
        print(f"  Best final battery level : {best_val:.4f}%")
        print(f"  Optimal input parameters :")
        for k, v in best.items():
            print(f"    {k:<25s} = {v:.4f}")
        unc, n_near = _near_optimal_param_stats(study, threshold_pct=1.0)
        
        # print(f"  Parameter uncertainty (mean ± std, {n_near} trials within 1% of best) :")
        # for k, (mu, std) in unc.items():
        #     print(f"    {k:<25s} = {mu:.4f} ± {std:.4f}")

    if compute_eci: 
        print(f"  Estimating empirical CI  : running {30} samples at optimum...")
        eci = _compute_empirical_ci(best, constraints, config, n_samples=30, confidence=0.99)
        if eci is not None:
            mu, sigma, lower, upper = eci
            print(f"  Empirical at optimum     : {mu:.4f}% ± {sigma:.4f}% std  (99% CI: [{lower:.4f}%, {upper:.4f}%])")
        return best, best_val, study, eci
    else:
        return best, best_val, study


def _load_sweep_cache(save_path):
    """Load saved sweep results. Returns dict mapping rounded float value → (mean, lower, upper)."""
    if save_path is None or not os.path.exists(save_path):
        return {}, []
    with open(save_path, 'r') as f:
        data = json.load(f)
    cache = {round(entry['value'], 8): (entry['mean'], entry['lower'], entry['upper']) for entry in data}
    return cache, data


def _save_sweep_cache(save_path, results):
    """Write sweep results list to JSON, creating parent directories as needed."""
    parent = os.path.dirname(os.path.abspath(save_path))
    os.makedirs(parent, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)


def sweep_parameter(param_key, values, base_constraints, n_trials=50,
                    config='vtol_param.ini', optimize_speeds=False, n_loops=1,
                    save_path=None, parallel_loops=False, n_workers=None):
    """Run BO at each entry of values, varying param_key in base_constraints.

    Returns arrays (means, lowers, uppers) of the empirical 95% CI on battery %.
    When n_loops > 1 the CI is derived from the multi-loop distribution instead.

    If save_path is given, results are saved after each value so the sweep can be
    resumed later. Values already present in the file are skipped automatically.
    """
    means, lowers, uppers = [], [], []

    cache, saved_results = _load_sweep_cache(save_path)
    if cache:
        print(f"  Loaded {len(cache)} cached result(s) from {save_path}")

    for i, v in enumerate(values):
        t1 = time.time()
        key = round(float(v), 8)
        if key in cache:
            mu, lo, hi = cache[key]
            print(f"\n[Sweep {i+1}/{len(values)}] {param_key} = {v}  [cached: {mu:.4f}%]")
            means.append(mu)
            lowers.append(lo)
            uppers.append(hi)
            continue

        print(f"\n[Sweep {i+1}/{len(values)}] {param_key} = {v}")
        

        if param_key == 'max_time':
            basic_input_params = {
            'acc_hover': 1.5, 'acc_trans_to_cruise': 1.5, 'alt_takeoff': 30,
            'acc_cruise1': 1.5, 'alt_cruise': 200, 'acc_cruise2': 1.5,
            'alt_trans_to_hover': 100, 'acc_land': 1.5, 'climb_speed': 70, 'cruise_speed': 40,
            'climb_angle': 9
            }
            cs_bound = get_cruise_constraint(v, basic_input_params, base_constraints)
            base_constraints['min_cruise_speed'] = cs_bound
        c = {**base_constraints, param_key: v}
        best_params, best_val, loop_ci = run_bayesian_opt(c, n_trials=n_trials, config=config,
                                               optimize_speeds=optimize_speeds,
                                               n_loops=n_loops,
                                               parallel_loops=parallel_loops,
                                               n_workers=n_workers)
        mu, lo, hi = loop_ci[0], loop_ci[2], loop_ci[3]
        means.append(mu)
        lowers.append(lo)
        uppers.append(hi)

        if save_path is not None:
            saved_results.append({'value': float(v), 'mean': mu, 'lower': lo, 'upper': hi})
            _save_sweep_cache(save_path, saved_results)
            print(f"  Saved to {save_path}")
        t2 = time.time()
        print(f"  Time for iteration: {t2-t1:.2f} seconds")
    return np.array(means), np.array(lowers), np.array(uppers)


def plot_sweep(values, means, lowers, uppers, xlabel, title=None, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(values, means, 'o--', color='steelblue', linewidth=2, markersize=6, label='Mean (optimal)')
    ax.fill_between(values, lowers, uppers, alpha=0.25, color='steelblue', label='99% CI')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Battery remaining (%)')
    ax.set_title(title)
    ax.set_ylim(10,58)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved plot to {save_path}")
    plt.show()

def get_cruise_constraint(mt, input_params, constraints):
    print(f"Defining suitable range for cruise speed to satisfy max time constraint {mt} s")
    params = input_params.copy()
    while True:
        time = output_time(params, constraints)
        if time >= 0.95*mt:
            params['cruise_speed'] += 5
        else:
            print(f"Minimum cruise speed: {params['cruise_speed']} m/s with time {time:.2f} s")
            return params['cruise_speed']

def plot_battery_boxplot(samples_dict, save_path=None):
    """Boxplot comparing battery-level distributions across named parameter sets.

    samples_dict: OrderedDict-like {label: [float, ...]}
    """
    labels = list(samples_dict.keys())
    data   = [samples_dict[l] for l in labels]

    fig, ax = plt.subplots(figsize=(2 + 2 * len(labels), 6))
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color='black', linewidth=2))
    colors = ['steelblue', 'darkorange', 'seagreen', 'firebrick']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel('Battery remaining (%)')
    #ax.set_title(f'Battery level distribution (n={len(data[0])} samples per condition)')
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved boxplot to {save_path}")
    plt.show()


if __name__ == '__main__':
    import matplotlib
    matplotlib.rcParams.update({'font.size': 20})
    import argparse
    parser = argparse.ArgumentParser(description='VTOL energy optimisation')
    parser.add_argument('--vary_payload',    action='store_true', help='Sweep payload 0-100 kg')
    parser.add_argument('--vary_wind',       action='store_true', help='Sweep mean wind speed -20 to 20 m/s')
    parser.add_argument('--vary_temp',       action='store_true', help='Sweep sea level temperature -30 to 30 degrees celsius')
    parser.add_argument('--vary_maxtime',    action='store_true', help='Sweep max mission time 5000-6000 s')
    parser.add_argument('--optimize_speeds', action='store_true', help='Include cruise_speed and climb_speed (33.3-125 m/s) as BO parameters')
    parser.add_argument('--n_outer_loops',         type=int, default=1,
                        help='Repeat the full optimisation N times with different seeds to '
                             'estimate optimization-level uncertainty (default: 1 = single run)')
    parser.add_argument('--n_trials',         type=int, default=100,
                        help='Number of trials for a single optimization')
    parser.add_argument('--save_results',     action='store_true',
                        help='Save/resume sweep results in bayes_sweep_saves/')
    parser.add_argument('--save_name',        type=str, default=None,
                        help='Filename (no extension) for the save file. '
                             'Defaults to the sweep parameter name.')
    parser.add_argument('--parallel_loops',   action='store_true',
                        help='Run outer optimisation loops in parallel using multiprocessing')
    parser.add_argument('--n_workers',        type=int, default=None,
                        help='Number of parallel workers (default: min(n_outer_loops, cpu_count))')
    parser.add_argument('--boxplot',           action='store_true',
                        help='Plot a boxplot of best battery level across n_outer_loops optimization runs')
    args = parser.parse_args()

    config_path = 'vtol_param.ini'
    base_constraints = {
        'payload': 0, 'distance': 400000, 'min_cruise_speed': 34,
        'min_transition_height': 30, 'min_cruise_alt': 200, 'max_cruise_altitude': 5000,
        'max_time': None, 'wind_speed': 10, 'temperature': 288.35
    }

    def _save_path(default_name):
        if not args.save_results:
            return None
        name = args.save_name if args.save_name else default_name
        return os.path.join('bayes_sweep_saves', f'{name}.json')

    ran_sweep = False

    if args.vary_payload:
        ran_sweep = True
        values = np.linspace(0, 100, 6)
        means, lowers, uppers = sweep_parameter('payload', values, base_constraints,
                                                n_trials=args.n_trials, config=config_path,
                                                optimize_speeds=args.optimize_speeds,
                                                n_loops=args.n_outer_loops,
                                                save_path=_save_path('payload'),
                                                parallel_loops=args.parallel_loops,
                                                n_workers=args.n_workers)
        plot_sweep(values, means, lowers, uppers,
                   xlabel='Payload (kg)', 
                   save_path='bayes_sweep/sweep_payload.png') #title='Optimised battery level vs payload'

    if args.vary_wind:
        ran_sweep = True
        values = np.linspace(-15, 15, 13)
        means, lowers, uppers = sweep_parameter('wind_speed', values, base_constraints,
                                                n_trials=args.n_trials, config=config_path,
                                                optimize_speeds=args.optimize_speeds,
                                                n_loops=args.n_outer_loops,
                                                save_path=_save_path('wind_speed'),
                                                parallel_loops=args.parallel_loops,
                                                n_workers=args.n_workers)
        plot_sweep(values, means, lowers, uppers,
                   xlabel='Mean wind speed (m/s)',  
                   save_path='bayes_sweep/sweep_wind.png') #title='Optimised battery level vs wind speed',

    if args.vary_maxtime:
        ran_sweep = True
        values = np.linspace(3000, 5000, 6)
        means, lowers, uppers = sweep_parameter('max_time', values, base_constraints,
                                                n_trials=args.n_trials, config=config_path,
                                                optimize_speeds=args.optimize_speeds,
                                                n_loops=args.n_outer_loops,
                                                save_path=_save_path('max_time'),
                                                parallel_loops=args.parallel_loops,
                                                n_workers=args.n_workers)
        plot_sweep(values/60, means, lowers, uppers,
                   xlabel='Max mission time (min.)',
                   save_path='bayes_sweep/sweep_maxtime.png')
    
    if args.vary_temp:
        ran_sweep = True
        values = np.linspace(288.35-45, 288.35+15, 3)
        means, lowers, uppers = sweep_parameter('temperature', values, base_constraints,
                                                n_trials=args.n_trials, config=config_path,
                                                optimize_speeds=args.optimize_speeds,
                                                n_loops=args.n_outer_loops,
                                                save_path=_save_path('temperature'),
                                                parallel_loops=args.parallel_loops,
                                                n_workers=args.n_workers)
        plot_sweep(values-273.15, means, lowers, uppers,
                   xlabel='Temperature (C)',
                   title='Optimised battery level vs sea level temperature',
                   save_path='bayes_sweep/sweep_temp.png')

    if not ran_sweep:
        input_params = {
            'acc_hover': 1.5, 'acc_trans_to_cruise': 1.5, 'alt_takeoff': 30,
            'acc_cruise1': 1.5, 'alt_cruise': 200, 'acc_cruise2': 1.5,
            'alt_trans_to_hover': 100, 'acc_land': 1.5, 'climb_speed': 70, 'cruise_speed': 40,
            'climb_angle': 9
        }
        mt = base_constraints.get('max_time', None)
        if mt is not None:
            cs_bound = get_cruise_constraint(mt, input_params, base_constraints)
            base_constraints['min_cruise_speed'] = cs_bound

        if args.boxplot:
            n = max(args.n_outer_loops, 1)
            print(f"\nRunning {n} independent optimisation runs for boxplot ({args.n_trials} trials each)...")
            if args.parallel_loops:
                n_w = args.n_workers or min(n, os.cpu_count() or n)
                tasks = [(base_constraints, args.n_trials, config_path, args.optimize_speeds, 42 + i)
                         for i in range(n)]
                with Pool(processes=n_w) as pool:
                    loop_results = list(pool.imap(_loop_worker, tasks))
            else:
                loop_results = []
                for i in range(n):
                    print(f"\n{'='*60}\nRun {i+1}/{n}  (seed={42+i})\n{'='*60}")
                    _, best_val, _ = run_bayesian_opt(
                        base_constraints, n_trials=args.n_trials, config=config_path,
                        optimize_speeds=args.optimize_speeds, n_loops=1, seed=42 + i)
                    loop_results.append((None, best_val))

            best_vals = [r[1] for r in loop_results]
            plot_battery_boxplot(
                {f'Optimal ({n} runs)': best_vals},
                save_path='bayes_sweep/boxplot_optimization_runs.png'
            )
        else:
            baseline = output_energy(input_params, base_constraints, config=config_path)
            print(f"Baseline battery level: {baseline:.4f}%")

            best_params, best_battery, _ = run_bayesian_opt(base_constraints, n_trials=args.n_trials, config=config_path,
                                                             optimize_speeds=args.optimize_speeds,
                                                             n_loops=args.n_outer_loops,
                                                             parallel_loops=args.parallel_loops,
                                                             n_workers=args.n_workers)
            print(f"\nImprovement over baseline: {best_battery - baseline:+.4f}%")
            print("Running mission with optimal params:")
            _ = output_energy(best_params, base_constraints, verbose=True)