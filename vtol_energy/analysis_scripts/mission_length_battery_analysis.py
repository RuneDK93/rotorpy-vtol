import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from energy_pred import VTOLp

def progress(iterable, desc='', unit='it', leave=True, total=None):
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None

    for i, item in enumerate(iterable, 1):
        if total is not None:
            print(f'\r{desc}: {i}/{total} {unit}', end='', flush=True)
        else:
            print(f'\r{desc}: {i} {unit}', end='', flush=True)
        yield item

    if leave:
        print()
    else:
        print('\r' + ' ' * 80 + '\r', end='')


if __name__ == '__main__':

    matplotlib.rcParams.update({'font.size': 20})

    config_path = '../vtol_param.ini'
    output_dir = os.path.join(os.path.dirname(__file__), 'misson_plots')
    os.makedirs(output_dir, exist_ok=True)

    # Base mission specs
    base_mission_specs = {
        'alt_takeoff': 30,
        'max_alt_cruise': 200,
        'distance': 400000,
        'alt_trans_to_hover': 100,
        'wind_speed': 0,
    }

    mission_phases_template = [
        {'mode': 'take-off', 'acc_mag': 1.5, 'climb_angle': np.radians(90)},
        {'mode': 'transition_up', 'acc_mag': 1.5, 'angle_speed': np.radians(-7.5)},
        {'mode': 'cruise_low', 'acc_mag': 1.5},
        {'mode': 'climb', 'acc_mag': 0, 'climb_angle': np.radians(3)},
        {'mode': 'cruise_high', 'acc_mag': 0.1, 'climb_angle': np.radians(0)},
        {'mode': 'descent', 'acc_mag': 0, 'kappa': 0.9},
        {'mode': 'transition_down', 'acc_mag': 0, 'angle_speed': np.radians(7.5)},
        {'mode': 'landing', 'acc_mag': 1, 'climb_angle': np.radians(-90)},
    ]

    alt_values = [200,1000,3000,5000]
    mission_lengths = np.arange(100000, 600001, 50000)

    battery_results = {}

    for alt in progress(alt_values, desc='Alt', unit='m'):
        battery_results[alt] = []
        for distance in progress(mission_lengths, desc=f'{alt} m dist', unit='m', leave=False):
            mission_specs = base_mission_specs.copy()
            mission_specs['distance'] = distance
            mission_specs['max_alt_cruise'] = alt

            mission_phases = [phase.copy() for phase in mission_phases_template]

            vtol = VTOLp(config_path, use_cd0=True, verbose=False)
            _, _, _, _, _, _, _, _ = vtol.predict_mission_energy(
                mission_specs,
                mission_phases,
                optimize_cruise_speed=True,
                optimize_climb_speed=True,
                dt=0.05,
                verbose=False,
            )

            battery_results[alt].append(vtol.battery_pct)

    fig, ax = plt.subplots(figsize=(11, 7))
    for alt, battery_curve in battery_results.items():
        ax.plot(mission_lengths / 1000, battery_curve, marker='o', linestyle='-', label=f'{alt}m altitude')

        fig_single, ax_single = plt.subplots(figsize=(10, 6))
        ax_single.plot(mission_lengths / 1000, battery_curve, marker='o', linestyle='-')
        ax_single.set_xlabel('Mission length (km)')
        ax_single.set_ylabel('Final battery percentage (%)')
        ax_single.set_title(f'Final battery % vs mission length')
        ax_single.grid(True, alpha=0.3)
        ax_single.set_ylim(-50, 100)
        fig_single.tight_layout()
        fig_single.savefig(os.path.join(output_dir, f'battery_pct_vs_mission_length_alt_{alt}m.png'), dpi=300)
        plt.close(fig_single)

    ax.set_xlabel('Mission length (km)')
    ax.set_ylabel('Final battery percentage (%)')
    ax.set_title('Final battery % vs mission length')
    ax.grid(True, alpha=0.3)
    ax.hlines(0, mission_lengths[0] / 1000, mission_lengths[-1] / 1000, colors='gray', linestyles='dashed', alpha=0.5)
    ax.set_ylim(-50, 100)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'battery_pct_vs_mission_length_all_alt.png'), dpi=300)
    plt.show()
