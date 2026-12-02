import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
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
    base_mission_specs = {'alt_takeoff': 30, 'max_alt_cruise': 160, 
                     'distance': 400000, 'alt_trans_to_hover': 100, 'wind_speed': 0} # distance in m, speed in m/s, altitude in m
    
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

    aoa_values_deg = [1,3,9,18]#, 3, 9, 18]
    cruise_altitudes = np.arange(200, 7000, 500)

    battery_results = {}
    mission_time_results = {}

    for aoa_deg in progress(aoa_values_deg, desc='AoA sweep', unit='AoA'):
        battery_results[aoa_deg] = []
        mission_time_results[aoa_deg] = []
        for max_alt in progress(cruise_altitudes, desc=f'{aoa_deg}° alt', unit='m', leave=False):
            mission_specs = base_mission_specs.copy()
            mission_specs['max_alt_cruise'] = max_alt

            mission_phases = [phase.copy() for phase in mission_phases_template]
            # Set the climb phase AoA for this sweep
            for phase in mission_phases:
                if phase['mode'] == 'climb':
                    phase['climb_angle'] = np.radians(aoa_deg)
                    break

            vtol = VTOLp(config_path,use_cd0=True,verbose=False)
            power_list, alt_list, xpos_list, time_list, temp_list, rho_list, mode_list, bpct = vtol.predict_mission_energy(
                mission_specs, mission_phases, 
                optimize_cruise_speed=True,optimize_climb_speed=True,dt=0.05, verbose=False)

            battery_results[aoa_deg].append(vtol.battery_pct)
            mission_time_results[aoa_deg].append(time_list[-1] if len(time_list) else 0)

    # Plot battery results on a single figure and save separate plots for each AoA
    fig, ax = plt.subplots(figsize=(11, 7))
    for aoa_deg, battery_curve in battery_results.items():
        ax.plot(cruise_altitudes, battery_curve, marker='o', linestyle='-', label=f'{aoa_deg}° climb AoA')

        fig_single, ax_single = plt.subplots(figsize=(10, 6))
        ax_single.plot(cruise_altitudes, battery_curve, marker='o', linestyle='-')
        ax_single.set_xlabel('Max cruise altitude (m)')
        ax_single.set_ylabel('Final battery percentage (%)')
        ax_single.set_title(f'Final battery pct vs max cruise altitude (To cover 400 km)')
        ax_single.grid(True, alpha=0.3)
        ax_single.set_ylim(0, 100)
        fig_single.tight_layout()
        fig_single.savefig(os.path.join(output_dir, f'battery_pct_vs_altitude_aoa_{aoa_deg}deg.png'), dpi=300)
        plt.close(fig_single)

    ax.set_xlabel('Max cruise altitude (m)')
    ax.set_ylabel('Final battery percentage (%)')
    ax.set_title('Final battery pct vs max cruise altitude (400 km covered)')
    ax.grid(True, alpha=0.3)
    #ax.set_ylim(-50, 50)
    ax.hlines(0, cruise_altitudes[0], cruise_altitudes[-1], colors='gray', linestyles='dashed', alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'battery_pct_vs_altitude_all_aoa.png'), dpi=300)
    plt.show()

    # Plot total mission time vs cruise altitude
    fig_time, ax_time = plt.subplots(figsize=(11, 7))
    for aoa_deg, time_curve in mission_time_results.items():
        ax_time.plot(cruise_altitudes, np.array(time_curve) / 60.0, marker='o', linestyle='-', label=f'{aoa_deg}° climb AoA')

        fig_time_single, ax_time_single = plt.subplots(figsize=(10, 6))
        ax_time_single.plot(cruise_altitudes, np.array(time_curve) / 60.0, marker='o', linestyle='-')
        ax_time_single.set_xlabel('Max cruise altitude (m)')
        ax_time_single.set_ylabel('Total mission time (min)')
        ax_time_single.set_title(f'Total mission time vs max cruise altitude ({aoa_deg}° climb AoA)')
        ax_time_single.grid(True, alpha=0.3)
        fig_time_single.tight_layout()
        fig_time_single.savefig(os.path.join(output_dir, f'mission_time_vs_altitude_aoa_{aoa_deg}deg.png'), dpi=300)
        plt.close(fig_time_single)

    ax_time.set_xlabel('Max cruise altitude (m)')
    ax_time.set_ylabel('Total mission time (min)')
    ax_time.set_title('Total mission time vs max cruise altitude (400 km covered)')
    ax_time.grid(True, alpha=0.3)
    ax_time.legend()
    fig_time.tight_layout()
    fig_time.savefig(os.path.join(output_dir, 'mission_time_vs_altitude_all_aoa.png'), dpi=300)
    plt.show()