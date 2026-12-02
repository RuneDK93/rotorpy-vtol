from curses.ascii import alt
import sys
import csv
from tabnanny import verbose
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib
import configparser
from VTOL_class import VTOLp

"""
Example script for using the VTOLp class for energy prediction of 2D mission
"""

if __name__ == '__main__':
    matplotlib.rcParams.update({'font.size': 20})
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--use_cd0', action='store_true', help='Use zero-lift drag coefficient cd0 instead of c_D values from CFD analysis')
    parser.add_argument('--optimize_speeds', action='store_true', help='Optimize cruise speed for minimum energy consumption (only works if using cd0)')
    parser.add_argument('--save_gif', action='store_true', help='Save an animated GIF showing power consumption evolving over time')
    parser.add_argument('--plot_mission', action='store_true', help='Save plots of mission')
    parser.add_argument('--plot_conditions', action='store_true', help='Save plots of mission conditions (density and temperature)')
    parser.add_argument('--save_power_csv', action='store_true', help='Save power output from predict_mission_energy to a CSV file')
    parser.add_argument('--power_csv_path', type=str, default=None, help='Output path for the power CSV file (default: mission_plots/mission_power.csv)')

    args = parser.parse_args()

    config_path = 'vtol_param.ini'
    vtol = VTOLp(config_path,use_cd0=args.use_cd0, payload=0, temp=288.15)

    # Mission prediction
    mission_specs = {'payload': 0, 'alt_takeoff': 30, 'climb_speed': 50, 'cruise_speed': 57, 'alt_cruise': 200, 
                     'distance': 400000, 'alt_trans_to_hover': 35, 'wind_speed': 7.5, 'max_time': None}#'max_time': 6000}# 'max_time': 3600} # distance in m, speed in m/s, altitude in m
    mission_phases = [
        {'mode': 'take-off', 'acc_mag': 2.6, 'climb_angle': np.radians(90)},
        {'mode': 'transition_up', 'acc_mag': 2.3, 'angle_speed': np.radians(-7.5)},
        {'mode': 'cruise_low', 'acc_mag': 2.8},
        {'mode': 'climb', 'acc_mag': 0, 'climb_angle': np.radians(8)},  
        {'mode': 'cruise_high', 'acc_mag': 1.6, 'climb_angle': np.radians(0)},  
        {'mode': 'descent', 'acc_mag': 0, 'kappa': 0.9}, 
        {'mode': 'transition_down', 'acc_mag': 0, 'angle_speed': np.radians(7.5)}, 
        {'mode': 'landing', 'acc_mag': 2.7, 'climb_angle': np.radians(-90)},  
    ]

    power_list, alt_list, xpos_list, time_list, temp_list, rho_list, wind_list, mode_list, bpct = vtol.predict_mission_energy(
        mission_specs, mission_phases, 
        optimize_cruise_speed=args.optimize_speeds,optimize_climb_speed=args.optimize_speeds,include_wind_correction=True, dt=0.05)#0.05)

    # Rotors used for lift during vertical/transition phases vs. cruise-only phases
    three_rotor_modes = {'take-off', 'transition_up', 'transition_down', 'landing'}

    if args.save_power_csv:
        power_csv_path = args.power_csv_path or 'mission_plots/mission_power.csv'
        with open(power_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['time_s', 'distance_km', 'power_all_rotors_kW', 'power_single_rotor_kW', 'mission_phase'])
            for t, xpos, power, mode in zip(time_list, xpos_list, power_list, mode_list):
                divisor = 3 if mode in three_rotor_modes else 2
                power_kw = power / 1000
                writer.writerow([f'{t:.2f}', f'{xpos / 1000:.2f}', f'{power_kw:.4f}', f'{power_kw / divisor:.4f}', mode])
        print(f'Saved power output to {power_csv_path}')

    mode_colors = {
    'take-off': 'darkorange',
    'transition_up': 'dodgerblue',
    'cruise_low': 'forestgreen',
    'climb': 'red',
    'cruise_high': 'seagreen',
    'descent': 'purple',
    'transition_down': 'brown',
    'landing': 'teal'
    }

    if args.plot_mission:
    # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Subplot 1: Altitude vs Position with mode colors
        x_pos = np.array(xpos_list)/1000
        alt_array = np.array(alt_list)
        start_idx = 0
        for i in range(1, len(mode_list)):
            if mode_list[i] != mode_list[start_idx]:
                ax1.plot(x_pos[start_idx:i], alt_array[start_idx:i], color=mode_colors.get(mode_list[start_idx], 'black'), linewidth=2)
                start_idx = i - 1
        ax1.plot(x_pos[start_idx:], alt_array[start_idx:], color=mode_colors.get(mode_list[start_idx], 'black'), linewidth=2)
        ax1.set_xlabel('Position (km)')
        ax1.set_ylabel('Altitude (m)')
        ax1.set_title('Altitude vs. X-Position', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Subplot 2: Power vs Position with mode colors
        power_array = np.array(power_list)/1000
        start_idx = 0
        for i in range(1, len(mode_list)):
            if mode_list[i] != mode_list[start_idx]:
                ax2.plot(x_pos[start_idx:i], power_array[start_idx:i], color=mode_colors.get(mode_list[start_idx], 'black'), linewidth=2)
                start_idx = i - 1
        ax2.plot(x_pos[start_idx:], power_array[start_idx:], color=mode_colors.get(mode_list[start_idx], 'black'), linewidth=2)
        ax2.set_xlabel('Position (km)')
        ax2.set_ylabel('Power (kW)')
        ax2.set_title('Power vs. X-Position', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        legend_handles = [Line2D([0], [0], color=color, lw=3, label=mode) for mode, color in mode_colors.items()]
        fig.legend(handles=legend_handles, loc='upper right', fontsize=10, ncol=2)
        plt.tight_layout()
        plt.show()
        if args.use_cd0:
            fig.savefig('../mission_plots/use_cd0_mission_energy_plot_pos.png', dpi=500)
        else:
            fig.savefig('../mission_plots/use_cD_mission_energy_plot_pos.png', dpi=500)

        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Subplot 1: Altitude vs Time with mode colors
        time_array = np.array(time_list)
        alt_array = np.array(alt_list)
        start_idx = 0
        for i in range(1, len(mode_list)):
            if mode_list[i] != mode_list[start_idx]:
                ax1.plot(time_array[start_idx:i], alt_array[start_idx:i], color=mode_colors.get(mode_list[start_idx], 'black'), linewidth=2)
                start_idx = i - 1
        ax1.plot(time_array[start_idx:], alt_array[start_idx:], color=mode_colors.get(mode_list[start_idx], 'black'), linewidth=2)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Altitude (m)')
        ax1.set_title('Altitude vs. Time', fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # Subplot 2: Power vs Time with mode colors
        power_array = np.array(power_list)/1000
        start_idx = 0
        for i in range(1, len(mode_list)):
            if mode_list[i] != mode_list[start_idx]:
                ax2.plot(time_array[start_idx:i], power_array[start_idx:i], color=mode_colors.get(mode_list[start_idx], 'black'), linewidth=2)
                start_idx = i - 1
        ax2.plot(time_array[start_idx:], power_array[start_idx:], color=mode_colors.get(mode_list[start_idx], 'black'), linewidth=2)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Power (kW)')
        ax2.set_title('Power vs. Time', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        legend_handles = [Line2D([0], [0], color=color, lw=3, label=mode) for mode, color in mode_colors.items()]
        fig.legend(handles=legend_handles, loc='upper right', fontsize=10, ncol=2)
        plt.tight_layout()
        plt.show()
        if args.use_cd0:
            fig.savefig('../mission_plots/use_cd0_mission_energy_plot_time.png', dpi=300)
        else:
            fig.savefig('../mission_plots/use_cD_mission_energy_plot_time.png', dpi=300)
        
        fig, (ax1) = plt.subplots(1, 1, figsize=(12, 8))
        
        ax1.plot(np.array(time_list[1000:-1000]), np.array(wind_list[1000:-1000]), 'b-', linewidth=2)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Wind speed (m/s)')
        ax1.hlines(mission_specs.get('wind_speed',0),xmin=time_list[1000],xmax=time_list[-1000],label="Mean wind speed",linestyles='--',colors='b')
        #ax1.set_title('Wind speed vs. Time', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        plt.tight_layout()
        plt.show()
        fig.savefig('mission_plots/mission_windspeed_plot.png', dpi=300)

    # Save an animated GIF showing power consumption evolving over time
    if args.save_gif:
        from create_gif import save_power_time_gif
        if args.use_cd0:
            gif_path = 'mission_plots/use_cd0_mission_energy_power_time.gif'
        else:
            gif_path = 'mission_plots/use_cD_mission_energy_power_time.gif'
        save_power_time_gif(time_list, power_list, xpos_list, alt_list, mode_list, mode_colors, output_path=gif_path, fps=1000, bpct=bpct, save=False)

    if args.plot_conditions:
    # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        ax1.plot(np.array(time_list), np.array(rho_list), 'b-', linewidth=2)
        ax1.set_xlabel('Time (s)', fontsize=12)
        ax1.set_ylabel('Density (kg/m³)', fontsize=12)
        ax1.set_title('Density vs. Time', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(np.array(time_list), np.array(temp_list), 'r-', linewidth=2)
        ax2.set_xlabel('Time (s)', fontsize=12)
        ax2.set_ylabel('Temperature (K)', fontsize=12)
        ax2.set_title('Temperature vs. Time', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        fig.savefig('mission_plots/mission_temp_rho_plot.png', dpi=300)
    


    