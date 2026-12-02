from curses.ascii import alt
import sys
from tabnanny import verbose
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import configparser

class VTOLp:
    def __init__(self, param_path,payload=100,temp=288.15,use_cd0=True,verbose=False):
        config = configparser.ConfigParser()
        config.read(param_path)

        # Access parameters
        self.b = config.getfloat('UAV', 'wingspan')
        self.m = config.getfloat('UAV', 'mass') + payload
        self.n_rotor = config.getint('UAV', 'no_rotors') # in hover mode
        self.n_blades = config.getint('UAV', 'no_blades')
        self.R_total = config.getfloat('UAV', 'rotor_radius')
        self.s = config.getfloat('UAV', 'solidity')
        self.k = config.getfloat('UAV', 'incremental_correction_factor')
        self.ar = config.getfloat('UAV', 'aspect_ratio')
        self.oswald = config.getfloat('UAV', 'oswald_efficiency')
        self.c_d0 = config.getfloat('UAV', 'cd0')
        self.c_d_blade = config.getfloat('UAV', 'blade_profile_drag_coefficient')
        self.A_wing = config.getfloat('UAV', 'wing_area')
        self.sigma_d = config.getfloat('UAV', 'expansion_ratio')
        self.battery_capacity = config.getfloat('UAV', 'battery_capacity') * 3600000  # Convert kWh to Joules
        self.max_velocity = config.getfloat('UAV', 'max_velocity') 
        self.min_velocity_cruise = config.getfloat('UAV', 'min_vel_cruise')
        self.max_acceleration = config.getfloat('UAV', 'max_acc')
        self.incident_angle = config.getfloat('UAV', 'incident_angle')

        if not use_cd0:
            # Varying lift coefficient parameters with AoA
            aoa_list = config.get('UAV', 'aoas').split(',')
            cls_list = config.get('UAV', 'cls').split(',')
            cds_list = config.get('UAV', 'cds').split(',')
            self.aoa_values = [(np.radians(float(x))) for x in aoa_list]
            self.c_l_values = [float(x) for x in cls_list]
            self.c_d_values = [float(x) for x in cds_list]
            self.c_D = self.c_d_values[0]
            if verbose:
                print("Not using zero-lift drag coefficient cd0, but cd values from CFD analysis")
        else:
            if verbose:
                print("Using zero-lift drag coefficient cd0")
            
        self.use_cd0 = use_cd0 # we ignore the c_d measurements and use zero-lift drag coeff. instead

        self.g = 9.816 # assumed constant
        self.W = self.m * self.g  # Weight in N
        self.kappa = 1 # load factor (Lift/Weight)
        self.A_rotor = self.R_total**2 * np.pi
        self.efficiency = 0.71 # assumed constant

        # State parameters
        self.battery_pct = 100.0
        self.climb_angle = np.pi/2 # start in hover
        self.vel = np.array([0.0, 0.0])  # [vx, vz] velocity components
        self.vel_mag = 0.0 # velocity magnitude
        self.acc_mag = 0.0 # acceleration magnitude, used to calculate acceleration components based on climb angle
        self.acc = np.array([0.0, 0.0])  # [ax, az] acceleration components
        self.pos = np.array([0.0, 0.0])  # [px, pz] position components
        self.temp_msl = temp
        self.temp = temp # standard temp at sea level in K
        self.rho = 101325/(287.05*self.temp_msl) # Ideal gas law
        self.mode = 'take-off'
        self.wind_vel = np.array([0.0, 0.0])  # [wind_x, wind_z] wind velocity components
        self.wind_grad = 0.0
        self.ground_vel = np.array([0.0, 0.0])  # [ground_vx, ground_vz] ground velocity components

        # Varying thrust and RPM for ducted fan
        self.thrust_list = [float(x) for x in config.get('UAV', 'thrust_list').split(',')]
        self.omega_list = [(2*np.pi*float(x)/60) for x in config.get('UAV', 'omega_list').split(',')] # convert from RPM to rad/s
        self.thrust_coeff = np.mean([T/(self.rho*self.omega_list[i]**2*(2*self.R_total)**4) for i,T in enumerate(self.thrust_list)])
        
    def hover_ductedfan(self):
        """
        Predict mechanical power required for hover with ducted fan configuration.
        Uses class parameters for rotor properties.
        
        Input:
            - rho: density of air in kg/m³
        
        Output:
            - Total power required in Watts
        """
  
        T = self.m * (self.g + self.acc[1]) / self.n_rotor  # Thrust per rotor in N to balance weight and vertical acceleration 
        # Blade profile power
        self.omega = np.sqrt(T/(self.thrust_coeff * self.rho * (2*self.R_total)**4)) # Calculate hover RPM based on thrust and thrust coefficient

        p_0 = (self.c_d_blade * self.rho * self.s * self.A_rotor * 
                              self.omega**3 * self.R_total**3) / 8
        
        # Induced power
        p_i =  T**(3/2) / np.sqrt(4 * self.sigma_d * self.rho * self.A_rotor)

        # Drag term
        p_d = 0.5*T*(abs(self.vel[1])+np.sqrt(self.vel[1]**2+2*T/(self.rho*self.A_rotor))) # equation (3) in https://arxiv.org/pdf/2209.04128
        
        return self.n_rotor*(p_0 + p_i + p_d)/self.efficiency

    def cruise(self,verbose=False):
        """
        Predict mechanical power required in steady forward flight and climb.
        Two ways to calculate the drag:
            -Either use zero-lift drag coefficient c_d0 
            -Or use standard drag coefficicnet c_D
        Uses class parameters for wing properties and mass.
        
        Output:
            - Power required in Watts
        """
        if self.use_cd0:
            # Parasitic drag power
            c_1 = 0.5 * self.rho * self.c_d0 * self.A_wing
            # Lift-induced drag power
            c_2 = self.kappa * 2 * (self.W)**2 / (np.pi * self.oswald * self.ar * self.rho * self.A_wing)
            drag_force = c_1*self.vel_mag**2 + c_2/self.vel_mag**2 if self.vel_mag > 0 else 0
            if verbose:
                print(f"Using c_d0 = {self.c_d0:.4f} for drag calculation, resulting in drag force of {drag_force:.2f} N at velocity {self.vel_mag:.2f} m/s, altitude {self.pos[1]:.2f} m and density = {self.rho:.2f} kg/m³")
        else:
            
            drag_force = 0.5*self.rho*self.vel_mag**2*self.A_wing*self.c_D
            if verbose:
                print(f"Using c_D = {self.c_D:.4f} at AoA = {np.degrees(self.aoa):.1f}° for drag calculation, resulting in drag force of {drag_force:.2f} N at velocity {self.vel_mag:.2f} m/s and altitude {self.pos[1]:.2f} m")
        
        if self.mode == "descent":
            gravity = 0 # don't need to counteract gravity here 
        else:
            gravity = self.m*self.g*np.sin(self.climb_angle)

        return ((drag_force+gravity+self.m*self.acc_mag)*self.vel_mag)/self.efficiency if self.vel_mag > 0 else 0
    
    def update_temp_density(self):
        """
        Calculate air density and temperature using the barometric formula and ideal gas law.
        
        Uses standard atmosphere model with temperature lapse rate for altitudes up to 11km.
        Updates self.temp and self.rho based on current altitude self.pos[1].
        """
        # Constants for standard atmosphere (troposphere, up to 11km)
        T0 = self.temp_msl 
        P0 = 101325  # Sea level pressure in Pa
        L = -0.0065  # Temperature lapse rate in K/m
        R_specific = 287  # Specific gas constant for dry air in J/(kg·K)
        
        # Calculate temperature at altitude (linear lapse rate)
        self.temp = T0 + L * self.pos[1]
        
        # Calculate pressure at altitude using barometric formula
        # P(h) = P0 * (T(h)/T0)^(-g/(L*R))
        exponent = -self.g / (L * R_specific)
        P_alt = P0 * (self.temp / T0) ** exponent
        
        # Calculate density using ideal gas law: rho = P / (R * T)
        self.rho = P_alt / (R_specific * self.temp)

    def update_c_l_d(self):
        """
        Update lift and drag coefficient based on current angle of attack using linear interpolation from class parameters.
        """
        if self.aoa <= self.aoa_values[0]:
            self.c_L = self.c_l_values[0]
            self.c_D = self.c_d_values[0]
        elif self.aoa >= self.aoa_values[-1]:
            self.c_L = self.c_l_values[-1]
            self.c_D = self.c_d_values[-1]
        else:
            # Linear interpolation
            for i in range(len(self.aoa_values)-1):
                if self.aoa_values[i] <= self.aoa < self.aoa_values[i+1]:
                    # TODO: Should not be linear, but quadratic fit or similar. For this we need more data
                    slopeL = (self.c_l_values[i+1] - self.c_l_values[i]) / (self.aoa_values[i+1] - self.aoa_values[i])
                    self.c_L = self.c_l_values[i] + slopeL * (self.aoa - self.aoa_values[i])
                    slopeD = (self.c_d_values[i+1] - self.c_d_values[i]) / (self.aoa_values[i+1] - self.aoa_values[i])
                    self.c_D = self.c_d_values[i] + slopeD * (self.aoa - self.aoa_values[i])
                    break
        
    def update_state(self, dt):

        self.update_temp_density()

        self.climb_angle += self.angle_speed*dt
        
        self.aoa = self.climb_angle # To simplify things these are set to be equal and it doesn't change the dynamics
        
        if abs(self.acc_mag) > self.max_acceleration:
            self.acc_mag = self.max_acceleration*np.sign(self.acc_mag)

        if not self.use_cd0:
            self.update_c_l_d()
        
        if not self.mode in ['descent', 'transition_down']:
            self.kappa = np.cos(self.climb_angle)
            self.acc[0] = np.cos(self.climb_angle) * self.acc_mag
            self.acc[1] = np.sin(self.climb_angle) * self.acc_mag
            # Update velocity magnitude
            self.vel_mag += self.acc_mag * dt
            # Decompose into components using climb angle
            self.vel[0] = np.cos(self.climb_angle) * self.vel_mag
            self.vel[1] = np.sin(self.climb_angle) * self.vel_mag

        elif self.mode == 'descent':
            self.acc[1] = -self.g*(1-self.kappa)
            self.acc[0] = 0 # horizontal acceleration component
            self.vel[1] += self.acc[1] * dt

        elif self.mode == 'transition_down':
            self.vel[1] = 0
            self.vel[0] += self.acc[0] * dt
        
        self.ground_vel = self.vel + self.wind_vel

        if self.mode not in ["take-off", "landing"]:
            self.pos += self.ground_vel * dt
        else:
            self.pos += self.vel * dt

    def estimate_power(self,wind_correct = True, verbose=False):
        if wind_correct:
            wind_correct_factor = (0.15*abs(self.wind_vel[0])+0.05)
            wind_correct_factor *= 0.08*abs(self.wind_grad) 
            wind_cor = 1+wind_correct_factor # Heuristic addition based on actual power measurements of drones - see e.g. figure 6 in: https://arxiv.org/pdf/1703.10049
        else:
            wind_cor = 1
        if self.mode in  ['take-off', 'landing']:
            return self.hover_ductedfan()*wind_cor 
        elif self.mode in ['transition_up','transition_down']:
            frac = abs(self.climb_angle/np.radians(90))
            return (frac*self.hover_ductedfan()+(1-frac)*self.cruise())*wind_cor 
        elif self.mode in ['cruise_low','cruise_high','climb']:#'descent']:
            return self.cruise(verbose=verbose)*wind_cor
        elif self.mode in ['descent']:
            return 0.5*self.cruise(verbose=verbose)*wind_cor
        else:
            raise ValueError("Invalid mode")
    
    def optimize_climb_speed(self, mission_specs,climb_angle):
        """
        Optimize climb speed for minimum energy consumption during climb phase.
        Only works if using cd0 for drag calculation.
        Assuming power consumption is approximately constant
        """
        if not self.use_cd0:
            print("Cruise speed optimization only works when using cd0 for drag calculation.")
            return mission_specs['climb_speed']
        
        rho1 = self.rho
        true_pz1 = self.pos[1]
        self.pos[1] = mission_specs['alt_cruise']
        self.update_temp_density()
        rho2 = self.rho
        self.pos[1] = true_pz1 # Reset to original altitude
        self.rho = rho1 # Reset to original density
        rho_mean = (rho1 + rho2) / 2
        
        c_1 = 0.5 * rho_mean * self.c_d0 * self.A_wing
        kappa = np.cos(climb_angle)
        c_2 = kappa * 2 * (self.W)**2 / (np.pi * self.oswald * self.ar * rho_mean * self.A_wing)
        vel_opt = (c_2/c_1)**(1/4)
        
        return vel_opt

    def predict_mission_energy(self, mission_specs, mission_phases, dt=0.05, 
                               optimize_cruise_speed= True, 
                               optimize_climb_speed = True,
                               include_wind_correction = True,
                                 verbose = True):

        """
        Predict total energy consumption for a mission with time-step simulation.

        Each phase runs until its exit condition is met (altitude threshold, climb angle,
        or horizontal distance), with an Ornstein-Uhlenbeck process applied to wind.

        Input:
            - mission_specs: dict with mission parameters
                - distance: total horizontal distance to cover (m)
                - alt_takeoff: target altitude for take-off hover phase (m)
                - alt_cruise: cruise altitude, used as climb ceiling and cruise_high entry (m)
                - alt_trans_to_hover: altitude at which descent ends and transition-to-hover begins (m)
                - wind_speed: mean horizontal wind speed (m/s)
                - wind_turbulence_intensity: OU turbulence intensity as fraction of mean wind (default 0.05)
                - wind_correlation_time: OU gust correlation time in seconds (default 20.0)
                - climb_speed: target climb speed (m/s); overridden if optimize_climb_speed=True
                - cruise_speed: target cruise speed (m/s); overridden if optimize_cruise_speed=True
                - max_time: optional maximum mission duration (s); cruise speed is scaled up if exceeded
            - mission_phases: list of phase dicts, each specifying:
                - mode: one of 'take-off', 'transition_up', 'cruise_low', 'climb',
                        'cruise_high', 'descent', 'transition_down', 'landing'
                - acc_mag: scalar acceleration magnitude (m/s²), optional (default 0)
                - climb_angle: initial climb angle for the phase (rad), optional
                - angle_speed: rate of change of climb angle (rad/s), optional (default 0)
                - kappa: load factor (L/W) used in descent drag calculation, optional (default 1)
            - dt: simulation timestep in seconds (default 0.05)
            - optimize_cruise_speed: if True and use_cd0 is set, compute minimum-energy cruise speed (default True)
            - optimize_climb_speed: if True and use_cd0 is set, compute minimum-energy climb speed (default True)
            - include_wind_correction: if True, apply heuristic wind power correction factor (default True)
            - verbose: print per-phase and summary statistics (default True)

        Output:
            - Tuple of nine lists, one entry per simulation timestep:
                - power_list: instantaneous power draw (W)
                - alt_list: altitude (m)
                - xpos_list: horizontal position (m)
                - time_list: cumulative elapsed time (s)
                - temp_list: air temperature at current altitude (K)
                - rho_list: air density at current altitude (kg/m³)
                - wind_list: horizontal wind speed (m/s)
                - mode_list: current flight mode string
                - bpct: battery state of charge (%)
        """
        total_energy = 0.0
        total_time = 0.0
        distance_covered = 0.0

        # For plotting
        power_list = []
        alt_list = []
        xpos_list = []
        time_list = []
        mode_list = []
        bpct = []
        temp_list = []
        rho_list = []
        wind_list = []

        self.wind_vel = mission_specs['wind_speed'] * np.array([1.0, 0.0]) # assuming wind in x direction only

        # Ornstein-Uhlenbeck wind turbulence: mean-reverting colored noise
        # ref: https://www.sciencedirect.com/science/article/pii/S0360544220319496#fd1

        wind_mean = float(mission_specs['wind_speed'])
        wind_turbulence = float(mission_specs.get('wind_turbulence_intensity', 0.05))  # fraction of mean (or abs m/s if mean~0)
        wind_tau = float(mission_specs.get('wind_correlation_time', 20.0))            # gust correlation time in seconds
        wind_theta = 1.0 / wind_tau
        wind_sigma = wind_turbulence * max(abs(wind_mean), 1.0)  # avoid zero sigma when mean wind is 0
        wind_x = wind_mean  # OU state, initialised at mean

        climb_vel_opt = mission_specs.get('climb_speed', 0.0)
        self.vel_opt = mission_specs.get('cruise_speed', 0.0)
        climb_angle = None

        if verbose:
            print("\n--- MISSION DETAILS ---")
            time_limit = mission_specs.get('max_time', None)
            if time_limit is not None:
                print(f"Max mission time: {time_limit:.1f} s | ", end='')
            print(f"Total distance: {mission_specs['distance']/1000:.2f} km | Take-off max altitude: {mission_specs['alt_takeoff']} m | Max cruise altitude: {mission_specs['alt_cruise']} m | Wind speed: {self.wind_vel[0]:.2f} m/s | MSL Temperature {self.temp_msl-273.15} C \n")
            if self.use_cd0 and optimize_cruise_speed and optimize_climb_speed:
                print(f"Cruise speed: optimized | Climb speed: optimized \n")
            else:
                print(f"Cruise speed: {self.vel_opt:.2f} m/s | Climb speed: {climb_vel_opt:.2f} m/s\n")
        
        for phase in mission_phases:
            self.mode = phase['mode']
            self.acc_mag = phase['acc_mag'] if 'acc_mag' in phase else 0
            self.climb_angle = phase['climb_angle'] if 'climb_angle' in phase else self.climb_angle
            self.angle_speed = phase['angle_speed'] if 'angle_speed' in phase else 0 # assuming this is equal to change in climb angle
            self.kappa = phase['kappa'] if 'kappa' in phase else 1

            original_wind = self.wind_vel.copy()
            if self.mode in ['take-off', 'landing']:
                self.wind_vel = self.wind_vel*0.1 #np.array([0.0, 0.0])

            if self.mode in ['take-off']:
                def condition_mode():
                    return self.pos[1] <= mission_specs['alt_takeoff']
            
            elif self.mode in ['transition_up']:
                def condition_mode():
                    if self.climb_angle <= 0:
                        self.climb_angle = 0
                    return self.climb_angle > 0
            
            elif self.mode in ['cruise_low']:
                for p in mission_phases:
                    if p['mode'] == 'climb':
                        climb_angle = p['climb_angle']
                
                if optimize_climb_speed and self.use_cd0:
                    climb_vel_opt = self.optimize_climb_speed(mission_specs, climb_angle)
                    if verbose:
                        print(f"Optimized climb speed: {climb_vel_opt:.2f} m/s at altitude {self.pos[1]:.2f} m")
                else: 
                    climb_vel_opt = mission_specs['climb_speed']

                
                if climb_vel_opt > self.max_velocity:
                    print(f"Setting to max vel = {self.max_velocity}m/s")
                    climb_vel_opt = self.max_velocity
                
                if climb_vel_opt < self.min_velocity_cruise:
                    if verbose:
                        print(f"Setting to min vel = {self.min_velocity_cruise}m/s")
                    climb_vel_opt = self.min_velocity_cruise

                def condition_mode():
                    
                    if np.linalg.norm(self.vel) >= climb_vel_opt:
                        self.vel_mag = climb_vel_opt
                        self.vel[0] = np.cos(self.climb_angle) * self.vel_mag
                        self.vel[1] = np.sin(self.climb_angle) * self.vel_mag
                        self.acc = np.array([0.0, 0.0])
                        self.acc_mag = 0.0
                        self.angle_speed = np.radians(7.5)
                    return self.climb_angle < climb_angle
                
            elif self.mode in ['climb']:
                if verbose:
                    self.estimate_power(verbose=True) # for printing drag force
                def condition_mode():
                    if self.pos[1] >= mission_specs['alt_cruise']:
                        self.angle_speed = np.radians(-7.5)
                    return self.climb_angle > 0

            elif self.mode in ['cruise_high']:

                if verbose:
                    self.estimate_power(verbose=True) # for printing drag force
                if climb_angle is not None and climb_angle > 0 and climb_vel_opt > 0:
                    vertical_gain = max(0.0, mission_specs['alt_cruise'] - mission_specs['alt_takeoff'])
                    climb_time_est = vertical_gain / (climb_vel_opt * np.sin(climb_angle)) if np.sin(climb_angle) > 0 else 0.0
                    covered_by_climb = climb_time_est * climb_vel_opt * np.cos(climb_angle)
                else:
                    covered_by_climb = 0.0
                dcruise = mission_specs['distance'] - covered_by_climb

                if optimize_cruise_speed and self.use_cd0:
                    c_1 = 0.5 * self.rho * self.c_d0 * self.A_wing
                    c_2 = 2 * self.kappa * (self.W)**2 / (np.pi * self.oswald * self.ar * self.rho * self.A_wing)
                    #vel_opt = (c_2 / (3*c_1))**(1/4) this is not taking the distance into account
                    self.vel_opt = (c_2 / c_1)**(1/4)
                    if verbose:
                        print(f"Optimized cruise speed: {self.vel_opt:.2f} m/s at altitude {self.pos[1]:.2f} m to cover {dcruise/1000:.2f} km")
                else:
                    self.vel_opt = mission_specs['cruise_speed']
                
                # calculating descent horizontal distance based on constant vertical acceleration and constant horizontal speed
                for p in mission_phases:
                    if p['mode'] == 'descent':
                        kappa_descent = p['kappa']
                covered_by_descent = np.sqrt(2*(mission_specs['alt_cruise']-mission_specs['alt_trans_to_hover'])/(self.g*(1-kappa_descent)))*self.vel_opt
                if verbose:
                    print(f"Estimate of horizontal distance covered by descent: {covered_by_descent/1000:.2f} km")
                
                if mission_specs.get('max_time', None) is not None and self.vel_opt > 0:
                    estimated_time = (mission_specs['distance']-covered_by_descent) / self.vel_opt
                    if climb_angle is not None and climb_angle > 0 and climb_vel_opt > 0:
                        vertical_gain = max(0.0, mission_specs['alt_cruise'] - mission_specs['alt_takeoff'])
                        climb_time_est = vertical_gain / (climb_vel_opt * np.sin(climb_angle))
                        estimated_time += climb_time_est
                    if estimated_time > mission_specs['max_time']:
                        scale = estimated_time / mission_specs['max_time']
                        self.vel_opt *= scale
                        mission_specs['cruise_speed'] = self.vel_opt
                        if verbose:
                            print(f"Max mission time {mission_specs['max_time']:.1f}s exceeded by estimate {estimated_time:.1f}s.")
                            print(f"Increasing cruise speed to {self.vel_opt:.2f} m/s.")

                if self.vel_opt > self.max_velocity:
                    if verbose:
                        print(f"Setting to max vel = {self.max_velocity}m/s")
                    self.vel_opt = self.max_velocity
                
                if self.vel_opt < self.min_velocity_cruise:
                    if verbose:
                        print(f"Setting to min vel = {self.min_velocity_cruise}m/s")
                    self.vel_opt = self.min_velocity_cruise
                

                def condition_mode():
                    if np.linalg.norm(self.vel) >= self.vel_opt:
                        self.acc_mag = 0.0
                        self.vel_mag = self.vel_opt
                        self.vel[0] = np.cos(self.climb_angle) * self.vel_mag
                        self.vel[1] = np.sin(self.climb_angle) * self.vel_mag
                    return self.pos[0] <= mission_specs['distance']-covered_by_descent
                
            elif self.mode in ['descent']:
                def condition_mode():
                   return self.pos[1] >= mission_specs['alt_trans_to_hover'] 
            
            elif self.mode in ['transition_down']:
                self.acc[0] = -self.angle_speed/np.radians(90)*self.vel_opt
                self.acc[1] = 0.0
                def condition_mode():
                    if self.climb_angle >= np.radians(90):
                        self.climb_angle = np.radians(90)
                    return self.climb_angle < np.radians(90)
            
            elif self.mode in ['landing']: 
                self.vel = np.array([0.0, 0.0])
                self.vel_mag = 0.0
                def condition_mode():
                    return self.pos[1] >= 0

            if verbose:
                print(f"---Phase: {self.mode} | Acceleration: {self.acc_mag:.2f} m/s² | AoA: {np.degrees(self.climb_angle):.1f}° | AoA Speed: {np.degrees(self.angle_speed):.1f}°/s---")

            # Simulate over the phase with timestep dt
            energy_phase = 0
            time_phase = 0
            dist_phase = 0
            sensitivity = 1/dt # corresponding to 1 second
            sens_count = 0
            while condition_mode():
                # OU wind update: dw = θ(μ - w)dt + σ√dt·N(0,1)
                sens_count += 1 
                wind_old = wind_x
                wind_x += wind_theta * (wind_mean - wind_x) * dt + wind_sigma * np.sqrt(dt) * np.random.randn()
                self.wind_vel = np.array([wind_x, 0.0])
                self.wind_grad = (wind_x - wind_old) / dt
                wind_list.append(self.wind_vel[0])

                # Update state and compute power consumption
                self.update_state(dt)
                power = self.estimate_power(wind_correct=include_wind_correction)
                power_list.append(power)
                alt_list.append(self.pos[1])
                xpos_list.append(self.pos[0])
   
                energy_used = power * dt
                self.battery_pct -= energy_used / self.battery_capacity * 100
                bpct.append(self.battery_pct)

                # Accumulate energy, time and distance
                total_energy += energy_used
                energy_phase += energy_used
                total_time += dt
                time_phase += dt
                dist_phase += self.ground_vel[0] * dt
                time_list.append(total_time)
                mode_list.append(self.mode)
                rho_list.append(self.rho)
                temp_list.append(self.temp)

            self.wind_vel = original_wind

            if verbose:
                print(f"Duration: {time_phase:.1f} s ({time_phase/60:.2f} min) | Energy consumption: {energy_phase/3.6e6:.3f} kWh | Average power: {energy_phase/time_phase/1000:.2f} kW | Distance covered: {dist_phase/1000:.2f} km | Battery remaining: {self.battery_pct:.2f}%\n")

        distance_covered = self.pos[0]
        if verbose:
            print("\n--- MISSION SUMMARY ---")
            print(f"Total mission time: {total_time} s ({total_time/60:.2f} min)")
            print(f"Total energy: {total_energy/3.6e6:.3f} kWh ({total_energy/1e6:.3f} MJ)")
            print(f"Average power: {total_energy/total_time/1000:.2f} kW")
            print(f"Distance covered: {distance_covered/1000:.2f} km")
            print(f"Final battery percentage: {self.battery_pct:.2f}%")
        
        return power_list, alt_list, xpos_list, time_list, temp_list, rho_list, wind_list, mode_list, bpct