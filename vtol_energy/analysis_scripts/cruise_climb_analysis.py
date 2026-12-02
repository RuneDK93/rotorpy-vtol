from energy_pred import VTOLp
import matplotlib.pyplot as plt
import numpy as np

if __name__ == '__main__':

    config_path = '../vtol_param.ini'
    vtol = VTOLp(config_path, use_cd0=True, verbose=True)
    vtol.mode = "cruise_high"
    vtol.use_cd0 = True
    vtol.climb_angle = 0

        # Power as function of speed
    print("\n--- CRUISE SPEED ANALYSIS ---")
    vels = np.linspace(100, 350, 1000)*0.2777778 # m/s
    distance_analysis = 400000 # 350 km
    alts = [150,1000,3000,7000]

    print(f"Covering {distance_analysis/1000} kilometers\n")
    plt.figure(figsize=(10, 6))
    e = []
    for z in alts:
        print(f"Altitude = {z} meter")
        p = []
        
        vtol.pos[1] = z
        vtol.update_temp_density()
        c_1 = 0.5 * vtol.rho * vtol.c_d0 * vtol.A_wing
        # Lift-induced drag power
        c_2 = vtol.kappa * 2 * (vtol.W)**2 / (np.pi * vtol.oswald * vtol.ar * vtol.rho * vtol.A_wing)
        vmin = (c_2 / (c_1))**(1/4)
        vtol.vel_mag = vmin
        print(f"vmin = {vmin/0.2777778} km/h with:")
        print(f"Power = {vtol.cruise()/1000} kW")
        print(f"Time: {(distance_analysis/vmin)/60} min.")
        print(f"Total energy = {(distance_analysis/vmin)*vtol.cruise()/3.6e6} kWh\n")
        for i, v in enumerate(vels):
            vtol.vel_mag = v
            power = vtol.cruise()
            time = distance_analysis/v 
            p.append(power/1000) #kW
            e.append(time*power/3.6e6) # kWh
        plt.plot(vels/0.2777778,p,label=f"{z} m")
    
    plt.legend()
    plt.xlabel('velocity [km/h]')
    plt.ylabel('Power [kW]')
    plt.title('Power at steady level flight')
    plt.grid(True)
    plt.show()
    plt.close()

    plt.figure(figsize=(10, 6))
    for i, z in enumerate(alts):
        plt.plot(vels/0.2777778,e[i*len(vels):i*len(vels)+len(vels)],label=f"{z} m")
    plt.legend()
    plt.xlabel('velocity [km/h]')
    #plt.ylim(0, 800)
    #plt.xlim(200, 400)
    plt.ylabel('Energy [kWh]')
    plt.title(f'Energy at steady level flight covering {distance_analysis/1000} km')
    plt.grid(True)
    plt.show()
    plt.close()