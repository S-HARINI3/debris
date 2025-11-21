# orbit/propagate_orbit.py
import numpy as np
from scipy.integrate import odeint

MU = 398600.4418  # Earth's mu, km^3/s^2

def two_body(state, t):
    rx, ry, rz, vx, vy, vz = state
    r = np.array([rx,ry,rz])
    r_norm = np.linalg.norm(r)
    acc = -MU * r / (r_norm**3)
    return [vx, vy, vz, acc[0], acc[1], acc[2]]

def propagate(r0, v0, t_secs):
    # r0, v0 in km and km/s
    state0 = list(r0) + list(v0)
    t = np.linspace(0, t_secs, max(10, int(t_secs/10)+1))
    traj = odeint(two_body, state0, t)
    return t, traj[:, :3], traj[:, 3:]

if __name__ == "__main__":
    # Example: circular LEO ~7000 km radius
    r0 = [7000, 0, 0]
    # velocity for circular orbit: sqrt(mu/r)
    v0 = [0, np.sqrt(MU/np.linalg.norm(r0)), 0]
    t, positions, velocities = propagate(r0, v0, 3600)  # 1 hour
    print("Propagated positions shape:", positions.shape)
