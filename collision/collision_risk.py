# collision/collision_risk.py
import numpy as np
from orbit.propagate_orbit import propagate

def compute_minimum_distance(r0_sat, v0_sat, r0_obj, v0_obj, duration_s=3600):
    t, pos_sat, vel_sat = propagate(r0_sat, v0_sat, duration_s)
    t2, pos_obj, vel_obj = propagate(r0_obj, v0_obj, duration_s)
    # interpolate to same times if needed (both use same t)
    dists = np.linalg.norm(pos_sat - pos_obj, axis=1)
    min_idx = np.argmin(dists)
    return dists[min_idx], t[min_idx], pos_sat[min_idx], pos_obj[min_idx]

def risk_assessment(distance_km, threshold_km=0.05):
    # threshold_km ~ 50 meters = 0.05 km
    if distance_km < threshold_km:
        return "HIGH"
    elif distance_km < threshold_km*5:
        return "MEDIUM"
    else:
        return "LOW"

if __name__ == "__main__":
    # Demo using example orbits (these are toy numbers)
    sat_r = [7000, 0, 0]
    sat_v = [0, 7.5, 0]
    obj_r = [7000.1, 0.01, 0]
    obj_v = [0, 7.49, 0.001]
    d, t_min, sat_p, obj_p = compute_minimum_distance(sat_r, sat_v, obj_r, obj_v, duration_s=3600)
    print(f"Min distance km: {d:.6f} at t={t_min:.1f}s -> risk {risk_assessment(d)}")
