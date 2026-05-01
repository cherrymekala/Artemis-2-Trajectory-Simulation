import argparse
import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

try:
    from vpython import (
        canvas,
        color,
        graph,
        gcurve,
        mag,
        rate,
        sphere,
        textures,
        norm as vp_norm,
        vector,
    )

    VPYTHON_AVAILABLE = True
except Exception:
    VPYTHON_AVAILABLE = False


@dataclass
class SimResult:
    dt: float
    include_sun: bool
    min_moon_distance_m: float
    min_moon_distance_time_s: float
    max_moon_distance_m: float
    max_moon_distance_time_s: float
    burn_energy_before_j: float
    burn_energy_after_j: float
    post_tli_energy_drift_frac: float
    final_spacecraft_pos_m: np.ndarray
    final_spacecraft_vel_mps: np.ndarray


def norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def unit(v: np.ndarray) -> np.ndarray:
    n = norm(v)
    if n == 0.0:
        return np.zeros(3)
    return v / n


def accel_two_body(mu: float, rel_pos: np.ndarray) -> np.ndarray:
    r = norm(rel_pos)
    if r == 0.0:
        return np.zeros(3)
    return -mu * rel_pos / (r**3)


def energy_components(
    artemis_pos: np.ndarray,
    artemis_vel: np.ndarray,
    moon_pos: np.ndarray,
    m: float,
    g: float,
    me: float,
    mm: float,
) -> Dict[str, float]:
    r_earth = norm(artemis_pos)
    r_moon = norm(artemis_pos - moon_pos)
    ke = 0.5 * m * float(np.dot(artemis_vel, artemis_vel))
    pe_earth = -g * me * m / r_earth
    pe_moon = -g * mm * m / r_moon
    return {
        "ke": ke,
        "pe_earth": pe_earth,
        "pe_moon": pe_moon,
        "total": ke + pe_earth + pe_moon,
    }


def simulate(
    dt: float = 5.0,
    include_sun: bool = False,
    adaptive_close_approach: bool = True,
) -> SimResult:
    # Constants from the original script.
    g = 6.67e-11
    me = 5.972e24
    re = 6.378e6
    rem = 384.4e6
    rm = 1.737e6
    mm = 7.348e22
    t_orbit = 27.321 * 24 * 3600
    thetam = 31.8 * math.pi / 180.0

    # Optional Sun perturbation (tidal acceleration in Earth-centered frame).
    ms = 1.9885e30
    au = 1.495978707e11
    sun_pos = np.array([au, 0.0, 0.0])

    # Initial Moon state.
    moon_pos = np.array([rem * math.cos(thetam), rem * math.sin(thetam), 0.0])
    v0 = math.sqrt(g * me / rem)
    moon_momentum = mm * np.array([-v0 * math.sin(thetam), v0 * math.cos(thetam), 0.0])

    # Initial Artemis state.
    rp = 185e3 + re
    ra = 74e6 + re
    a = 0.5 * (ra + rp)
    vp = math.sqrt(g * me * (2.0 / rp - 1.0 / a))

    m = 1.0
    artemis_pos = np.array([0.0, -rp, 0.0])
    artemis_momentum = m * np.array([vp, 0.0, 0.0])

    t = 0.0
    tdelay = 0.129 * 3600.0
    vtl = 10850.0
    tlaunch = 25.0 * 3600.0 + tdelay
    tend = 93.0 * 3600.0

    burn_energy_before = float("nan")
    burn_energy_after = float("nan")
    post_tli_energies: List[float] = []

    min_moon_distance = float("inf")
    max_moon_distance = 0.0
    min_moon_distance_time = t
    max_moon_distance_time = t

    current_dt = dt

    # Phase 1: Moon evolves; Artemis parked.
    while t < tdelay:
        moon_acc = accel_two_body(g * me, moon_pos)
        if include_sun:
            sun_to_moon = sun_pos - moon_pos
            sun_to_earth = sun_pos
            moon_acc += g * ms * (
                sun_to_moon / (norm(sun_to_moon) ** 3)
                - sun_to_earth / (norm(sun_to_earth) ** 3)
            )

        moon_momentum += mm * moon_acc * current_dt
        moon_pos += (moon_momentum / mm) * current_dt
        t += current_dt

    # Phase 2: Earth-gravity coast before translunar injection.
    while t < tlaunch:
        moon_acc = accel_two_body(g * me, moon_pos)
        if include_sun:
            sun_to_moon = sun_pos - moon_pos
            sun_to_earth = sun_pos
            moon_acc += g * ms * (
                sun_to_moon / (norm(sun_to_moon) ** 3)
                - sun_to_earth / (norm(sun_to_earth) ** 3)
            )

        artemis_acc = accel_two_body(g * me, artemis_pos)
        if include_sun:
            sun_to_sc = sun_pos - artemis_pos
            sun_to_earth = sun_pos
            artemis_acc += g * ms * (
                sun_to_sc / (norm(sun_to_sc) ** 3)
                - sun_to_earth / (norm(sun_to_earth) ** 3)
            )

        moon_momentum += mm * moon_acc * current_dt
        moon_pos += (moon_momentum / mm) * current_dt

        artemis_momentum += m * artemis_acc * current_dt
        artemis_pos += (artemis_momentum / m) * current_dt

        t += current_dt

    # Translunar injection burn.
    burn_energy_before = energy_components(
        artemis_pos,
        artemis_momentum / m,
        moon_pos,
        m,
        g,
        me,
        mm,
    )["total"]

    artemis_momentum = m * vtl * unit(artemis_momentum)

    burn_energy_after = energy_components(
        artemis_pos,
        artemis_momentum / m,
        moon_pos,
        m,
        g,
        me,
        mm,
    )["total"]

    # Phase 3: translunar + flyby + return leg.
    while t < tend:
        ram = artemis_pos - moon_pos

        if adaptive_close_approach and norm(ram) < 2.0 * rm:
            current_dt = min(current_dt, 2.0)

        moon_acc = accel_two_body(g * me, moon_pos)
        artemis_acc = accel_two_body(g * me, artemis_pos) + accel_two_body(g * mm, ram)

        if include_sun:
            sun_to_moon = sun_pos - moon_pos
            sun_to_earth = sun_pos
            moon_acc += g * ms * (
                sun_to_moon / (norm(sun_to_moon) ** 3)
                - sun_to_earth / (norm(sun_to_earth) ** 3)
            )

            sun_to_sc = sun_pos - artemis_pos
            artemis_acc += g * ms * (
                sun_to_sc / (norm(sun_to_sc) ** 3)
                - sun_to_earth / (norm(sun_to_earth) ** 3)
            )

        moon_momentum += mm * moon_acc * current_dt
        moon_pos += (moon_momentum / mm) * current_dt

        artemis_momentum += m * artemis_acc * current_dt
        artemis_pos += (artemis_momentum / m) * current_dt

        moon_distance = norm(artemis_pos - moon_pos)
        if moon_distance < min_moon_distance:
            min_moon_distance = moon_distance
            min_moon_distance_time = t
        if moon_distance > max_moon_distance:
            max_moon_distance = moon_distance
            max_moon_distance_time = t

        e = energy_components(
            artemis_pos,
            artemis_momentum / m,
            moon_pos,
            m,
            g,
            me,
            mm,
        )["total"]
        post_tli_energies.append(e)

        t += current_dt

    e0 = post_tli_energies[0]
    post_tli_energy_drift = max(abs((ei - e0) / e0) for ei in post_tli_energies)

    return SimResult(
        dt=dt,
        include_sun=include_sun,
        min_moon_distance_m=min_moon_distance,
        min_moon_distance_time_s=min_moon_distance_time,
        max_moon_distance_m=max_moon_distance,
        max_moon_distance_time_s=max_moon_distance_time,
        burn_energy_before_j=burn_energy_before,
        burn_energy_after_j=burn_energy_after,
        post_tli_energy_drift_frac=post_tli_energy_drift,
        final_spacecraft_pos_m=artemis_pos,
        final_spacecraft_vel_mps=artemis_momentum / m,
    )


def run_visual_simulation(
    dt: float = 5.0,
    include_sun: bool = False,
    adaptive_close_approach: bool = True,
    animate_rate: int = 1700,
    caption_update_steps: int = 20,
) -> SimResult:
    if not VPYTHON_AVAILABLE:
        raise RuntimeError("VPython is not available in this environment.")
    # Constants and initial conditions copied from trajectory.py.
    G = 6.67e-11
    Me = 5.972e24
    Re = 6.378e6
    rem = 384.4e6
    Rm = 1.737e6
    Mm = 7.348e22
    T = 27.321 * 24 * 3600
    thetam = 31.8 * math.pi / 180.0

    # Full-screen visual layout: graphs on the left, 3D scene on the right.
    scene = canvas(
        title="Artemis trajectory with analysis",
        width=1280,
        height=900,
        align="right",
        fullscreen=True,
        background=color.black,
    )

    _ = scene  # Keep reference explicit for linters.

    traj_graph = graph(
        title="XY trajectory",
        xtitle="x (m)",
        ytitle="y (m)",
        width=420,
        height=240,
        align="left",
    )
    traj_sc = gcurve(graph=traj_graph, color=color.cyan)
    traj_moon = gcurve(graph=traj_graph, color=color.orange)

    energy_graph = graph(
        title="Spacecraft total energy after TLI",
        xtitle="t (hours)",
        ytitle="E (J)",
        width=420,
        height=240,
        align="left",
    )
    energy_curve = gcurve(graph=energy_graph, color=color.green)

    distance_graph = graph(
        title="Spacecraft-Moon distance",
        xtitle="t (hours)",
        ytitle="distance (km)",
        width=420,
        height=240,
        align="left",
    )
    distance_curve = gcurve(graph=distance_graph, color=color.yellow)

    earth = sphere(pos=vector(0, 0, 0), radius=Re, texture=textures.earth, shininess=0)
    earth.rotate(origin=vector(0, 0, 0), axis=vector(1, 0, 0), angle=math.pi / 2)
    moon = sphere(pos=vector(rem * math.cos(thetam), rem * math.sin(thetam), 0), radius=2 * Rm, shininess=0, make_trail=False)
    v0 = 2 * math.pi * rem / T
    v0 = math.sqrt(G * Me / rem)
    moon.p = Mm * vector(-v0 * math.sin(thetam), v0 * math.cos(thetam), 0)

    rp = 185e3 + Re
    ra = 74e6 + Re
    a = (ra + rp) / 2
    vp = math.sqrt(G * Me * (2 / rp - 1 / a))
    print("vp = ", vp)
    artemis = sphere(pos=vector(0, -rp, 0), radius=Re / 30, color=color.magenta, make_trail=True)
    m = 1
    va0 = 26000e3 / 3600
    print(va0)
    artemis.p = m * vector(vp, 0, 0)

    t = 0
    dt_local = dt
    tdelay = 0.129 * 3600
    vtl = 10850
    tlaunch = 25 * 3600 + tdelay

    burn_energy_before = float("nan")
    burn_energy_after = float("nan")
    post_tli_energies: List[float] = []
    min_moon_distance = float("inf")
    max_moon_distance = 0.0
    min_moon_distance_time = t
    max_moon_distance_time = t

    def update_caption(phase: str) -> None:
        if post_tli_energies:
            e_ref = post_tli_energies[0]
            drift_pct = 100.0 * max(abs((ei - e_ref) / e_ref) for ei in post_tli_energies)
            current_energy = post_tli_energies[-1]
            energy_text = f"{current_energy:.6e} J"
        else:
            drift_pct = 0.0
            energy_text = "N/A (pre-TLI)"

        min_text = "N/A" if min_moon_distance == float("inf") else f"{min_moon_distance / 1e3:.1f} km"
        max_text = "N/A" if max_moon_distance == 0.0 else f"{max_moon_distance / 1e3:.1f} km"
        scene.caption = (
            "Real-time mission dashboard\n"
            f"phase: {phase}\n"
            f"sim time: {t / 3600.0:.2f} h\n"
            f"dt: {dt_local:.2f} s\n"
            f"current moon distance: {mag(artemis.pos - moon.pos) / 1e3:.1f} km\n"
            f"closest/farthest moon distance: {min_text} / {max_text}\n"
            f"current total energy: {energy_text}\n"
            f"post-TLI max energy drift: {drift_pct:.4f}%\n"
        )

    update_caption("Pre-launch hold")

    while t < tdelay:
        rate(animate_rate)
        Fm = -G * Mm * Me * vp_norm(moon.pos) / mag(moon.pos) ** 2
        moon.p = moon.p + Fm * dt_local
        moon.pos = moon.pos + moon.p * dt_local / Mm
        t = t + dt_local
        if int(t / dt_local) % max(1, caption_update_steps) == 0:
            update_caption("Pre-launch hold")

    while t < tlaunch:
        rate(animate_rate)
        Fm = -G * Mm * Me * vp_norm(moon.pos) / mag(moon.pos) ** 2
        Fa = -G * Me * m * vp_norm(artemis.pos) / mag(artemis.pos) ** 2
        moon.p = moon.p + Fm * dt_local
        moon.pos = moon.pos + moon.p * dt_local / Mm
        artemis.p = artemis.p + Fa * dt_local
        artemis.pos = artemis.pos + artemis.p * dt_local / m
        t = t + dt_local
        if int(t / dt_local) % max(1, caption_update_steps) == 0:
            update_caption("Earth-orbit checkout")

    burn_energy_before = energy_components(
        np.array([artemis.pos.x, artemis.pos.y, artemis.pos.z]),
        np.array([artemis.p.x / m, artemis.p.y / m, artemis.p.z / m]),
        np.array([moon.pos.x, moon.pos.y, moon.pos.z]),
        m,
        G,
        Me,
        Mm,
    )["total"]
    artemis.p = m * vtl * vp_norm(artemis.p)
    burn_energy_after = energy_components(
        np.array([artemis.pos.x, artemis.pos.y, artemis.pos.z]),
        np.array([artemis.p.x / m, artemis.p.y / m, artemis.p.z / m]),
        np.array([moon.pos.x, moon.pos.y, moon.pos.z]),
        m,
        G,
        Me,
        Mm,
    )["total"]

    while t < 93 * 3600:
        rate(animate_rate)
        Fm = -G * Mm * Me * vp_norm(moon.pos) / mag(moon.pos) ** 2
        ram = artemis.pos - moon.pos
        if mag(ram) < 2 * Rm:
            dt_local = 2
        Fa = -G * Me * m * vp_norm(artemis.pos) / mag(artemis.pos) ** 2 - G * Mm * m * vp_norm(ram) / mag(ram) ** 2
        moon.p = moon.p + Fm * dt_local
        moon.pos = moon.pos + moon.p * dt_local / Mm
        artemis.p = artemis.p + Fa * dt_local
        artemis.pos = artemis.pos + artemis.p * dt_local / m

        moon_distance = mag(ram)
        if moon_distance < min_moon_distance:
            min_moon_distance = moon_distance
            min_moon_distance_time = t
        if moon_distance > max_moon_distance:
            max_moon_distance = moon_distance
            max_moon_distance_time = t

        e = energy_components(
            np.array([artemis.pos.x, artemis.pos.y, artemis.pos.z]),
            np.array([artemis.p.x / m, artemis.p.y / m, artemis.p.z / m]),
            np.array([moon.pos.x, moon.pos.y, moon.pos.z]),
            m,
            G,
            Me,
            Mm,
        )["total"]
        post_tli_energies.append(e)
        traj_sc.plot(artemis.pos.x, artemis.pos.y)
        traj_moon.plot(moon.pos.x, moon.pos.y)
        energy_curve.plot(t / 3600.0, e)
        distance_curve.plot(t / 3600.0, moon_distance / 1e3)
        t = t + dt_local
        if int(t / max(1, dt_local)) % max(1, caption_update_steps) == 0:
            update_caption("Translunar coast + flyby + return")

    post_tli_energy_drift = 0.0 if not post_tli_energies else max(abs((ei - post_tli_energies[0]) / post_tli_energies[0]) for ei in post_tli_energies)

    return SimResult(
        dt=dt,
        include_sun=include_sun,
        min_moon_distance_m=min_moon_distance,
        min_moon_distance_time_s=min_moon_distance_time,
        max_moon_distance_m=max_moon_distance,
        max_moon_distance_time_s=max_moon_distance_time,
        burn_energy_before_j=burn_energy_before,
        burn_energy_after_j=burn_energy_after,
        post_tli_energy_drift_frac=post_tli_energy_drift,
        final_spacecraft_pos_m=np.array([artemis.pos.x, artemis.pos.y, artemis.pos.z]),
        final_spacecraft_vel_mps=np.array([artemis.p.x / m, artemis.p.y / m, artemis.p.z / m]),
    )


def earth_moon_zero_force_point(rem: float, me: float, mm: float) -> Dict[str, float]:
    # Solve G*Me/x^2 = G*Mm/(rem-x)^2 along the Earth-Moon line.
    x_from_earth = rem / (1.0 + math.sqrt(mm / me))
    x_from_moon = rem - x_from_earth
    return {
        "from_earth_m": x_from_earth,
        "from_moon_m": x_from_moon,
    }


def timestep_study() -> Dict[str, object]:
    dt_values = [0.5, 1, 2, 5, 10, 20, 30, 60, 120]
    reference = simulate(dt=0.5, include_sun=False, adaptive_close_approach=False)

    rows = []
    largest_accurate_dt = None
    for dt in dt_values:
        result = simulate(dt=dt, include_sun=False, adaptive_close_approach=False)

        err_min = abs(result.min_moon_distance_m - reference.min_moon_distance_m) / reference.min_moon_distance_m
        err_max = abs(result.max_moon_distance_m - reference.max_moon_distance_m) / reference.max_moon_distance_m
        drift = result.post_tli_energy_drift_frac

        # Practical criterion for this model.
        accurate = (err_min <= 0.01) and (err_max <= 0.01) and (drift <= 0.02)
        if accurate:
            largest_accurate_dt = dt

        rows.append(
            {
                "dt_s": dt,
                "err_min_moon_dist_frac": err_min,
                "err_max_moon_dist_frac": err_max,
                "energy_drift_frac": drift,
                "accurate": accurate,
            }
        )

    return {
        "reference_dt_s": 0.5,
        "rows": rows,
        "largest_accurate_dt_s": largest_accurate_dt,
    }


def fmt_hours(seconds: float) -> float:
    return seconds / 3600.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Artemis trajectory visual + analysis harness")
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Run VPython animation while computing analysis metrics.",
    )
    parser.add_argument(
        "--include-sun",
        action="store_true",
        help="Include Sun perturbation in the displayed simulation.",
    )
    parser.add_argument("--dt", type=float, default=5.0, help="Base simulation time-step in seconds.")
    parser.add_argument(
        "--realtime-steps",
        type=int,
        default=20,
        help="How many simulation steps between on-screen dashboard updates in visual mode.",
    )
    args = parser.parse_args()

    g = 6.67e-11
    me = 5.972e24
    mm = 7.348e22
    rem = 384.4e6

    if args.visual:
        if not VPYTHON_AVAILABLE:
            raise RuntimeError("--visual requested but VPython is unavailable.")
        displayed = run_visual_simulation(
            dt=args.dt,
            include_sun=args.include_sun,
            adaptive_close_approach=True,
            caption_update_steps=args.realtime_steps,
        )
    else:
        displayed = simulate(dt=args.dt, include_sun=args.include_sun, adaptive_close_approach=True)

    baseline = simulate(dt=args.dt, include_sun=False, adaptive_close_approach=True)
    with_sun = simulate(dt=args.dt, include_sun=True, adaptive_close_approach=True)

    zf = earth_moon_zero_force_point(rem=rem, me=me, mm=mm)
    step = timestep_study()

    print("=== Artemis Trajectory Combined Visual + Analysis ===")
    print(f"Displayed run: visual={args.visual}, include_sun={args.include_sun}, dt={args.dt} s")
    print()

    print("1) Energy during TLI + return leg")
    print(f"   Energy just before TLI burn: {displayed.burn_energy_before_j:.6e} J")
    print(f"   Energy just after TLI burn : {displayed.burn_energy_after_j:.6e} J")
    print(
        "   Burn-induced energy jump    : "
        f"{(displayed.burn_energy_after_j - displayed.burn_energy_before_j):.6e} J"
    )
    print(
        "   Max post-TLI energy drift   : "
        f"{100.0 * displayed.post_tli_energy_drift_frac:.4f}%"
    )
    print("   (KE + PE_earth + PE_moon tracked each step.)")
    print()

    print("2) Closest and farthest distance from Moon")
    print(
        "   Closest approach: "
        f"{displayed.min_moon_distance_m/1e3:.3f} km"
        f" at t={fmt_hours(displayed.min_moon_distance_time_s):.3f} h"
    )
    print(
        "   Farthest distance: "
        f"{displayed.max_moon_distance_m/1e3:.3f} km"
        f" at t={fmt_hours(displayed.max_moon_distance_time_s):.3f} h"
    )
    print()

    print("3) Earth-Moon zero-force point (gravity only)")
    print(f"   From Earth center: {zf['from_earth_m']/1e3:.3f} km")
    print(f"   From Moon center : {zf['from_moon_m']/1e3:.3f} km")
    print()

    print("4) Time-step sensitivity study")
    print(f"   Reference run: dt = {step['reference_dt_s']} s")
    print("   Columns: dt, err(min dist), err(max dist), post-TLI energy drift, accurate")
    for row in step["rows"]:
        print(
            f"   {row['dt_s']:>6.1f} s | "
            f"{100.0*row['err_min_moon_dist_frac']:>7.3f}% | "
            f"{100.0*row['err_max_moon_dist_frac']:>7.3f}% | "
            f"{100.0*row['energy_drift_frac']:>7.3f}% | "
            f"{row['accurate']}"
        )
    print(f"   Largest dt marked accurate: {step['largest_accurate_dt_s']} s")
    print()

    print("5) Sun perturbation impact (tidal model)")
    dmin = with_sun.min_moon_distance_m - baseline.min_moon_distance_m
    dmax = with_sun.max_moon_distance_m - baseline.max_moon_distance_m
    final_delta = norm(with_sun.final_spacecraft_pos_m - baseline.final_spacecraft_pos_m)
    print(f"   Delta closest approach: {dmin/1e3:.3f} km")
    print(f"   Delta farthest distance: {dmax/1e3:.3f} km")
    print(f"   End-of-run position change: {final_delta/1e3:.3f} km")


if __name__ == "__main__":
    main()
