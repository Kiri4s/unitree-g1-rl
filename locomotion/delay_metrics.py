"""Episode-level stopping metrics, independent of the simulator."""
import numpy as np


def stopping_metrics(speeds, distances, dt: float, switch_tick: int, horizon_ticks: int,
                     fell: bool, completed: bool) -> dict:
    """End-of-tick world-horizontal speed and path increments represent tick intervals.

    Stop onset is the beginning of the first 0.5 s interval strictly below 0.05 m/s.
    A fall is always failure; a missing event at the horizon is right censored.
    """
    speeds, distances = np.asarray(speeds), np.asarray(distances)
    if len(speeds) != len(distances) or dt <= 0:
        raise ValueError('Speed/path samples must have equal length and positive dt')
    post = speeds[switch_tick:]
    required = int(np.ceil(0.5 / dt - 1e-10))
    run, onset = 0, None
    for i, speed in enumerate(post):
        run = run + 1 if speed < 0.05 else 0
        if run >= required:
            onset = i - required + 1
            break
    reached = onset is not None and not fell
    residual_ticks = round(1. / dt)
    residual = (float(np.mean(speeds[-residual_ticks:]))
                if completed and len(speeds) == horizon_ticks and len(speeds) >= residual_ticks else None)
    window = max(0, len(speeds) - switch_tick) * dt
    return {'stop_status': 'failure' if fell else ('reached' if reached else 'censored'),
            'stop_reached': reached, 'stop_censored': not fell and not reached,
            'stop_time_s': onset * dt if reached else None,
            'path_after_switch_until_episode_end_m': float(np.sum(distances[switch_tick:])) if window > 0 else None,
            'path_after_switch_window_s': window,
            'path_after_switch_until_stop_m': float(np.sum(distances[switch_tick:switch_tick + onset])) if reached else None,
            'path_until_stop_window_s': onset * dt if reached else None,
            'residual_speed_last_full_second_m_s': residual}
