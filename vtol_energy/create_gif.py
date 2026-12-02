from curses.ascii import alt
import sys
from tabnanny import verbose
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import configparser

def save_power_time_gif(time_list, power_list, xpos_list, alt_list, mode_list, mode_colors, 
                        output_path, fps=1, mode_fps=None, bpct=None, save=False):
    """Save a GIF animation showing power consumption and altitude over time (shared time axis)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
    ax1.set_ylabel('Power (kW)', fontsize=12)
    ax1.set_title('Power Consumption', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Altitude (m)', fontsize=12)
    ax2.set_title('Altitude', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    time_array = np.array(time_list)
    power_array = np.array(power_list) / 1000.0
    alt_array = np.array(alt_list)
    xpos_array = np.array(xpos_list)
    bpct_array = np.array(bpct) if bpct is not None else np.zeros_like(power_array)

    # Subsample frames so we show one time-step per full second of mission time
    t_min = int(np.floor(time_array.min()))
    t_max = int(np.floor(time_array.max()))
    frame_indices = []
    for s in range(t_min, t_max + 1):
        inds = np.where((time_array >= s) & (time_array < s + 1))[0]
        if inds.size > 0:
            frame_indices.append(int(inds[-1]))
    # ensure final index is included
    if len(frame_indices) == 0 or frame_indices[-1] != len(time_array) - 1:
        frame_indices.append(len(time_array) - 1)

    # Trim 90% of the middle of long 'cruise_high' runs: keep only first/last 5% of that run
    def trim_mode_middle(indices, mode_list, mode_name='cruise_high', keep_frac=0.05):
        if not indices:
            return indices
        new_indices = []
        run = [indices[0]]
        for idx in indices[1:]:
            # consider contiguous in time when idx differs by 1 second index (frame_indices are per-second)
            if mode_list[idx] == mode_list[run[-1]] and idx == run[-1] + 1:
                run.append(idx)
            else:
                # process completed run
                if mode_list[run[0]] == mode_name and len(run) > 2:
                    n = len(run)
                    keep = max(1, int(np.ceil(n * keep_frac)))
                    # ensure we don't overlap
                    if keep * 2 >= n:
                        new_indices.extend(run)
                    else:
                        new_indices.extend(run[:keep])
                        new_indices.extend(run[-keep:])
                else:
                    new_indices.extend(run)
                run = [idx]
        # process last run
        if run:
            if mode_list[run[0]] == mode_name and len(run) > 2:
                n = len(run)
                keep = max(1, int(np.ceil(n * keep_frac)))
                if keep * 2 >= n:
                    new_indices.extend(run)
                else:
                    new_indices.extend(run[:keep])
                    new_indices.extend(run[-keep:])
            else:
                new_indices.extend(run)
        # remove duplicates and keep order
        seen = set()
        ordered = []
        for v in new_indices:
            if v not in seen:
                seen.add(v)
                ordered.append(v)
        return ordered

    frame_indices = trim_mode_middle(frame_indices, mode_list, mode_name='cruise_high', keep_frac=0.01)

    # Precompute per-mode y-limits (min/max power for that mode +/- 0.01)
    mode_ylim = {}
    mode_arr = np.array(mode_list)
    unique_modes = list(dict.fromkeys(mode_list))
    for mode in unique_modes:
        inds = np.where(mode_arr == mode)[0]
        if inds.size > 0:
            vals = power_array[inds]
            lo = float(np.min(vals) - 0.01*np.max(vals))
            hi = float(np.max(vals) + 0.01*np.max(vals))
            if lo < 0:
                lo = 0.0
            mode_ylim[mode] = (lo, hi)
        else:
            mode_ylim[mode] = (0.0, float(np.max(power_array)))

    line_segments = LineCollection([], linewidths=1.5, linestyles='--')
    ax1.add_collection(line_segments)
    scatter = ax1.scatter([], [], color='black', marker='x', s=60, zorder=5)
    mode_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, fontsize=14, fontweight='bold', va='top')
    # top-right info box (time and power)
    info_text = ax1.text(0.98, 0.95, '', transform=ax1.transAxes, fontsize=12, ha='right', va='top',
                            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

    # altitude trace on ax2
    alt_line_segments = LineCollection([], linewidths=1.0)
    ax2.add_collection(alt_line_segments)
    alt_scatter = ax2.scatter([], [], color='black', marker='x', s=60, zorder=5)

    ax1.set_xlim(time_array.min(), 1.01 * time_array.max())
    ax1.set_ylim(0, np.max(power_array) * 1.1)
    if alt_array.size:
        ax2.set_ylim(np.min(alt_array), np.max(alt_array)*1.05)
    else:
        ax2.set_ylim(0, 1)

    # mode_slowdown controls how many times a subsampled second-frame is repeated
    # to make certain phases appear slower in the saved GIF.
    if mode_fps is None:
        mode_slowdown = {
            'take-off': 200,
            'transition_up': 150,
            'cruise_low': 50,
            'climb': 10,
            'cruise_high': 1,
            'descent': 10,
            'transition_down': 10,
            'landing': 50
        }
    else:
        # if caller provided a dict, interpret as slowdown multipliers
        mode_slowdown = mode_fps

    def init():
        line_segments.set_segments([])
        scatter.set_offsets(np.empty((0, 2)))
        alt_scatter.set_offsets(np.empty((0, 2)))
        alt_line_segments.set_segments([])
        mode_text.set_text('')
        info_text.set_text('')
        return line_segments, scatter, mode_text, info_text, alt_line_segments, alt_scatter

    anim = None

    def update(frame):
        nonlocal anim
        # map animation frame to actual time index
        if frame < 0:
            frame = 0
        frame_idx = frame_indices[min(frame, len(frame_indices) - 1)]
        # x/y up to current subsampled point
        sel_indices = frame_indices[: frame + 1]
        x = time_array[sel_indices]
        y = power_array[sel_indices]
        current_mode = mode_list[frame_idx]
        color = mode_colors.get(current_mode, 'black')

        if len(x) > 1:
            segments = np.stack([
                np.column_stack((x[:-1], y[:-1])),
                np.column_stack((x[1:], y[1:]))
            ], axis=1)
            segment_colors = [mode_colors.get(mode_list[i], 'black') for i in sel_indices[1:]]
            line_segments.set_segments(segments)
            line_segments.set_color(segment_colors)
        else:
            line_segments.set_segments([])
        # altitude segments (color by mode)
        if len(x) > 1 and alt_array.size:
            alt_segments = np.stack([
                np.column_stack((x[:-1], alt_array[sel_indices[:-1]])),
                np.column_stack((x[1:], alt_array[sel_indices[1:]]))
            ], axis=1)
            alt_segment_colors = [mode_colors.get(mode_list[i], 'black') for i in sel_indices[1:]]
            alt_line_segments.set_segments(alt_segments)
            alt_line_segments.set_color(alt_segment_colors)
            
            # update mode text and info box
        mode_text.set_text(f'Mode: {current_mode}')
        mode_text.set_color(color)
        cur_t = time_array[frame_idx]
        cur_p = power_array[frame_idx]
        cur_x = xpos_array[frame_idx]
        info_text.set_text(f'Time: {cur_t/60:.2f} min\n Power: {cur_p:.2f} kW')
        # update cross marker at current point
        try:
            scatter.set_offsets(np.column_stack(([cur_t], [cur_p])))
        except Exception:
            scatter.set_offsets(np.array([[cur_t, cur_p]]))
        # update altitude marker
        if alt_array.size:
            try:
                alt_scatter.set_offsets(np.column_stack(([cur_t], [alt_array[sel_indices[-1]]])))
            except Exception:
                alt_scatter.set_offsets(np.array([[cur_t, alt_array[sel_indices[-1]]]]))

        return line_segments, scatter, mode_text, info_text, alt_line_segments, alt_scatter

    # Expand frame indices by repeating entries according to mode_slowdown
    expanded_indices = []
    for idx in frame_indices:
        mode = mode_list[idx]
        mult = int(mode_slowdown.get(mode, 1))
        for _ in range(max(1, mult)):
            expanded_indices.append(idx)

    # precompute mapping from original frame index to its position in frame_indices
    orig_to_pos = {val: i for i, val in enumerate(frame_indices)}

    def update_expanded(frame):
        # helper: map expanded frame to original index and then call update logic
        orig_idx = expanded_indices[min(frame, len(expanded_indices) - 1)]
        orig_pos = orig_to_pos[orig_idx]
        # return values expected by animation (line_segments, mode_text, info_text)
        sel_indices = frame_indices[: orig_pos + 1]
        x = time_array[sel_indices]
        y = power_array[sel_indices]
        current_mode = mode_list[orig_idx]
        color = mode_colors.get(current_mode, 'black')

        if len(x) > 1:
            segments = np.stack([
                np.column_stack((x[:-1], y[:-1])),
                np.column_stack((x[1:], y[1:]))
            ], axis=1)
            segment_colors = [mode_colors.get(mode_list[i], 'black') for i in sel_indices[1:]]
            line_segments.set_segments(segments)
            line_segments.set_color(segment_colors)
        else:
            line_segments.set_segments([])
        # altitude segments
        if len(x) > 1 and alt_array.size:
            alt_segments = np.stack([
                np.column_stack((x[:-1], alt_array[sel_indices[:-1]])),
                np.column_stack((x[1:], alt_array[sel_indices[1:]]))
            ], axis=1)
            alt_segment_colors = [mode_colors.get(mode_list[i], 'black') for i in sel_indices[1:]]
            alt_line_segments.set_segments(alt_segments)
            alt_line_segments.set_color(alt_segment_colors)
        else:
            alt_line_segments.set_segments([])

        mode_text.set_text(f'Mode: {current_mode}')
        mode_text.set_color(color)
        cur_t = time_array[orig_idx]
        cur_p = power_array[orig_idx]
        cur_b = bpct_array[orig_idx] if bpct is not None else 0.0
        cur_x = xpos_array[orig_idx]
        info_text.set_text(f'Time: {cur_t/60:.2f}min\nDistance: {cur_x/1000:.2f}km\nPower: {cur_p:.2f} kW\nBattery: {cur_b:.1f}%')
        # update cross marker at current point
        try:
            scatter.set_offsets(np.column_stack(([cur_t], [cur_p])))
        except Exception:
            scatter.set_offsets(np.array([[cur_t, cur_p]]))
        # update altitude marker
        if alt_array.size:
            try:
                alt_scatter.set_offsets(np.column_stack(([cur_t], [alt_array[sel_indices[-1]]])))
            except Exception:
                alt_scatter.set_offsets(np.array([[cur_t, alt_array[sel_indices[-1]]]]))

        return line_segments, scatter, mode_text, info_text, alt_line_segments, alt_scatter

    frames = len(expanded_indices)
    anim = animation.FuncAnimation(fig, update_expanded, frames=frames, init_func=init, blit=True, interval=1000 / fps,repeat=False)
    writer = animation.PillowWriter(fps=fps)
    plt.show()
    plt.close()
    if save:
        print("Saving animation...")
        anim.save(output_path, writer=writer)
        print(f'Animation saved to: {output_path}')