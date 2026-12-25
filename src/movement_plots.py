"""Render RGB arrays and image-space plots without a GUI backend."""
import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib import colormaps, colors

from src.team_classifier import TEAM_COLORS

INK = "#e5edf5"
BG = "#101c29"


def density(d, size, bins, sigma, mask=None):
    """Smoothed observed samples per bin. The optional display mask is full size."""
    w, h = size
    counts = np.histogram2d(d.image_x, d.image_y, bins=bins, range=((0, w), (0, h)))[0].T
    if sigma > 0:
        counts = cv2.GaussianBlur(counts, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    if mask is not None:
        counts[cv2.resize(mask, tuple(bins), interpolation=cv2.INTER_NEAREST) == 0] = 0
    return counts


def _overlay(frame, title, subtitle):
    h, w = frame.shape[:2]
    height = 16 * h / w
    total = height + 1.55
    fig = Figure(figsize=(16, total), facecolor=BG, dpi=120)
    fig.text(.025, 1-.36/total, title, color=INK, size=16, weight="bold")
    fig.text(.975, 1-.34/total, "IMAGE SPACE   /   NOT METRIC", ha="right", color="#68ddc4", size=11)
    fig.text(.025, 1-.62/total, subtitle, color="#adbed0", size=11)
    ax = fig.add_axes([0, .78/total, 1, height/total])
    ax.imshow(cv2.convertScaleAbs(frame, alpha=.63), extent=(0, w, h, 0))
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    return fig, ax


def heatmap(frame, d, label, bins, sigma, mask=None):
    h, w = frame.shape[:2]
    grid = density(d, (w, h), bins, sigma, mask)
    fig, ax = _overlay(frame, label + "  /  Observation density",
                       f"{len(d):,} observations   ·   {bins[0]} × {bins[1]} bins   ·   Gaussian σ {sigma:g} bins   ·   scale per image")
    norm = colors.Normalize(0, float(grid.max()) or 1.0)
    cmap = colormaps["inferno"]
    values = cv2.resize(grid, (w, h))
    alpha = np.clip(norm(values)*12, 0, .95)
    if mask is not None:
        alpha[mask == 0] = 0
    layer = ax.imshow(values, cmap=cmap, norm=norm, alpha=alpha, extent=(0, w, h, 0))
    total = fig.get_figheight()
    bar = fig.colorbar(layer, cax=fig.add_axes([.33, .43/total, .63, .13/total]), orientation="horizontal")
    bar.ax.tick_params(colors=INK, labelsize=10)
    fig.text(.025, .36/total, "Smoothed observations per bin", color=INK, size=11)
    return fig


def trajectory(frame, d, label):
    fig, ax = _overlay(frame, label + "  /  Observed trajectories",
                       f"{d.track_id.nunique()} temporary IDs   ·   {len(d):,} observations   ·   breaks mark gaps or rejected steps")
    for _, track in d.groupby("track_id"):
        for _, run in track.groupby("run_id"):
            color = np.array(TEAM_COLORS[run.team.iloc[0]][::-1])/255
            ax.plot(run.image_x, run.image_y, color="#091424", lw=3.8)
            ax.plot(run.image_x, run.image_y, color=color, lw=2)
        for i, marker in [(0, "o"), (-1, "X")]:
            point = track.iloc[i]
            ax.scatter(point.image_x, point.image_y, marker=marker, s=48, edgecolors="white",
                       color=np.array(TEAM_COLORS[point.team][::-1])/255, zorder=4)
    handles = [Line2D([], [], color=np.array(bgr[::-1])/255, lw=3, label=name)
               for name, bgr in TEAM_COLORS.items()]
    handles += [Line2D([], [], marker=m, linestyle="", color="white", label=t)
                for m, t in [("o", "First observation"), ("X", "Last observation")]]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, labelcolor=INK, fontsize=11)
    return fig


def length_plot(tracks, short_frames):
    fig = Figure(figsize=(9, 4), dpi=120, layout="constrained")
    ax = fig.subplots()
    ax.hist(tracks.observed_frames, bins="auto", color="#126c7a", edgecolor="white")
    ax.axvline(short_frames, color="#b44127", linestyle="--", label=f"Short: < {short_frames} frames")
    ax.set(title="Observation length by temporary track", xlabel="Observed frames", ylabel="Temporary IDs")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.legend()
    return fig
