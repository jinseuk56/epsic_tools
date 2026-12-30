"""Pixel size and elliptical distortion from a gold cross-grating scan.

All patterns are added up, and one model is fitted to the sum: the gold rings at their known
positions on a smooth background, seen through an unknown pixel size, ellipse and center.

In a notebook:   au_calibration.ipynb
On the cluster:  bash submit_au_calibration.sh <gold folder>
In a terminal:   python au_calibration.py <gold folder> [--save-folder FOLDER] [--overwrite]
"""
import argparse
import glob
import json
import os
import sys
import h5py
try:
    import hdf5plugin                              # reads the compressed data
except ImportError:
    pass                                           # not needed where HDF5 finds the plugin by itself
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares

GOLD = 4.0782                                      # lattice constant of gold (Angstrom)
RINGS = {'111': 3, '200': 4, '220': 8, '311': 11, '222': 12, '400': 16, '331': 19, '420': 20, '422': 24}
STRENGTH = [1, 0.5, 0.35, 0.4, 0.12, 0.05, 0.15, 0.13, 0.1]      # rough; used to find and to recognize the ring series
Q = np.sqrt(list(RINGS.values())) / GOLD           # ring positions (1/Angstrom)
# Fitted part of the pattern (1/Angstrom): the rings 220, 311 and 222, which are clear of the direct
# beam and of the first carbon halo. If they lie outside the detector, 111 and 200 are used.
OUTER, INNER = (0.60, 0.95), (0.35, 0.60)

# A scan is refused if it does not look like gold:
MIN_CONTRAST = 0.25     # height of the rings above the background, as a share of it (gold 0.5 and more)
MAX_WIDTH = 0.045       # ring width in 1/Angstrom (gold 0.02-0.03, the halo of a carbon film 0.07 and more)
MIN_MATCH = 0.73        # correlation of the profile with the gold ring series (gold 0.8-0.93, other films up to 0.68)


def sum_pattern(data_file):
    """Sum of all patterns; dead detector lines and hot pixels become missing numbers."""
    with h5py.File(data_file, 'r') as f:
        data = f['Experiments/__unnamed__/data']
        step = data.chunks[0] if data.chunks else 8
        total = sum(data[i:i + step].sum(axis=(0, 1), dtype=float) for i in range(0, len(data), step))
    bad = (total.sum(axis=1) == 0)[:, None] | (total.sum(axis=0) == 0)
    for axis in (0, 1):                            # the lines next to a dead line read high
        bad = bad | np.roll(bad, 1, axis) | np.roll(bad, -1, axis)
    around = median_filter(total, 5)
    bad |= np.abs(total - around) > 0.5 * around + 10 * np.sqrt(around + 1)
    return np.where(bad, np.nan, total)


def to_q(x, y, pixel_size, ratio, theta):
    """Scattering vector at (x, y) from the center; ratio = long / short axis, theta = long axis."""
    along, across = x * np.cos(theta) + y * np.sin(theta), y * np.cos(theta) - x * np.sin(theta)
    return pixel_size * np.hypot(along / ratio, across)


def in_sectors(image, center, sectors=36):
    """Mean counts in one-pixel radius steps and 10-degree sectors: x, y, counts, number of pixels."""
    x, y = [i - c for i, c in zip(np.indices(image.shape), center)]
    r, t, ok = np.hypot(x, y), np.arctan2(y, x), np.isfinite(image)
    index = (np.floor((t[ok] / 2 / np.pi) % 1 * sectors) * 1000 + np.floor(r[ok])).astype(int)
    n = np.bincount(index)
    x, y, radius, counts = [np.bincount(index, v[ok])[n > 0] / n[n > 0] for v in (x, y, r, image)]
    stretch = radius / np.hypot(x, y).clip(1e-9)   # the mean position on an arc lies inside the arc
    return x * stretch, y * stretch, counts, n[n > 0]


def starting_pixel_size(image, center):
    """The pixel size whose series of gold rings fits the profile best. No first guess is needed."""
    x, y, counts, n = in_sectors(image, center, 1)
    r = np.arange(len(counts)) + 0.5
    use = (r > 12) & (r < min(*center, *(np.array(image.shape) - center)))
    ripples = lambda v: gaussian_filter1d(v, 1) - gaussian_filter1d(v, 6)
    measured, r = ripples(np.log(counts[use] + 1)), r[use]
    def score(size):
        rings = np.exp(-0.5 * ((r[:, None] - Q / size) / (1 + 0.02 * r[:, None]))**2) @ STRENGTH
        return np.corrcoef(ripples(rings), measured)[0, 1]
    sizes = np.geomspace(1.02 * Q[1] / r[-1], 0.02, 600)      # at least the 111 and 200 rings on the detector
    best = np.argmax([score(s) for s in sizes])
    if best in (0, len(sizes) - 1):
        raise ValueError('The gold rings were not found; at least 111 and 200 must lie on the detector')
    return sizes[best]


def model(p, x, y, counts, n, q_range):
    """Best rings, background and ring contrast for one set of (pixel size, ratio, theta, dx, dy, ring width)."""
    q = to_q(x - p[3], y - p[4], *p[:3])
    rings = Q[(Q > q_range[0]) & (Q < q_range[1])]
    parts = np.hstack([np.exp(-0.5 * ((q[:, None] - rings) / p[5])**2), q[:, None]**-np.arange(4.)])
    weight = np.sqrt(n) / counts.clip(1)           # every ring counts, not only the strongest
    strengths = np.linalg.lstsq(parts * weight[:, None], counts * weight, rcond=None)[0]
    background = rings[:, None]**-np.arange(4.) @ strengths[-4:]
    with np.errstate(divide='ignore', invalid='ignore'):
        return parts @ strengths, weight, strengths[:len(rings)] / background


def gold_match(image, center, size, ratio, theta):
    """Correlation of the ellipse-corrected profile with the whole gold ring series, both without their slow background."""
    x, y, counts, n = in_sectors(image, center)
    index = (to_q(x, y, size, ratio, theta) / size).astype(int)
    pixels = np.bincount(index, n)
    q = (np.arange(len(pixels)) + 0.5) * size
    reach = size * min(*center, *(np.array(image.shape) - center))
    use = (q > 0.33) & (q < min(1.1, 0.97 * reach)) & (pixels > 0)
    profile = np.bincount(index, counts * n)[use] / pixels[use]
    rings = np.exp(-0.5 * ((q[use][:, None] - Q) / 0.025)**2) @ STRENGTH
    ripples = lambda v: gaussian_filter1d(v, 0.01 / size) - gaussian_filter1d(v, 0.06 / size)
    return np.corrcoef(ripples(rings), ripples(np.log(profile + 1)))[0, 1]


def calibrate(image, camera_length=None):
    """Fit the summed pattern of a gold scan; returns the values that go into the calibration file."""
    around = median_filter(np.nan_to_num(image), 5)
    beam = around > around.max() / 2
    center = np.array([np.average(i[beam], weights=around[beam]) for i in np.indices(image.shape)])
    size = starting_pixel_size(image, center)
    p = np.array([size, 1.02, 0.0, 0.0, 0.0, 0.025])
    for turn in range(3):
        x, y, counts, n = in_sectors(image, center)
        q = to_q(x, y, *p[:3])
        reach = size * min(*center, *(np.array(image.shape) - center))
        q_range = OUTER if reach > OUTER[1] else INNER
        use = (q > q_range[0]) & (q < q_range[1])
        data = x[use], y[use], counts[use], n[use]
        def misfit(p):
            fitted, weight, _ = model(p, *data, q_range)
            return (fitted - data[2]) * weight
        starts = [p] if turn else [np.r_[p[:2], t, p[3:]] for t in (-0.8, 0.0, 0.8, 1.6)]
        fits = [least_squares(misfit, s, x_scale=[size, 0.01, 0.3, 1, 1, 0.01]) for s in starts]
        fit = min(fits, key=lambda f: f.cost)
        p, center = fit.x.copy(), center + fit.x[3:5]
        p[3:5] = 0
    contrast = model(fit.x, *data, q_range)[2]     # height of each ring above the background, as a share of it
    if not contrast[:2].min() > MIN_CONTRAST:      # "not" also catches missing numbers
        raise ValueError(f'No clear gold rings: height {contrast[:2].min():.2f} of the background, at least {MIN_CONTRAST} needed')
    if not abs(p[5]) < MAX_WIDTH:
        raise ValueError(f'No clear gold rings: width {abs(p[5]):.3f} 1/A, at most {MAX_WIDTH} allowed')
    match = gold_match(image, center, *p[:3])
    if not match > MIN_MATCH:
        raise ValueError(f'The rings are not those of gold: match {match:.2f}, at least {MIN_MATCH} needed')
    size, ratio, theta = p[:3]
    if ratio < 1:                                  # keep the long axis first
        size, ratio, theta = size / ratio, 1 / ratio, theta + np.pi / 2
    theta = (theta + np.pi / 2) % np.pi - np.pi / 2
    error = np.sqrt(np.diag(np.linalg.pinv(fit.jac.T @ fit.jac)) * 2 * fit.cost / len(fit.fun))
    short = Q[3] / size                           # radius of the 311 ring, for the ellipse in pixels
    return {'reciprocal_space_pix(1/A)': float(size),
            'p_ellipse': [float(v) for v in (*center, short * ratio, short, theta)],
            'nominal_camera_length(m)': camera_length,
            'rings_used': '220, 311, 222' if q_range == OUTER else '111, 200',
            'ring_contrast': [round(float(c), 3) for c in contrast],
            'ring_width(1/A)': float(abs(p[5])),
            'match_with_gold': round(float(match), 3),
            'pixel_size_error_percent': float(100 * error[0] / size),
            'ellipse_ratio_error': float(error[1]),
            'misfit_percent': float(100 * np.sqrt(np.average((fit.fun / np.sqrt(data[3]))**2, weights=data[3])))}


def check_figure(image, result, title=''):
    """Left: the summed pattern with the fitted rings. Right: the profile with and without the ellipse correction."""
    size, (x0, y0, a, b, theta) = result['reciprocal_space_pix(1/A)'], result['p_ellipse']
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1, 1.5]})
    shown = np.log10(np.nan_to_num(image) + 1)
    left.imshow(shown, cmap='gray', vmin=np.percentile(shown, 5), vmax=np.percentile(shown, 99.5))
    t = np.linspace(0, 2 * np.pi, 400)
    for q in Q[[0, 2, 3, 8]]:
        along, across = q / size * a / b * np.cos(t), q / size * np.sin(t)
        left.plot(y0 + along * np.sin(theta) + across * np.cos(theta), x0 + along * np.cos(theta) - across * np.sin(theta),
                  color='#f47230', lw=0.8, ls=(0, (4, 5)))
    left.set(xlim=(0, image.shape[1]), ylim=(image.shape[0], 0), title=title)
    left.axis('off')
    x, y = np.indices(image.shape)
    ok = np.isfinite(image)
    for ratio, color, label in ((1, '#a0a0a0', 'without ellipse correction'), (a / b, '#257de0', 'with ellipse correction')):
        q = to_q(x - x0, y - y0, size, ratio, theta)[ok]
        index = (q / size).astype(int)
        n = np.bincount(index).clip(1)
        q, counts = np.bincount(index, q) / n, np.bincount(index, image[ok]) / n
        use = (q > 0.33) & (q < min(1.35, size * min(x0, y0)))
        right.plot(q[use], counts[use], color=color, label=label)
    for name, q in zip(RINGS, Q):
        if q < right.get_xlim()[1]:
            right.axvline(q, color='#d0d0d0', lw=0.8, zorder=0)
            right.text(q, 1.01, name, transform=right.get_xaxis_transform(), ha='center', va='bottom', fontsize=8, rotation=90)
    right.set(yscale='log', xlabel='q (1/Å)', ylabel='counts per pixel, sum of the scan')
    right.legend(frameon=False)
    right.spines[['top', 'right']].set_visible(False)
    return fig


def gold_scans(gold_folder):
    """The data files in the folder itself and in its subfolders (one per scan)."""
    return sorted(glob.glob(f'{gold_folder}/*_data.hdf5') + glob.glob(f'{gold_folder}/*/*_data.hdf5'))


def calibrate_scan(data_file, save_folder=None, overwrite=False):
    """Calibrate one scan and save the calibration file and the check figure; returns one line of text.

    Without a save folder, the files go next to the data, where the transformation script looks for them.
    """
    scan = os.path.basename(data_file)[:-len('_data.hdf5')]
    with h5py.File(data_file[:-len('_data.hdf5')] + '.hdf', 'r') as f:
        camera_length = float(f['metadata/nominal_camera_length(m)'][()])
    saved = f'{save_folder or os.path.dirname(data_file)}/{scan}_CL_{100 * camera_length:.0f}cm'
    if os.path.exists(saved + '.json') and not overwrite:
        return f'{scan}: already calibrated, file kept ({saved}.json)'
    image = sum_pattern(data_file)
    result = calibrate(image, camera_length)
    os.makedirs(os.path.dirname(saved), exist_ok=True)
    with open(saved + '.json', 'w') as f:
        json.dump(result, f, indent=1)
    check_figure(image, result, f'{scan}, {100 * camera_length:.0f} cm')
    plt.savefig(saved + '_check.png', dpi=110, bbox_inches='tight')
    size, (_, _, a, b, theta) = result['reciprocal_space_pix(1/A)'], result['p_ellipse']
    return f'{scan}: pixel size {size:.6f} 1/A, ellipse ratio {a / b:.4f}, angle {theta:.3f} rad'


def main():
    parser = argparse.ArgumentParser(description='Calibrate every gold cross-grating scan in a folder.')
    parser.add_argument('gold_folder')
    parser.add_argument('--save-folder', help='default: next to the data of each scan')
    parser.add_argument('--overwrite', action='store_true', help='replace calibration files that already exist')
    args = parser.parse_args()
    plt.switch_backend('agg')
    scans, failed = gold_scans(args.gold_folder), 0
    print(len(scans), 'scans in', args.gold_folder, flush=True)
    for data_file in scans:
        try:
            print(calibrate_scan(data_file, args.save_folder, args.overwrite), flush=True)
        except Exception as reason:                # one bad scan must not stop the others
            failed += 1
            print(f'{os.path.basename(data_file)}: NOT CALIBRATED, {type(reason).__name__}: {reason}', flush=True)
        plt.close('all')
    if failed or not scans:
        sys.exit(f'{failed} of {len(scans)} scans were not calibrated')


if __name__ == '__main__':
    main()
