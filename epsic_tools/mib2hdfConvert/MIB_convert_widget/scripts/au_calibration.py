"""Pixel size and elliptical distortion from a gold cross-grating scan.

All patterns are added up, and one model is fitted to the sum: the gold rings at their known
positions on a smooth background, seen through an unknown pixel size, ellipse and center.

In a notebook:   au_calibration.ipynb
On the cluster:  bash submit_au_calibration.sh <gold folder>
In a terminal:   python au_calibration.py <gold folder> [--save-folder FOLDER] [--overwrite]

Every scan gets a review figure with all steps: <scan>_CL_<..>cm_check.png next to its calibration file, or
<scan>_CL_<..>cm_refused.png and no calibration file if the scan does not look like gold.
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
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter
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


def starting_pixel_size(image, center, steps):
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
    scores = np.array([score(s) for s in sizes])
    best = np.argmax(scores)
    steps.update(sizes=sizes, scores=scores, first_size=sizes[best])
    if best in (0, len(sizes) - 1):
        raise ValueError('The gold rings were not found; at least 111 and 200 must lie on the detector')
    return sizes[best]


def model(p, x, y, counts, n, q_range):
    """Best pattern, weights, ring contrast and background for one set of (pixel size, ratio, theta, dx, dy, ring width)."""
    q = to_q(x - p[3], y - p[4], *p[:3])
    rings = Q[(Q > q_range[0]) & (Q < q_range[1])]
    parts = np.hstack([np.exp(-0.5 * ((q[:, None] - rings) / p[5])**2), q[:, None]**-np.arange(4.)])
    weight = np.sqrt(n) / counts.clip(1)           # every ring counts, not only the strongest
    strengths = np.linalg.lstsq(parts * weight[:, None], counts * weight, rcond=None)[0]
    background = rings[:, None]**-np.arange(4.) @ strengths[-4:]
    with np.errstate(divide='ignore', invalid='ignore'):
        return parts @ strengths, weight, strengths[:len(rings)] / background, parts[:, -4:] @ strengths[-4:]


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


def calibrate(image, camera_length=None, steps=None):
    """Fit the summed pattern of a gold scan; returns the values that go into the calibration file.

    A dictionary given as 'steps' is filled on the way with what the review figure needs, also if the scan is refused.
    """
    steps = {} if steps is None else steps
    around = median_filter(np.nan_to_num(image), 5)
    beam = around > around.max() / 2
    center = np.array([np.average(i[beam], weights=around[beam]) for i in np.indices(image.shape)])
    steps['center'] = center
    size = starting_pixel_size(image, center, steps)
    p = np.array([size, 1.02, 0.0, 0.0, 0.0, 0.025])
    for turn in range(3):
        x, y, counts, n = in_sectors(image, center)
        q = to_q(x, y, *p[:3])
        reach = size * min(*center, *(np.array(image.shape) - center))
        q_range = OUTER if reach > OUTER[1] else INNER
        use = (q > q_range[0]) & (q < q_range[1])
        data = x[use], y[use], counts[use], n[use]
        if turn == 0:
            steps.update(q=q[use], counts=counts[use], pixels=n[use])
        def misfit(p):
            fitted, weight = model(p, *data, q_range)[:2]
            return (fitted - data[2]) * weight
        starts = [p] if turn else [np.r_[p[:2], t, p[3:]] for t in (-0.8, 0.0, 0.8, 1.6)]
        fits = [least_squares(misfit, s, x_scale=[size, 0.01, 0.3, 1, 1, 0.01]) for s in starts]
        fit = min(fits, key=lambda f: f.cost)
        p, center = fit.x.copy(), center + fit.x[3:5]
        p[3:5] = 0
    fitted, _, contrast, background = model(fit.x, *data, q_range)      # contrast: ring height as a share of the background
    if not (0.5 < p[0] / size < 2 and 0.8 < p[1] < 1.25):
        raise ValueError('No clear gold rings: the fit did not settle on a possible pixel size and ellipse')
    height, width, match = contrast[:2].min(), abs(p[5]), gold_match(image, center, *p[:3])
    steps.update(center=center, fit=p[:3], q=to_q(data[0] - fit.x[3], data[1] - fit.x[4], *p[:3]), counts=data[2],
                 pixels=data[3], fitted=fitted, background=background,
                 rings=[k for k, q in zip(RINGS, Q) if q_range[0] < q < q_range[1]],
                 checks=f'ring height {height:.2f} (at least {MIN_CONTRAST})   |   ring width {width:.3f} 1/Å '
                        f'(at most {MAX_WIDTH})   |   match with gold {match:.2f} (at least {MIN_MATCH})')
    if not height > MIN_CONTRAST:                  # "not" also catches missing numbers
        raise ValueError(f'No clear gold rings: height {height:.2f} of the background, at least {MIN_CONTRAST} needed')
    if not width < MAX_WIDTH:
        raise ValueError(f'No clear gold rings: width {width:.3f} 1/A, at most {MAX_WIDTH} allowed')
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


def by_direction(image, center, size, ratio, theta, q):
    """The pattern unrolled: one row per 5 degrees, one column per q, without the slow background."""
    t = np.radians(np.arange(0.5, 360))[:, None]
    along, across = q / size * ratio * np.cos(t - theta), q / size * np.sin(t - theta)
    where = [center[0] + along * np.cos(theta) - across * np.sin(theta), center[1] + along * np.sin(theta) + across * np.cos(theta)]
    seen = map_coordinates(np.isfinite(image).astype(float), where, order=1) > 0.99
    counts = np.where(seen, map_coordinates(np.nan_to_num(image), where, order=1), 0)
    seen, counts = [v.reshape(72, 5, len(q)).sum(axis=1) for v in (seen, counts)]
    rows = np.log(counts / seen.clip(1) + 1)
    slow = [gaussian_filter1d(v.astype(float), 0.06 / (q[1] - q[0]), axis=1) for v in (rows * (seen > 0), seen > 0)]
    return np.where(seen > 1, rows - slow[0] / slow[1].clip(1e-6), np.nan)


def review_figure(image, steps, title):
    """All steps of one calibration on one page. For a refused scan, the steps as far as they were reached."""
    blue, orange, gray, light = '#257de0', '#f47230', '#808080', '#d0d0d0'
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.4), gridspec_kw={'hspace': 0.42, 'wspace': 0.2})
    fig.suptitle(title + '\n' + steps.get('checks', ''), fontsize=12, y=0.985)
    (pattern, guess, fit), (wavy, straight, profile) = axes
    def label(ax, name, note):
        ax.set_title(name, loc='left', fontsize=11, fontweight='bold', pad=22)
        ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=9, color='#505050', va='bottom')
    left_out = plt.get_cmap('Blues')(0.6)
    def hint(text):
        return text if 'fit' in steps else 'Drawn with the first guess, because there is no fit.'

    shown = np.log10(np.nan_to_num(image) + 1)
    pattern.imshow(shown, cmap='gray', vmin=np.percentile(shown, 5), vmax=np.percentile(shown, 99.5))
    pattern.imshow(np.where(np.isfinite(image), np.nan, 1), cmap='Blues', vmin=0, vmax=1 / 0.6, interpolation='nearest')
    if 'first_size' not in steps:                           # nothing but the pattern to show
        label(pattern, '1  Sum of all patterns', 'The next steps were not reached. Blue: left out.')
        for ax in axes.flat[1:]:
            ax.axis('off')
        return fig
    center = steps['center']
    size, ratio, theta = steps.get('fit', (steps['first_size'], 1, 0))
    reach = size * min(*center, *(np.array(image.shape) - center))
    label(pattern, '1  Sum of all patterns', hint('Good: the dashed lines lie on bright rings. Blue: left out.'))
    pattern.plot(center[1], center[0], '+', color=orange, ms=10)
    t = np.linspace(0, 2 * np.pi, 400)
    for q in Q[[0, 2, 3, 8]]:
        along, across = q / size * ratio * np.cos(t), q / size * np.sin(t)
        pattern.plot(center[1] + along * np.sin(theta) + across * np.cos(theta),
                     center[0] + along * np.cos(theta) - across * np.sin(theta), color=orange, lw=0.8, ls=(0, (4, 5)))
    pattern.set(xlim=(0, image.shape[1]), ylim=(image.shape[0], 0), xticks=[], yticks=[])

    label(guess, '2  First guess of the pixel size', 'Good: one highest point that stands out.')
    guess.plot(steps['sizes'], steps['scores'], color=blue)
    guess.axvline(steps['first_size'], color=orange, ls='--', lw=1)
    guess.set(xlabel='pixel size (1/Å)', ylabel='agreement with the gold ring series')
    guess.locator_params(axis='x', nbins=5)

    label(fit, '3  Fit of the rings ' + ', '.join(steps.get('rings', [])),
          'Good: the blue line follows the dots.' if 'fit' in steps else
          'The fit did not settle; only the measured part is shown.' if 'q' in steps else 'Not reached.')
    if 'q' in steps:
        index = np.digitize(steps['q'], np.arange(steps['q'].min(), steps['q'].max(), max(size, 0.004)))
        n = np.bincount(index, steps['pixels'])
        mean = lambda k: np.bincount(index, steps[k] * steps['pixels'])[n > 0] / n[n > 0]
        fit.plot(mean('q'), mean('counts'), 'o', color=gray, ms=4, label='measured')
        if 'fit' in steps:
            fit.plot(mean('q'), mean('fitted'), color=blue, label='fit')
            fit.plot(mean('q'), mean('background'), color=blue, ls=':', label='background of the fit')
        fit.set(xlabel='q (1/Å)', ylabel='counts per pixel, sum of the scan')
        fit.legend(frameon=False)

    q = np.arange(0.33, min(1.35, reach), 0.004)
    colors = plt.get_cmap('gray').copy()
    colors.set_bad(left_out)
    not_corrected, corrected = (size / np.sqrt(ratio), 1, 0), (size, ratio, theta)
    for ax, name, note, values in (
            (wavy, '4  Rings by direction, not corrected', 'Wavy rings: the pattern is elliptical.', not_corrected),
            (straight, '5  Rings by direction, ellipse corrected', 'Good: straight rings, on the dashed lines.', corrected)):
        label(ax, name, hint(note))
        rows = by_direction(image, center, *values, q)
        limit = np.nanpercentile(rows, 99)
        ax.imshow(rows, cmap=colors, vmin=-limit, vmax=limit, aspect='auto', extent=(q[0], q[-1], 360, 0), interpolation='nearest')
        for ring in Q[(Q > q[0]) & (Q < q[-1])]:
            ax.axvline(ring, color=orange, lw=1.1, ls=(0, (4, 5)))
        ax.set(xlabel='q (1/Å)', ylabel='direction (degrees)', yticks=range(0, 361, 90))

    label(profile, '6  Profile of all rings', hint('Good: the blue peaks lie on the gray lines (gold).'))
    x, y = np.indices(image.shape)
    ok = np.isfinite(image)
    for values, color, name in ((not_corrected, '#a0a0a0', 'not corrected'), (corrected, blue, 'ellipse corrected')):
        r = to_q(x - center[0], y - center[1], *values)[ok]
        index = (r / size).astype(int)
        n = np.bincount(index).clip(1)
        r, counts = np.bincount(index, r) / n, np.bincount(index, image[ok]) / n
        use = (r > 0.33) & (r < min(1.35, reach))
        profile.plot(r[use], counts[use], color=color, label=name)
    profile.set_yscale('log')
    profile.set_ylim(top=3 * profile.get_ylim()[1])         # room for the names of the rings
    for name, ring in zip(RINGS, Q):
        if ring < profile.get_xlim()[1]:
            profile.axvline(ring, color=light, lw=0.8, zorder=0)
            profile.text(ring, 0.985, name, transform=profile.get_xaxis_transform(), va='top', fontsize=8, rotation=90,
                         ha='left' if name in ('222', '420') else 'right')
    profile.set(xlabel='q (1/Å)', ylabel='counts per pixel, sum of the scan')
    profile.legend(frameon=False, loc='lower left')
    for ax in (guess, fit, profile):
        ax.spines[['top', 'right']].set_visible(False)
    return fig


def gold_scans(gold_folder):
    """The data files in the folder itself and in its subfolders (one per scan)."""
    return sorted(glob.glob(f'{gold_folder}/*_data.hdf5') + glob.glob(f'{gold_folder}/*/*_data.hdf5'))


def calibrate_scan(data_file, save_folder=None, overwrite=False):
    """Calibrate one scan and save the calibration file and the review figure; returns one line of text.

    Without a save folder, the files go next to the data, where the transformation script looks for them.
    A refused scan gets the figure, but no calibration file, and raises a ValueError with the reason.
    """
    scan = os.path.basename(data_file)[:-len('_data.hdf5')]
    with h5py.File(data_file[:-len('_data.hdf5')] + '.hdf', 'r') as f:
        camera_length = float(f['metadata/nominal_camera_length(m)'][()])
    saved = f'{save_folder or os.path.dirname(data_file)}/{scan}_CL_{100 * camera_length:.0f}cm'
    if os.path.exists(saved + '.json') and not overwrite:
        return f'{scan}: already calibrated, file kept ({saved}.json)'
    image, steps, problem = sum_pattern(data_file), {}, ''
    os.makedirs(os.path.dirname(saved), exist_ok=True)
    try:
        result = calibrate(image, camera_length, steps)
        size, (_, _, a, b, theta) = result['reciprocal_space_pix(1/A)'], result['p_ellipse']
        text = f'pixel size {size:.6f} 1/A, ellipse ratio {a / b:.4f}, angle {theta:.3f} rad'
        with open(saved + '.json', 'w') as f:
            json.dump(result, f, indent=1)
        if os.path.exists(saved + '_refused.png'):          # from an earlier run
            os.remove(saved + '_refused.png')
    except Exception as reason:
        problem = str(reason) if isinstance(reason, ValueError) else f'The pattern cannot be fitted ({type(reason).__name__}: {reason})'
        if os.path.exists(saved + '.json'):
            problem += f' (the calibration file from an earlier run is still there: {saved}.json)'
    figure = saved + ('_refused.png' if problem else '_check.png')
    try:
        outcome = 'REFUSED: ' + problem.split(' (')[0] if problem else text
        review_figure(image, steps, f'{scan}, {100 * camera_length:.0f} cm   |   ' + outcome.replace('1/A', '1/Å'))
        plt.savefig(figure, dpi=100, bbox_inches='tight')
    except Exception as reason:                             # a figure that fails must not hide the result
        figure = f'failed, {type(reason).__name__}: {reason}'
    if problem:
        raise ValueError(f'{problem}. Figure: {figure}')
    return f'{scan}: {text}. Figure: {figure}'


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
