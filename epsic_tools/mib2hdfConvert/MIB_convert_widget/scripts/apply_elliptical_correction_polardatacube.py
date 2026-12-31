import os
import re
import sys
import glob
import json
import datetime
import h5py
import hyperspy.api as hs
import matplotlib.pyplot as plt
import numpy as np

import py4DSTEM
from py4DSTEM import DataCube, show
from py4DSTEM.preprocess.preprocess import filter_hot_pixels, datacube_diffraction_shift
from py4DSTEM.process.calibration import fit_ellipse_amorphous_ring
from py4DSTEM.process.calibration.origin import get_probe_size, get_origin, fit_origin
from py4DSTEM.process.utils.elliptical_coords import cartesian_to_polarelliptical_transform
from py4DSTEM.visualize import show, add_scalebar, add_ellipses, add_circles
from py4DSTEM.process.polar.polar_datacube import PolarDatacube
from scipy.signal import find_peaks
from scipy.ndimage import rotate, maximum_filter1d, gaussian_filter1d, uniform_filter
from skimage.transform import SimilarityTransform, AffineTransform, warp
from emdfile import tqdmnd


# Version of this transformation; it is written into every output file.
#   1: output files without a record (made before December 2026). The centred patterns were
#      written back into the whole-number (uint8) array, which deleted most isolated single
#      counts, and the profiles were multiplied by q/q_max (the variance by its square).
#   2: the patterns stay whole numbers until the polar transform, the corrected 4D data are
#      saved as float32, and the profiles carry no q factor unless 'qscale' is set. The fast
#      search for the direct beam (fast_origin = True) returned the corner of its window where
#      the beam was weak, which moved the fitted centres by 0.1-0.8 pixels in most scans and by
#      up to 4 pixels where the window did not cover the beam.
#   3: this script. As 2, with the fast search and the fit of the centres corrected.
TRANSFORMATION_VERSION = 3

# Centring check (see check_centring). A probe position is off-centre when the strongest
# beam-sized patch within the tolerance of the fitted centre holds less than this share of the
# strongest patch of the whole pattern. On films with strong Bragg disks, 0.2-0.5 % of the
# positions fall below 0.25; in a scan whose centring failed, more than 99 %.
CENTRE_MIN_BEAM_SHARE = 0.25
# The tolerance in pixels; for a beam wider than this, the beam radius is used instead
CENTRE_MIN_TOLERANCE = 3.0
# A scan is flagged when more than this share of its probe positions are off-centre
CENTRE_MAX_OFF_SHARE = 0.05

info_path = sys.argv[1]
index = int(sys.argv[2])
info = {}
with open(info_path, 'r') as f:
    for line in f:
        tmp = line.split(" ")
        if tmp[0] == 'data_labels':
            info[tmp[0]] = line.split(" = ")[1].split('\n')[:-1]
            print(tmp[0], line.split(" = ")[1].split('\n')[:-1])
        else:
            info[tmp[0]] = tmp[-1].split("\n")[0]
            print(tmp[0], tmp[-1].split("\n")[0])

# Assignment of global variables
# dataset name
DATA_LABEL = eval(info['data_labels'][0])[index]
basedir = info['basedir']
YEAR = info['YEAR']
VISIT = info['VISIT']
sub = info['sub']
also_rpl = eval(info['also_rpl'])

cal_timestamp = DATA_LABEL.split('/')[-1]
base_path = f'{basedir}/{YEAR}/{VISIT}/processing/Merlin'
meta_path = f'{base_path}/{DATA_LABEL}/{cal_timestamp}.hdf'
data_path = f'{base_path}/{DATA_LABEL}/{cal_timestamp}_data.hdf5'
print("data_path:"+data_path)
save_dir = f'{base_path}/{DATA_LABEL}'

with h5py.File(meta_path,'r') as f:
    print("----------------------------------------------------------")
    print(f['metadata']["step_size(m)"])
    print(f['metadata']["step_size(m)"][()])
    R_SCALE = f['metadata']["step_size(m)"][()]
    nominal_CL = f['metadata']['nominal_camera_length(m)'][()]
    print("----------------------------------------------------------")

json_calibration_files = glob.glob(info['au_calib_dir'] + '/**/*.json', recursive = True)


def optional_setting(name, default):
    """Settings added in version 2. A transformation_info.txt written without them still works."""
    value = info.get(name, default)
    if value in ('', '='):
        return default
    return value


def time_stamp(path):
    """Acquisition time from a 'YYYYMMDD_HHMMSS' stamp in a file name, or None."""
    found = re.search(r'(\d{8}_\d{6})', os.path.basename(path))
    if found is None:
        return None
    return datetime.datetime.strptime(found.group(1), '%Y%m%d_%H%M%S')


def choose_calibration(json_files, nominal_CL, scan_stamp, wanted=''):
    """
    Choose the Au cross-grating calibration of this scan.

    If a file is named in the settings ('au_calib_file'), it is used. Otherwise the
    calibrations with the scan's camera length are collected (copies in '.ipynb_checkpoints'
    are ignored); if there are several, the one nearest in time to the scan is used.
    Returns (file path, calibration dictionary, the rule that chose it).
    """
    if wanted != '':
        with open(wanted, 'r') as fp:
            this_dict = json.load(fp)
        if not np.isclose(this_dict['nominal_camera_length(m)'], nominal_CL, rtol=1e-3):
            raise ValueError(f"{wanted} was measured at a camera length of "
                             f"{this_dict['nominal_camera_length(m)']} m, but the scan at {nominal_CL} m")
        return wanted, this_dict, 'named in the settings'

    candidates = []
    for this_cal_file in sorted(json_files):
        if '.ipynb_checkpoints' in this_cal_file or this_cal_file.endswith('_azimuthal_info.json'):
            continue
        try:
            with open(this_cal_file, 'r') as fp:
                this_dict = json.load(fp)
            this_CL = this_dict['nominal_camera_length(m)']
            this_dict['reciprocal_space_pix(1/A)'], this_dict['p_ellipse']
        except (ValueError, KeyError, TypeError):
            continue
        print(this_cal_file)
        print(this_dict)
        if np.isclose(this_CL, nominal_CL, rtol=1e-3):
            candidates.append((this_cal_file, this_dict))

    if len(candidates) == 0:
        raise ValueError(f"No Au calibration with a camera length of {nominal_CL} m was found")
    if len(candidates) == 1:
        return candidates[0][0], candidates[0][1], 'the only calibration at this camera length'

    t_scan = time_stamp(scan_stamp)
    t_cal = [time_stamp(c[0]) for c in candidates]
    if t_scan is None or any(t is None for t in t_cal):
        chosen = candidates[-1]
        rule = f'last in name order of {len(candidates)} at this camera length (no time stamps)'
    else:
        gaps = [abs((t - t_scan).total_seconds()) for t in t_cal]
        chosen = candidates[int(np.argmin(gaps))]
        rule = f'nearest in time of {len(candidates)} at this camera length'
    return chosen[0], chosen[1], rule


CAL_FILE, cal_dict, CAL_RULE = choose_calibration(json_calibration_files, nominal_CL, cal_timestamp,
                                                  wanted=optional_setting('au_calib_file', ''))
Q_SCALE = cal_dict['reciprocal_space_pix(1/A)']
PARAMS = cal_dict['p_ellipse']
print(f"calibration used: {CAL_FILE} ({CAL_RULE})")

R_Q_ROTATION = eval(info['R_Q_ROTATION'])
also_rpl = eval(info['also_rpl'])
mask_path = info['mask_path']
fast_origin = eval(info['fast_origin'])

# Power of q by which the polar data are multiplied before the mean and the variance are taken
# (the 'qscale' of py4DSTEM's PolarDatacube). None: plain azimuthal mean and variance.
QSCALE = optional_setting('qscale', 'None')
QSCALE = None if QSCALE in ('None', 'none', '0', '0.0') else float(QSCALE)
# Leave the detector lines that never count, and their wider neighbours, out of the profiles
MASK_DEAD_LINES = eval(optional_setting('mask_dead_lines', 'True'))
print(type(R_SCALE), R_SCALE)
print(type(Q_SCALE), Q_SCALE)
print(type(PARAMS), PARAMS)
print(type(R_Q_ROTATION), R_Q_ROTATION)
print(type(DATA_LABEL), DATA_LABEL)
print(type(basedir), basedir)
print(type(YEAR), YEAR)
print(type(VISIT), VISIT)
print(type(also_rpl), also_rpl)
print(type(mask_path), mask_path)
print(type(fast_origin), fast_origin)
print(type(QSCALE), QSCALE)
print(type(MASK_DEAD_LINES), MASK_DEAD_LINES)

def fast_find_origin(datacube, dp, pad=None):
    # The window takes its size from the maximum pattern (dp), which includes the movement of the
    # beam, and its place from the mean pattern: in the maximum pattern, Bragg disks far out are as
    # bright as the beam and can pull the starting point more than 10 pixels away from it.
    (qrad_init, __, __) = get_probe_size(dp.data)
    (__, qx0_init, qy0_init) = get_probe_size(datacube.data.mean(axis=(0, 1)))
    if pad is None:
        window = int(2*qrad_init)
    else:
        window = qrad_init + int(pad)
    (qx0r, qy0r) = int(qx0_init//1), int(qy0_init//1)
    (x_lower, x_upper) =  qx0r - window, qx0r + window
    (y_lower, y_upper) =  qy0r - window, qy0r + window
    # get_origin smooths every pattern and starts from its highest point. The smoothed values keep
    # the data type, so in whole-number patterns a weak beam is rounded down to 0 everywhere and
    # the corner of the window is returned: hand over decimal numbers.
    d_cent = DataCube(datacube.data[:,:,x_lower:x_upper,y_lower:y_upper].astype(np.float32))
    (qx0, qy0, __) = get_origin(d_cent)
    qx0 += x_lower
    qy0 += y_lower
    qx0[np.where(np.isnan(qx0))] = qx0_init
    qy0[np.where(np.isnan(qy0))] = qy0_init
    return qx0, qy0


def apply_affine(data, p_ellipse, r_q, centre_in=None, centre_out=None):
    """
    Correct the elliptical distortion (and rotate by r_q) about centre_in = (x, y), the centre
    of this pattern, and place that centre at centre_out. Centring and correction are then one
    interpolation. Without the two centres the pattern is corrected about the whole-pixel
    centre of the ellipse fit and stays where it is.
    """
    (x0, y0, a, b, theta) = p_ellipse
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
    
    scaling = np.array([[1, 0],
                        [0, b/a]])
    
    if centre_in is None:
        centre_in = (int(x0), int(y0))
    if centre_out is None:
        centre_out = centre_in

    r_q_rot = np.array([[np.cos(r_q), -np.sin(r_q)],
                        [np.sin(r_q), np.cos(r_q)]])
    distortion = np.dot(r_q_rot, np.dot(rotation.T,np.dot(scaling, rotation)))# np.dot(shearing, rotation)))
    
    affine = np.array([[distortion[0, 0], distortion[0, 1], 0.00],
                       [distortion[1, 0], distortion[1, 1], 0.00],
                       [0.00, 0.00, 1.00]])
    
    tf_shift = SimilarityTransform(translation=[-centre_in[1], -centre_in[0]])
    tf_shift_inv = SimilarityTransform(translation=[centre_out[1], centre_out[0]])
    
    tf_distortion = AffineTransform(matrix=affine)
    tf_correction = (tf_shift + (tf_distortion + tf_shift_inv)).inverse
    warped = warp(data, tf_correction, order=1, preserve_range=True)
    return warped


def elliptical_resample_datacube_with_RQ_rotation(datacube, p_ellipse, r_q_rotation, qscale=None, mask=None):
    """
    Azimuthal mean and variance of every pattern, and the centred, ellipse-corrected 4D data.

    The datacube is not changed. Its calibration must hold the centre of every pattern; the
    polar transform reads each pattern about its own centre, so the measured counts are not
    interpolated before the transform, and a detector mask stays in place.
    mask : boolean array of the detector, False where a pixel is left out of the profiles.
    """
    
    datacube.calibration.set_p_ellipse(p_ellipse)
    
    polardata = PolarDatacube(datacube,
                                qmin = 0,
                                qmax = None,
                                qstep = 1.0,
                                n_annular = 180,
                                qscale = qscale,
                                mask = mask)
    
    mean_arr, var_arr = polardata.calculate_FEM_local(use_median=False,
                                                      plot_normalized_variance=False,
                                                      return_values=True)

    ## Centre and correct the 4D data. The result holds fractions of a count, so it is kept
    ## as float32: written back into the whole-number array, every value below 1 would become 0.
    qx0 = np.asarray(datacube.calibration.get_qx0(), dtype=float) * np.ones((datacube.R_Nx, datacube.R_Ny))
    qy0 = np.asarray(datacube.calibration.get_qy0(), dtype=float) * np.ones((datacube.R_Nx, datacube.R_Ny))
    centre_out = (float(np.mean(qx0)), float(np.mean(qy0)))
    corrected = np.empty(datacube.data.shape, dtype=np.float32)
    for rx, ry in tqdmnd(datacube.R_Nx, datacube.R_Ny):
        corrected[rx, ry] = apply_affine(datacube.data[rx, ry], p_ellipse, r_q_rotation,
                                         centre_in=(qx0[rx, ry], qy0[rx, ry]), centre_out=centre_out)
        
    return mean_arr, var_arr, corrected


def find_dead_lines(sum_dp, pad=1):
    """
    Rows and columns of the detector without a single count in the whole scan (for example the
    gap between the chips), with 'pad' lines on each side: the pixels next to a gap are wider
    and read high. Returns (boolean mask, False on these lines; the dead rows; the dead columns).
    """
    rows = np.where(sum_dp.sum(axis=1) == 0)[0]
    cols = np.where(sum_dp.sum(axis=0) == 0)[0]
    keep = np.ones(sum_dp.shape, dtype=bool)
    for r in rows:
        keep[max(r - pad, 0):r + pad + 1, :] = False
    for c in cols:
        keep[:, max(c - pad, 0):c + pad + 1] = False
    return keep, rows, cols


def check_centring(datacube, qx0_fit, qy0_fit, n_sample=7):
    """
    Check that the direct beam sits at the fitted centre of every pattern, without using the
    search window the centres came from. A beam-sized patch is summed everywhere on the
    detector; a position is off-centre when the strongest patch near the fitted centre holds
    less than CENTRE_MIN_BEAM_SHARE of the strongest patch of the whole pattern. (A strong
    Bragg disk can be brighter than the direct beam, so the brightest patch alone is no test.)
    The scan is flagged when more than CENTRE_MAX_OFF_SHARE of the positions are off-centre.
    """
    R_Nx, R_Ny = datacube.R_Nx, datacube.R_Ny
    Q_Nx, Q_Ny = datacube.data.shape[2:]
    # beam radius from single patterns (in the maximum pattern it is widened by the beam movement)
    radii = []
    for rx in np.unique(np.linspace(0, R_Nx - 1, n_sample).astype(int)):
        for ry in np.unique(np.linspace(0, R_Ny - 1, n_sample).astype(int)):
            if datacube.data[rx, ry].max() > 0:
                radii.append(get_probe_size(datacube.data[rx, ry])[0])
    beam_radius = float(np.nanmedian(radii)) if len(radii) > 0 else CENTRE_MIN_TOLERANCE
    if not np.isfinite(beam_radius):
        beam_radius = CENTRE_MIN_TOLERANCE
    size = 2 * int(np.ceil(beam_radius)) + 1
    tolerance = max(beam_radius, CENTRE_MIN_TOLERANCE)
    tol = int(np.ceil(tolerance))
    half = size // 2 + 1
    beam_share = np.zeros((R_Nx, R_Ny))
    distance = np.full((R_Nx, R_Ny), np.nan)
    for rx, ry in tqdmnd(R_Nx, R_Ny, desc='Checking centres', unit=' images'):
        dp = datacube.data[rx, ry].astype(np.float32)
        patch = uniform_filter(dp, size=size, mode='constant')
        brightest = patch.max()
        cx, cy = int(round(qx0_fit[rx, ry])), int(round(qy0_fit[rx, ry]))
        if brightest <= 0 or cx - tol < 0 or cy - tol < 0 or cx + tol >= Q_Nx or cy + tol >= Q_Ny:
            continue
        near = patch[cx - tol:cx + tol + 1, cy - tol:cy + tol + 1]
        beam_share[rx, ry] = near.max() / brightest
        # distance of the beam (centre of mass around the strongest nearby patch) from the fitted centre
        bx, by = np.unravel_index(np.argmax(near), near.shape)
        bx, by = bx + cx - tol, by + cy - tol
        x_lo, y_lo = max(bx - half, 0), max(by - half, 0)
        window = dp[x_lo:bx + half + 1, y_lo:by + half + 1]
        if window.sum() > 0:
            wx, wy = np.meshgrid(np.arange(window.shape[0]), np.arange(window.shape[1]), indexing='ij')
            distance[rx, ry] = np.hypot(x_lo + (window * wx).sum() / window.sum() - qx0_fit[rx, ry],
                                        y_lo + (window * wy).sum() / window.sum() - qy0_fit[rx, ry])
    off = beam_share < CENTRE_MIN_BEAM_SHARE
    off_share = float(np.mean(off))
    on = np.logical_and(~off, np.isfinite(distance))
    return {'beam_radius_px': beam_radius,
            'tolerance_px': float(tolerance),
            'min_beam_share': CENTRE_MIN_BEAM_SHARE,
            'off_centre_share': off_share,
            'allowed_off_centre_share': CENTRE_MAX_OFF_SHARE,
            'median_beam_share': float(np.median(beam_share)),
            'median_distance_px': float(np.median(distance[on])) if on.any() else 'not measured',
            'centring_ok': bool(off_share <= CENTRE_MAX_OFF_SHARE)}

def build_hs_3d(array, r_scale, q_scale, name, **kwargs):
    hs_3d = hs.signals.Signal1D(array, **kwargs)
    for i in range(2):
        hs_3d.axes_manager[i].scale = r_scale*1e9
        hs_3d.axes_manager[i].units = 'nm'
        hs_3d.axes_manager[i].name = 'Navigation'
    hs_3d.axes_manager[2].scale = q_scale
    hs_3d.axes_manager[2].units = '1/Å'
    hs_3d.axes_manager[2].name = name
    return hs_3d


                   
if mask_path != '':
    try:
        with h5py.File(info["mask_path"],'r') as f:
            mask = f['data']['mask'][()]
        mask = np.bool_(mask)
        mask = np.invert(mask)
        mask = mask.astype(np.uint8)

    except:
        with h5py.File(info["mask_path"],'r') as f:
            mask = f['root']['np.array']['data'][()]
        mask = np.bool_(mask)
        mask = np.invert(mask)
        mask = mask.astype(np.uint8)
    
    print(type(mask))
    print(mask.dtype)

## Load data using Hyperspy
data_hs = hs.load(data_path, reader='hspy', lazy=False)

if mask_path != '':
    ## Move to py4DSTEM DataCube (note: not a deepcopy)
    data = DataCube(np.multiply(data_hs.data, mask).astype(data_hs.data.dtype))
    # the masked pixels are also left out of the profiles (zeros would count as measured)
    polar_mask = mask.astype(bool)
    
else:
    ## Move to py4DSTEM DataCube (note: not a deepcopy)
    data = DataCube(data_hs.data)
    ## Filter hot pixels in-place
    filter_hot_pixels(data, thresh=0.1)
    polar_mask = None

dead_rows, dead_cols = np.array([], dtype=int), np.array([], dtype=int)
if MASK_DEAD_LINES:
    dead_mask, dead_rows, dead_cols = find_dead_lines(data.data.sum(axis=(0, 1), dtype=np.float64))
    print('detector rows without counts: ', dead_rows)
    print('detector columns without counts: ', dead_cols)
    if len(dead_rows) + len(dead_cols) > 0:
        polar_mask = dead_mask if polar_mask is None else np.logical_and(polar_mask, dead_mask)
COUNTS_RAW = float(data.data.sum(dtype=np.float64))

    
##Get initial raw mean diffraction pattern
data.get_virtual_diffraction(method='max',
                             name='dp_max_raw',
                             shift_center=False)

fig, ax = plt.subplots(1, 1, figsize=(5, 5))
ax.imshow(np.sqrt(data.tree('dp_max_raw').data), cmap='gray')
ax.axis('off')
fig.tight_layout()
fig.savefig(f'{save_dir}{os.sep}{cal_timestamp}_original_max_dp.png')

data.get_virtual_diffraction(method='mean',
                             name='dp_mean_raw',
                             shift_center=False)

fig, ax = plt.subplots(1, 1, figsize=(5, 5))
ax.imshow(np.sqrt(data.tree('dp_mean_raw').data), cmap='gray')
ax.axis('off')
fig.tight_layout()
fig.savefig(f'{save_dir}{os.sep}{cal_timestamp}_original_mean_dp.png')


if fast_origin:
    ## Get origin shifts
    (qx0, qy0) = fast_find_origin(data, dp=data.tree('dp_max_raw').data)

    ## Fit origin shifts; positions where the beam was not found (far from the plane) are left out
    (qx0_fit, qy0_fit, qx0_res, qy0_res) = fit_origin((qx0, qy0), robust=True)
else:
    pad = None
    (qrad_init, qx0_init, qy0_init) = get_probe_size(data.tree('dp_max_raw').data)
    print('the radius of the probe: ', qrad_init)
    print('initial qx0 and qy0: (%f, %f)'%(qx0_init,
                                           qy0_init))
    if pad is None:
        window = int(2*qrad_init)
    else:
        window = qrad_init + int(pad)
    print("the window size: ", window)
    (qx0r, qy0r) = int(qx0_init//1), int(qy0_init//1)
    (x_lower, x_upper) =  int(qx0r - window), int(qx0r + window)
    (y_lower, y_upper) =  int(qy0r - window), int(qy0r + window)
    d_cent = DataCube(data.data[:,:,x_lower:x_upper,y_lower:y_upper])
    print(d_cent)

    probe_semiangle = 4

    syn_probe_width='3'
    syn_probe_rad = int(probe_semiangle)
    syn_probe_width = float(syn_probe_width)

    syn_probe = py4DSTEM.braggvectors.probe.Probe.generate_synthetic_probe(syn_probe_rad, 
                                                                           syn_probe_width, 
                                                                           (d_cent.data.shape[-1], 
                                                                            d_cent.data.shape[-1]))


    syn_probe_kernel = syn_probe.get_kernel(
        mode = 'sigmoid',
        radii = (probe_semiangle * 1, probe_semiangle * 3.0),
        bilinear=True,
    )

    detect_params = {
        'corrPower': 1.0,
        'sigma': 0,
        'edgeBoundary': 2,
        'minRelativeIntensity': 0,
        'minAbsoluteIntensity': 0.25,
        'minPeakSpacing': 2,
        'subpixel' : 'poly',
        'upsample_factor': 2,
        'maxNumPeaks': 1000,
    }

    bragg_peaks = d_cent.find_Bragg_disks(
        template = syn_probe_kernel,
        **detect_params,
    )
    
    
    # Measure the origin (the guess is given in the coordinates of the cropped window)
    center_guess = (qx0_init - x_lower, qy0_init - y_lower)
    # radial_range = (8,200)
    qx0_meas,qy0_meas,mask_meas = bragg_peaks.measure_origin(
        center_guess=center_guess,
        score_method='intensity',
        # findcenter='max',
    )
    
    
    # Fit a plane to the origins
    qx0_fit, qy0_fit, qx0_res, qy0_res = bragg_peaks.fit_origin(
        robust= True,
        robust_thresh= 1.2,
    )
    
    qx0_fit += x_lower
    qy0_fit += y_lower
    qx0_fit[np.where(np.isnan(qx0_fit))] = qx0_init
    qy0_fit[np.where(np.isnan(qy0_fit))] = qy0_init


qx0_fit = np.asarray(qx0_fit, dtype=float)
qy0_fit = np.asarray(qy0_fit, dtype=float)

## Embed calibrations: every pattern keeps its own centre. The patterns themselves are not
## shifted here; the polar transform and the correction of the 4D data use these centres.
data.calibration.set_origin((qx0_fit, qy0_fit))

## Check the centring
centring = check_centring(data, qx0_fit, qy0_fit)
centring['residual_rms_px'] = float(np.sqrt(np.nanmean(np.asarray(qx0_res)**2 + np.asarray(qy0_res)**2)))
print('centring check: ', centring)
if not centring['centring_ok']:
    print("WARNING: the centring of this scan failed: the direct beam is not at the fitted centre "
          "at %.1f %% of the probe positions. The output files are flagged."%(100*centring['off_centre_share']))

azi_mean, azi_var, data_hs.data = elliptical_resample_datacube_with_RQ_rotation(data, PARAMS, np.radians(R_Q_ROTATION),
                                                                                qscale=QSCALE, mask=polar_mask)

## Record of how these files were made; saved next to them and inside the profile files
COUNTS_CORRECTED = float(data_hs.data.sum(dtype=np.float64))
record = {'transformation_version': TRANSFORMATION_VERSION,
          'py4DSTEM_version': py4DSTEM.__version__,
          'calibration_file': CAL_FILE,
          'calibration_rule': CAL_RULE,
          'reciprocal_space_pix(1/A)': float(Q_SCALE),
          'p_ellipse': [float(p) for p in PARAMS],
          'R_Q_rotation(deg)': float(R_Q_ROTATION),
          'qscale_power': 'None' if QSCALE is None else float(QSCALE),
          'n_annular': 180,
          'mask_file': mask_path,
          'mask_dead_lines': bool(MASK_DEAD_LINES),
          'dead_rows': [int(r) for r in dead_rows],
          'dead_columns': [int(c) for c in dead_cols],
          'masked_pixels': 0 if polar_mask is None else int(np.sum(~polar_mask)),
          'origin_method': 'fast' if fast_origin else 'bragg',
          'origin_mean_px': [float(np.mean(qx0_fit)), float(np.mean(qy0_fit))],
          'origin_range_px': [float(np.ptp(qx0_fit)), float(np.ptp(qy0_fit))],
          'centring': centring,
          'corrected_4D_dtype': str(data_hs.data.dtype),
          # the correction changes the area of a pattern by b/a, so this share of the counts is expected
          'counts_kept_4D': COUNTS_CORRECTED / COUNTS_RAW if COUNTS_RAW > 0 else 0.0,
          'counts_kept_4D_expected': float(PARAMS[3] / PARAMS[2])}
print('record: ', record)
if abs(record['counts_kept_4D'] / record['counts_kept_4D_expected'] - 1) > 0.02:
    print("WARNING: the corrected 4D data hold %.3f of the measured counts, %.3f was expected"
          %(record['counts_kept_4D'], record['counts_kept_4D_expected']))
with open(f'{save_dir}{os.sep}{cal_timestamp}_azimuthal_info.json', 'w') as fp:
    json.dump(record, fp, indent=1)

mean_sig = build_hs_3d(azi_mean, R_SCALE, Q_SCALE, 'Azimuthal Mean')
# max_sig = build_hs_3d(azi_max, R_SCALE, Q_SCALE, 'Azimuthal Maximum')
var_sig = build_hs_3d(azi_var, R_SCALE, Q_SCALE, 'Azimuthal Variance')
mean_sig.metadata.set_item('Azimuthal_transformation', record)
var_sig.metadata.set_item('Azimuthal_transformation', record)

## Save signals in HSPY and RPL
mean_sig.save(f'{save_dir}{os.sep}{cal_timestamp}_azimuthal_mean', overwrite=True, extension='hspy')
if also_rpl:
    mean_sig.save(f'{save_dir}{os.sep}{cal_timestamp}_azimuthal_mean', overwrite=True, extension='rpl')

var_sig.save(f'{save_dir}{os.sep}{cal_timestamp}_azimuthal_var', overwrite=True, extension='hspy')
if also_rpl:
    var_sig.save(f'{save_dir}{os.sep}{cal_timestamp}_azimuthal_var', overwrite=True, extension='rpl')

## Save elliptically corrected 4D data
# data_hs was modified by the datacube processing so does not need copying
for i in range(2):
    data_hs.axes_manager[i].scale = R_SCALE*1e9
    data_hs.axes_manager[i].units = 'nm'
    data_hs.axes_manager[i].name = 'Real Space Distance'
    data_hs.axes_manager[i+2].scale = Q_SCALE
    data_hs.axes_manager[i+2].units = '1/Å'
    data_hs.axes_manager[i+2].name = 'Reciprocal Space Distance'

    
max_dp = data_hs.max(axis=(0, 1))
fig, ax = plt.subplots(1, 1, figsize=(5, 5))
ax.imshow(np.sqrt(max_dp.data.clip(min=0.0)), cmap='gray')
ax.axis('off')
fig.tight_layout()
fig.savefig(f'{save_dir}{os.sep}{cal_timestamp}_azimuthal_data_centre.png')

mean_dp = data_hs.mean(axis=(0, 1))
fig, ax = plt.subplots(1, 1, figsize=(5, 5))
ax.imshow(np.sqrt(mean_dp.data.clip(min=0.0)), cmap='gray')
ax.axis('off')
fig.tight_layout()
fig.savefig(f'{save_dir}{os.sep}{cal_timestamp}_azimuthal_data_centre_mean.png')

data_hs.save(f'{save_dir}{os.sep}{cal_timestamp}_corrected_scaled', overwrite=True, extension='hspy')