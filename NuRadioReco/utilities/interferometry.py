"""
This module contains helper functions for beam-forming. Originally for the module(s) in
modules/efieldRadioInterferometricReconstruction.py. The functions with the abbriviation
"rit" or "RIT" in their name refer to the "Radio Interferometric Technique" [1, 2].

[1]: H. Schoorlemmer, W. R. Carvalho Jr., arXiv:2006.10348
[2]: F. Schlueter, T. Huege, doi:10.1088/1748-0221/16/07/P07048
"""

import numpy as np
import sys
from scipy import signal, constants
from radiotools import helper as hp
from NuRadioReco.utilities import units
from NuRadioReco.utilities.geometryUtilities import get_time_delay_from_direction
import warnings
from numba import njit

# to convert V**2/m**2 * ns -> V**2/m**2 * s -> J/m**2 -> eV/m**2
conversion_factor_integrated_signal = 1 / units.s * \
    constants.c * constants.epsilon_0 / units.eSI


def get_signal(sum_trace, tstep=None, window_width=100 * units.ns, kind="power"):
    """
    Calculates signal quantity from beam-formed waveform

    Parameters
    ----------
    sum_trace : np.array(m,)
        beam-formed waveform with m samples

    tstep : double
        Sampling bin size

    window_width : double
        Time window size to calculate power

    kind : str
        Key-word what to do: "amplitude", "power", or "hilbert_sum"

    Returns
    -------
    signal : double
        Signal calculated according to the specified metric
    """

    # find signal peak
    hilbenv = np.abs(signal.hilbert(sum_trace))
    peak_idx = np.argmax(hilbenv)

    if kind == "amplitude":
        return hilbenv[peak_idx]

    elif kind == "power" or kind == "hilbert_sum":
        assert tstep is not None, "Pass `tstep`"
        trace_length = len(sum_trace)
        # shift peak in middle of trace
        sum_trace = np.roll(sum_trace, trace_length // 2 - peak_idx)
        peak_idx += trace_length // 2 - peak_idx

        # define signal window. If trace is to small -> pad
        idx_width = int(window_width / 2 // tstep)
        if trace_length < 2 * idx_width:
            sum_trace = np.hstack(
                [np.zeros(idx_width), sum_trace, np.zeros(idx_width)])
            peak_idx += idx_width

        sum_trace *= conversion_factor_integrated_signal * tstep

        if kind == "power":
            # return sum of squares within signal window    
            # start_idx = int(peak_idx - (35//tstep))
            # end_idx = int(start_idx + window_width // tstep)
            # return np.sum(sum_trace[start_idx:end_idx] ** 2)
            return np.sum(sum_trace[peak_idx-idx_width:peak_idx+idx_width] ** 2)

        elif kind == "hilbert_sum":
            hilbenv = np.abs(signal.hilbert(sum_trace))
            return np.sum(hilbenv[peak_idx-idx_width:peak_idx+idx_width])

    else:
        sys.exit("get_signal(), kind = '{}' not supported".format(kind))


def interfere_traces_rit(target_pos, positions, traces, times, tab, interpolation_method="fourier"):
    """
    Shifts the waveforms of observers to the source location and sums them up.

    Parameters
    ----------
    target_pos : np.array(3,)
        source/traget location

    positions : np.array(n, 3)
        observer positions

    traces : np.array(n, m)
        waveforms of n observers with m samples

    times : np.array(n, m)
        time stampes of the waveforms of each observer

    tab : radiotools.atmosphere.refractivity.RefractivityTable
        Tabulated table of the avg. refractive index between two points

    Returns
    -------
    sum_trace : np.array(n, m)
        Summed trace
    """
    tshifts = get_time_shifts_rit(target_pos, positions, tab)
    times_new = times - tshifts[:, None]
    # return interfere_traces_interpolation(traces, times_new)
    if interpolation_method == "linear":
        return interfere_traces_interpolation(traces, times_new)
    if interpolation_method == "fourier":
        return interfere_traces_fourier(traces, times_new)


def shift_traces_rit(target_pos, positions, traces, times, tab, interpolation_method="fourier"):
    """
    Returns the single time-shifted waveforms whose sum is :func:`interfere_traces_rit` with the same
    arguments (same delays, same output grid, same interpolation).

    Parameters
    ----------
    target_pos, positions, traces, times, tab, interpolation_method
        As for :func:`interfere_traces_rit`

    Returns
    -------
    shifted_traces : np.array(n, number of samples of the summed trace)
    """
    tshifts = get_time_shifts_rit(target_pos, positions, tab)
    times_new = times - tshifts[:, None]
    if interpolation_method == "linear":
        return shift_traces_interpolation(traces, times_new)
    if interpolation_method == "fourier":
        return shift_traces_fourier(traces, times_new)
    raise ValueError(f"interpolation_method '{interpolation_method}' not supported")


def get_coherence_fraction(shifted_traces, tstep, window_width=100 * units.ns):
    """
    Coherence fraction of a beam formed in the time domain, evaluated as :func:`get_signal` evaluates
    the beam::

        CF = max_t |H(S)(t)| / sum_i max_{t in W} |H(s_i)(t)|,   S = sum_i s_i

    s_i are the single shifted traces (e.g. from :func:`shift_traces_rit`), so S is the summed trace of
    :func:`interfere_traces_rit`. H is the analytic signal (``scipy.signal.hilbert``, as in
    :func:`get_signal`), |H| the Hilbert envelope; the numerator is the "amplitude" signal of S. W is the
    window of width ``window_width`` around the peak of |H(S)|, cyclic over the trace as in
    :func:`get_signal` (the whole trace if it is shorter than the window).

    0 <= CF <= 1 (H is linear). CF = 1 if all shifted traces peak at the same sample with the same
    phase, for any amplitudes. Counterpart of
    :meth:`FrequencyDomainBeamformer.get_coherence_fractions`, which uses the passband-limited signals.

    Parameters
    ----------
    shifted_traces : np.array(n, m)
        Time-shifted traces on the common grid of the summed trace

    tstep : float
        Sampling interval

    window_width : float
        Time window around the peak of the envelope of the summed trace (Default: 100 ns)

    Returns
    -------
    coherence_fraction : float
        NaN if all traces are zero
    """
    shifted_traces = np.asarray(shifted_traces, dtype=float)
    length = shifted_traces.shape[1]
    envelope = np.abs(signal.hilbert(shifted_traces.sum(axis=0)))
    peak = np.argmax(envelope)
    half_width = int(window_width / 2 // tstep)
    if 2 * half_width >= length:
        window = np.arange(length)
    else:
        window = (peak + np.arange(-half_width, half_width)) % length
    single = np.abs(signal.hilbert(shifted_traces, axis=1))[:, window]
    denominator = single.max(axis=1).sum()
    return envelope[peak] / denominator if denominator > 0 else np.nan


def interfere_traces_fourier(traces, times):
    """Sum real traces on a common grid using fractional Fourier phase shifts.

    Parameters
    ----------
    traces, times : array(n, m)
        Real fields and already propagation-shifted timestamps, in NuRadioReco
        units. All traces must have the same positive uniform sampling interval.
        Start times may differ. No filtering or amplitude normalization is applied.

    Returns
    -------
    sum_trace : array
        Sum on a grid beginning one input-record length before the earliest
        shifted timestamp, with a matching guard at the end. Padding reduces
        periodic FFT boundary effects; fractional interpolation has sinc tails.
    """
    traces, dt, integers, fractions, guard, n, frequencies = _fourier_shift_grid(traces, times)
    spectrum = np.zeros(len(frequencies), dtype=complex)
    for trace, integer, fraction in zip(traces, integers, fractions):
        padded = np.zeros(n)
        padded[guard + integer:guard + integer + len(trace)] = trace
        # Positive start offset delays the trace on the output grid.
        spectrum += np.fft.rfft(padded) * np.exp(-2j * np.pi * frequencies * fraction * dt)
    return np.fft.irfft(spectrum, n=n)


def _fourier_shift_grid(traces, times):
    """
    Checks the input of the Fourier shifting and returns the common output grid, shared by
    :func:`interfere_traces_fourier` and :func:`shift_traces_fourier`:
    (traces, dt, integer and fractional start offsets in samples, guard, number of samples, rfft frequencies).
    """
    traces, times = np.asarray(traces), np.asarray(times)
    if (traces.ndim != 2 or traces.shape != times.shape or
            traces.shape[0] == 0 or traces.shape[1] < 2 or
            not np.isrealobj(traces) or not np.all(np.isfinite(traces)) or
            not np.all(np.isfinite(times))):
        raise ValueError("Expected finite real traces and matching 2D timestamps")
    dt = times[0, 1] - times[0, 0]
    if dt <= 0 or not np.allclose(np.diff(times, axis=1), dt, rtol=1e-7, atol=1e-10 * abs(dt)):
        raise ValueError("Fourier shifting requires a common uniform positive sampling interval")
    starts = (times[:, 0] - times[:, 0].min()) / dt
    integers = np.floor(starts).astype(int)
    fractions = starts - integers
    guard = traces.shape[1]
    n = int(np.ceil(starts.max())) + traces.shape[1] + 2 * guard
    frequencies = np.fft.rfftfreq(n, dt)
    return traces, dt, integers, fractions, guard, n, frequencies


def shift_traces_fourier(traces, times):
    """
    Returns the single time-shifted traces whose sum is :func:`interfere_traces_fourier`
    (same output grid, same fractional Fourier shifts).

    Parameters
    ----------
    traces, times : array(n, m)
        As for :func:`interfere_traces_fourier`

    Returns
    -------
    shifted_traces : array(n, number of samples of the summed trace)
    """
    traces, dt, integers, fractions, guard, n, frequencies = _fourier_shift_grid(traces, times)
    shifted_traces = np.empty((len(traces), n))
    for idx, (trace, integer, fraction) in enumerate(zip(traces, integers, fractions)):
        padded = np.zeros(n)
        padded[guard + integer:guard + integer + len(trace)] = trace
        shifted_traces[idx] = np.fft.irfft(
            np.fft.rfft(padded) * np.exp(-2j * np.pi * frequencies * fraction * dt), n=n)
    return shifted_traces


def interfere_traces_plane(positions, traces, times, zenith, azimuth, n0=1.000292):
    """
    Shifts the waveforms of observers onto a plane wave.

    Parameters
    ----------
    positions : np.array(n, 3)
        Observer positions at observation height

    traces : np.array(n, m)
        waveforms of n observers with m samples

    times : np.array(n, m)
        time stampes of the waveforms of each observer

    zenith : float
        Zenith angle of the plane wavefront

    azimuth : float
        Azimuth angle of the plane wavefront

    n0 : float (default: 1.000292)
        Refractivity at observation level

    Returns
    -------
    sum_trace : np.array(n, m)
        Summed trace
    """
    tshifts = get_time_delay_from_direction(zenith, azimuth, positions, n0)
    times_new = times - tshifts[:, None]
    return interfere_traces_interpolation(traces, times_new)

def interfere_traces_interpolation(traces, times):
    """
    Calculate sum of time shifted waveforms. Performs a linear interpolation between samples.

    Parameters
    ----------
    traces : np.array(n, m)
        waveforms of n observers with m samples

    times : np.array(n, m)
        (Shifted) time stampes of the waveforms of each observer

    Returns
    -------
    sum_trace : np.array(n, m)
        Summed trace
    """

    tstep = times[0, 1] - times[0, 0]
    first_time = np.amin(times)
    last_time = np.amax(times)

    time_sum = np.arange(first_time, last_time + tstep, tstep)
    sum_trace = np.zeros(len(time_sum))
    
    sum_trace = loop_refactor(traces, times, tstep, time_sum, sum_trace)

    return sum_trace

def shift_traces_interpolation(traces, times):
    """
    Returns the single time-shifted traces whose sum is :func:`interfere_traces_interpolation`
    (same output grid, same linear interpolation via :func:`loop_refactor`).

    Parameters
    ----------
    traces, times : np.array(n, m)
        As for :func:`interfere_traces_interpolation`

    Returns
    -------
    shifted_traces : np.array(n, number of samples of the summed trace)
    """
    tstep = times[0, 1] - times[0, 0]
    time_sum = np.arange(np.amin(times), np.amax(times) + tstep, tstep)
    shifted_traces = np.zeros((len(traces), len(time_sum)))
    for idx in range(len(traces)):
        loop_refactor(traces[idx:idx + 1], times[idx:idx + 1], tstep, time_sum, shifted_traces[idx])
    return shifted_traces


@njit(parallel=True)
def loop_refactor(traces: np.ndarray, times: np.ndarray, tstep: float, time_sum: np.ndarray, sum_trace: np.ndarray) -> np.ndarray:
    for i in range(traces.shape[0]):
        trace = traces[i]
        time = times[i]
        fidx = np.round((time[1:] - time_sum[0]) / tstep, 4)  # TODO: check if that makes sense
        idx = fidx.astype(np.int64)

        # if not np.unique(idx).size == len(idx):
        #     sys.exit(
        #         "Index array has not unique entries. That is most probably a rounding issue!")
        
        f = (fidx - idx)[0]  # are all the same

        """ Linear interplation to match the binning of time_sum. """
        trace_new = (1 - f) * trace[1:] + f * trace[:-1]
        sum_trace[idx] += trace_new

    return sum_trace


def get_time_shifts_rit(target_pos, positions, tab):
    """
    Calculates the time delay of an electromagnetic wave along a straight trajectories between
    a source/traget location and several observers.

    Parameters
    ----------
    target_pos : np.array(3,)
        source/traget location

    positions : np.array(n, 3)
        observer positions (n observers)

    tab : radiotools.atmosphere.refractivity.RefractivityTable
        Tabulated table of the avg. refractive index between two points

    Returns
    -------
    tshifts : np.array(n,)
        Time delay in sec
    """

    tshifts = np.zeros(len(positions))
    for idx, pos in enumerate(positions):
        effective_refractivity = tab.get_refractivity_between_two_points_tabulated(
            target_pos, pos)

        dt = np.linalg.norm(target_pos - pos) * \
            (effective_refractivity + 1) / constants.c
        tshifts[idx] = dt

    return tshifts * units.s


def get_time_shifts_plane(positions, zenith, azimuth, n0):
    """
    Calculate time shifts for a plane wavefront for a given set of observers.

    Parameters
    ----------
    positions : np.array(n, 3)
        observer positions (n observers)

    zenith : float
        Zenith angle of the plane wavefront

    azimuth : float
        Azimuth angle of the plane wavefront

    n0 : float
        Refractivity at observation level

    Returns
    -------
    tshifts : np.array(n,)
        Time delay for n observers
    """
    warnings.warn(
        "get_time_shifts_plane() is deprecated. Use `geometryUtilities.get_time_delay_from_direction()` instead.", DeprecationWarning)
    return get_time_delay_from_direction(zenith=zenith, azimuth=azimuth, positions=positions, n=n0)


def fit_axis(z, theta, phi, coreX, coreY):
    """
    Predicts the intersetction of an axis/line with horizontal layers at different heights.

    Line is described by an anchor on a horizontal plane (coreX, coreY) and a direction
    in spherical coordinates (theta, phi).

    Returns the position/intersection of the line with flat horizontal layers at
    given height(s) z. Resulting array (positions) is flatten.

    Parameters
    ----------
    z : array
        The height(s) for which the position on the defined axis should be evaluated.

    theta : double
        Zenith angle of the axis

    phi : double
        Azimuth angle of the axis

    coreX : Double
        x-coordinate of the intersection of the axis with a horizontal plane with z = 0.

    coreY : Double
        y-coordinate of the intersection of the axis with a horizontal plane with z = 0.

    Returns
    -------
    points : array
        The flatten array of the positions on along the defined axis at heights given by "z"
    """
    axis = hp.spherical_to_cartesian(theta, phi)
    norm = z / axis[-1]
    norm = np.asarray(norm)  # when z is a float
    points = axis.reshape(1, 3) * norm[:, None] + \
        np.array([coreX, coreY, 0])[None, :]
    return points.flatten()


def get_intersection_between_line_and_plane(plane_normal, plane_anchor, line_direction, line_anchor, epsilon=1e-6):
    """
    Find intersection betweem a line and a plane.

    From https://rosettacode.org/wiki/Find_the_intersection_of_a_line_with_a_plane#Python

    Parameters
    ----------
    plane_normal : np.array(3,)
        Normal vector of a plane

    plane_anchor : np.array(3,)
        Anchor of this plane

    line_direction : np.array(3,)
        Direction of a line

    line_anchor : np.array(3,)
        Anchor of this line

    epsilon : double
        Numerical precision

    Returns
    -------
    psi : array(3,)
        Position of the intersection between plane and line
    """
    ndotu = plane_normal.dot(line_direction)
    if abs(ndotu) < epsilon:
        raise RuntimeError("no intersection or line is within plane")

    w = line_anchor - plane_anchor
    si = -plane_normal.dot(w) / ndotu
    psi = w + si * line_direction + plane_anchor

    return psi


def _integrated_refractivity_flat(tab, heights):
    """
    Vectorised ``RefractivityTable.get_integrated_refractivity_for_height_tabulated`` (radiotools 0.2.5),
    including its special case h == 0, its extrapolation beyond the table and its int() truncation,
    so that it returns the same values element by element.
    """
    h = np.asarray(heights, dtype=float)
    table = tab._refractivity_integrated_table_flat
    n = len(tab._heights)
    fidx = (h - tab._heights[0]) / tab._height_increment
    idx = np.trunc(fidx).astype(int)
    f = fidx - idx
    out = np.empty_like(h)
    inner = idx < n - 1
    out[inner] = (1 - f[inner]) * table[idx[inner]] + f[inner] * table[idx[inner] + 1]
    slope10 = (table[-1] - table[-10]) / 10
    out[~inner] = table[-1] + slope10 * (fidx[~inner] - n)
    out[h == 0] = tab._refractivity_at_sea_level
    return out


def make_delay_function(tab, positions, axis, max_height=100 * units.km, n_heights=4000,
                        check=True, tolerance=0.01 * units.ns):
    """
    Returns a vectorised version of :func:`get_time_shifts_rit` for a compact array.

    ``tab.get_refractivity_between_two_points_tabulated`` treats a target-antenna pair with the
    flat-atmosphere formula if the local zenith angle of the line is below the smallest zenith angle of
    a curved table (50 deg in radiotools), and with the curved table otherwise. The two differ by up to
    ~30 ps for LOFAR geometries, so the delays are calculated pair by pair in the same regime:

    * flat pairs: radiotools' flat formula, vectorised (the same values as the radiotools call);
    * curved pairs, if the axis itself lies in the curved regime: the effective refractivity tabulated
      once along ``axis`` from the array centre against the height of the target (for a compact array
      it differs between antennas by ~1e-8);
    * all other pairs (curved pairs off an axis in the flat regime, pairs within 1e-6 rad of the
      boundary, targets less than 1 m above an antenna): the exact radiotools call.

    This is checked against :func:`get_time_shifts_rit` when ``check`` is True.

    Parameters
    ----------
    tab : radiotools.atmosphere.refractivity.RefractivityTable
        Tabulated table of the avg. refractive index between two points (flat or curved)

    positions : np.array(n, 3)
        Observer positions

    axis : np.array(3,)
        Direction (pointing upwards) along which the table is filled, usually the shower axis

    max_height : float
        Height above the array centre up to which the table is filled (Default: 100 km)

    n_heights : int
        Number of table entries, logarithmically spaced in height (Default: 4000)

    check : bool
        If True, compare with :func:`get_time_shifts_rit` at a few points around ``axis``
        and raise a ``ValueError`` if a delay differs by more than ``tolerance`` (Default: True)

    tolerance : float
        Largest allowed delay difference in the check (Default: 0.01 ns)

    Returns
    -------
    delays : callable
        ``delays(targets)`` with ``targets`` of shape (m, 3) or (3,) returns the delays of
        shape (m, n) (in ns, like :func:`get_time_shifts_rit`)
    """
    from scipy.interpolate import CubicSpline
    from radiotools.atmosphere import models as atm_models

    positions = np.asarray(positions, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    if axis[2] < 0.1:
        raise ValueError("The axis has to point upwards (zenith < ~84 deg) to tabulate the refractivity")

    r_e = atm_models.r_e
    curved = bool(getattr(tab, "_curved", False))
    min_zenith = float(np.amin(tab._zeniths)) if curved else np.inf
    boundary = 1e-6  # rad; pairs this close to min_zenith are calculated exactly

    # antennas on a spherical earth, as radiotools.helper.get_local_zenith / get_local_altitude
    # (get_local_altitude is a norm, i.e. it returns |altitude|)
    centre = positions + np.array([0, 0, r_e])
    centre_norm = np.linalg.norm(centre, axis=1)
    up = centre / centre_norm[:, None]
    altitude_antennas = np.abs(centre_norm - r_e)
    integrated_antennas = _integrated_refractivity_flat(tab, altitude_antennas)

    ref = positions.mean(axis=0)
    use_table = curved and np.arccos(axis[2]) > min_zenith + np.deg2rad(0.05)
    if use_table:
        heights = np.geomspace(1 * units.m, max_height, n_heights)  # above the array centre
        table_points = ref[None, :] + axis[None, :] * (heights / axis[2])[:, None]
        neff = np.array([tab.get_refractivity_between_two_points_tabulated(p, ref) for p in table_points])
        spline = CubicSpline(np.log(heights), neff)

    def delays(targets):
        targets = np.atleast_2d(np.asarray(targets, dtype=float))
        line = targets[:, None, :] - positions[None, :, :]
        distances = np.linalg.norm(line, axis=-1)
        zenith = np.arccos(np.clip(np.einsum("gnk,nk->gn", line, up) / distances, -1, 1))
        altitude_targets = np.abs(np.linalg.norm(targets + np.array([0, 0, r_e]), axis=1) - r_e)
        dheight = altitude_targets[:, None] - altitude_antennas[None, :]

        effective_refractivity = np.full(distances.shape, np.nan)
        flat = (zenith < min_zenith - boundary) & (dheight > 1 * units.m)
        integrated = _integrated_refractivity_flat(tab, altitude_targets)[:, None] - integrated_antennas[None, :]
        effective_refractivity[flat] = integrated[flat] / dheight[flat]

        if use_table:
            dheight_ref = targets[:, 2] - ref[2]
            inside = (dheight_ref >= heights[0]) & (dheight_ref <= heights[-1])
            along_axis = np.zeros(len(targets))
            along_axis[inside] = spline(np.log(dheight_ref[inside]))
            on_table = (zenith > min_zenith + boundary) & inside[:, None]
            effective_refractivity[on_table] = np.broadcast_to(along_axis[:, None], distances.shape)[on_table]

        for idx, jdx in zip(*np.nonzero(np.isnan(effective_refractivity))):  # exact radiotools call
            effective_refractivity[idx, jdx] = tab.get_refractivity_between_two_points_tabulated(
                targets[idx], positions[jdx])

        return distances * (1 + effective_refractivity) / constants.c * units.s

    if check:
        # points along the axis and 300 m off it (perpendicular, horizontal and "vertical")
        perp1 = np.cross(axis, [0, 0, 1])
        if np.linalg.norm(perp1) < 1e-6:
            perp1 = np.array([1.0, 0, 0])
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(axis, perp1)
        check_points = np.array([
            ref + axis * (h / axis[2]) + offset
            for h in [0.5 * units.km, 2 * units.km, 5 * units.km, 10 * units.km, 20 * units.km]
            for offset in [np.zeros(3), 300 * units.m * perp1, 300 * units.m * perp2]
        ])
        exact = np.array([get_time_shifts_rit(p, positions, tab) for p in check_points])
        deviation = np.amax(np.abs(delays(check_points) - exact))
        if deviation > tolerance:
            raise ValueError(
                f"Tabulated delays deviate by up to {deviation / units.ps:.2f} ps from the exact calculation "
                f"(tolerance {tolerance / units.ps:.2f} ps). Is the array too extended for this approximation?")

    return delays


def _check_uniform_sampling(traces, times, rtol=1e-3):
    """
    Checks that all traces share one sampling interval and that each time axis is uniform.

    Trailing zero padding (as done by ``get_station_data`` for shorter traces) is allowed.
    Returns the sampling interval and the start time of each trace.
    """
    float32_times = times.dtype == np.float32
    times = np.asarray(times, dtype=float)
    n = times.shape[1]
    dts = times[:, 1] - times[:, 0]
    dt = np.median(dts)
    tol = rtol * dt
    if float32_times:  # rounding of large float32 time stamps
        tol = max(tol, 4 * float(np.spacing(np.float32(np.amax(np.abs(times))))))
    if dt <= 0 or np.any(np.abs(dts - dt) > tol):
        raise ValueError("All traces need the same positive sampling interval for frequency-domain beamforming")

    expected = times[:, :1] + np.arange(n)[None, :] * dt
    bad = np.abs(times - expected) > tol
    for row in np.flatnonzero(bad.any(axis=1)):
        first = np.argmax(bad[row])
        if not (np.all(times[row, first:] == 0) and np.all(traces[row, first:] == 0)):
            raise ValueError(f"Time axis of trace {row} is not uniformly sampled (deviation from "
                             f"t0 + k * dt larger than {tol / units.ps:.2f} ps)")
    return dt, times[:, 0]


class FrequencyDomainBeamformer:
    """
    Beamforming of many target positions at once in the frequency domain.

    The spectra of the (zero-padded) traces are calculated once. For every target position the
    traces are shifted by multiplying their spectra with a phase factor, and summed. Only the
    frequency bins within ``passband`` are used, so the traces have to be band limited to it
    (as they are after a bandpass filter). The result matches
    :func:`interfere_traces_rit` + :func:`get_signal`, but does not depend on the sampling rate of
    the traces and evaluates a whole grid in one go.

    Parameters
    ----------
    traces : np.array(n, m)
        Waveforms of n observers with m samples

    times : np.array(n, m)
        Time stamps of the waveforms. All traces need the same, uniform sampling interval;
        their start times may differ.

    delay_function : callable
        Returns the propagation delays, shape (number of targets, n), for an array of target
        positions of shape (number of targets, 3), e.g. from :func:`make_delay_function`.

    passband : tuple of float
        Frequency range used for the beamforming (Default: 25 - 85 MHz, i.e. LOFAR's
        30 - 80 MHz band including the flanks of the bandpass filter)

    chunk_size : int
        Number of target positions processed at once; limits the memory use to about
        ``chunk_size * n * (number of frequency bins) * 16`` bytes (Default: 32)

    output_sampling_interval : float or None
        Sampling interval of the summed traces, on which the envelope peak and the signal window
        are evaluated. Has to divide the sampling interval of the input traces. Band-limited
        input sampled coarsely (e.g. LOFAR at 5 ns) can be beamformed as if it had been upsampled
        (e.g. to 1.25 ns) without upsampling the traces. None: the input sampling interval (Default).
    """

    def __init__(self, traces, times, delay_function, passband=(25 * units.MHz, 85 * units.MHz), chunk_size=32,
                 output_sampling_interval=None):
        traces = np.asarray(traces)
        if traces.ndim != 2 or np.shape(times) != traces.shape or traces.shape[1] < 2:
            raise ValueError("Expected traces and times of the same shape (n, m)")
        if not (np.all(np.isfinite(traces)) and np.all(np.isfinite(times))):
            raise ValueError("Traces and times have to be finite")
        self._dt, self._starts = _check_uniform_sampling(traces, np.asarray(times))
        self._traces = np.asarray(traces, dtype=float)
        self._n_samples = traces.shape[1]
        self._delay_function = delay_function
        self._passband = passband
        self._chunk_size = chunk_size
        self._spectra = {}
        if output_sampling_interval is None:
            self._upsampling = 1
        else:
            self._upsampling = int(round(self._dt / output_sampling_interval))
            if self._upsampling < 1 or abs(self._upsampling * output_sampling_interval - self._dt) > 1e-6 * self._dt:
                raise ValueError(f"output_sampling_interval ({output_sampling_interval / units.ns} ns) has to divide "
                                 f"the sampling interval of the traces ({self._dt / units.ns} ns)")

    @property
    def sampling_interval(self):
        """ Sampling interval of the summed traces """
        return self._dt / self._upsampling

    def _get_spectra(self, length):
        """ Spectra of the traces zero-padded to ``length``, restricted to the passband (cached). """
        if length not in self._spectra:
            # internal round trip rfft -> (shift) -> ifft: the normalisation cancels
            freqs = np.fft.rfftfreq(length, self._dt)
            selection = np.flatnonzero((freqs >= self._passband[0]) & (freqs <= self._passband[1]))
            if len(selection) == 0:
                raise ValueError("No frequency bins within the passband")
            spectra = np.fft.rfft(self._traces, length, axis=1)[:, selection]
            self._spectra[length] = (
                freqs[selection], selection,
                spectra.real.astype(np.float32), spectra.imag.astype(np.float32))
        return self._spectra[length]

    def analytic_sum_traces(self, targets):
        """
        Returns the analytic signal of the beamformed (summed) trace for every target.

        The real part is the summed trace (band limited to the passband). Sample k of target g
        corresponds to the time ``t0[g] + k * dt``, with ``dt`` = :attr:`sampling_interval`.

        Parameters
        ----------
        targets : np.array(g, 3)
            Target positions

        Returns
        -------
        analytic : np.array(g, length), complex
        t0 : np.array(g,)
            Time of the first sample for every target
        """
        analytic, t0, _, _ = self._analytic_sum_traces(targets)
        return analytic, t0

    def _analytic_sum_traces(self, targets):
        """
        As :meth:`analytic_sum_traces`, and also returns the (g, n) start times of the shifted
        traces relative to ``t0`` and the zero-padded length (in input samples) used.
        """
        targets = np.atleast_2d(targets)
        offsets = self._starts[None, :] - self._delay_function(targets)  # (g, n) shifted start times
        t0 = offsets.min(axis=1)
        offsets = offsets - t0[:, None]

        # zero pad: the shifted traces must not wrap around (at least a factor 2)
        record = self._n_samples * self._dt
        factor = int(np.ceil((record + offsets.max()) / record)) + 1
        length = factor * self._n_samples
        freqs, selection, spec_re, spec_im = self._get_spectra(length)

        output_length = length * self._upsampling
        analytic = np.empty((len(targets), output_length), dtype=complex)
        for start in range(0, len(targets), self._chunk_size):
            chunk = offsets[start:start + self._chunk_size]
            phase = (2 * np.pi * chunk[..., None] * freqs[None, None, :]).astype(np.float32)
            cos, sin = np.cos(phase), np.sin(phase)
            # spectrum * exp(-i phase): delays trace i by its offset
            beam_re = np.einsum("gnf,nf->gf", cos, spec_re) + np.einsum("gnf,nf->gf", sin, spec_im)
            beam_im = np.einsum("gnf,nf->gf", cos, spec_im) - np.einsum("gnf,nf->gf", sin, spec_re)
            # one-sided spectrum -> analytic signal; a longer ifft gives the finer output sampling,
            # the factor self._upsampling keeps the amplitude of the input sampling
            full = np.zeros((len(chunk), output_length), dtype=complex)
            full[:, selection] = 2 * self._upsampling * (beam_re + 1j * beam_im)
            analytic[start:start + self._chunk_size] = np.fft.ifft(full, axis=1)

        return analytic, t0, offsets, length

    def _window_analytic_traces(self, offsets, length, windows):
        """
        Analytic signals of the single shifted traces at the output samples ``windows``.

        Parameters
        ----------
        offsets : np.array(g, n)
            Start times of the shifted traces relative to the first sample of the summed traces
            (as used by :meth:`_analytic_sum_traces`)
        length : int
            Zero-padded length (in input samples) used by :meth:`_analytic_sum_traces`
        windows : np.array(g, w), int
            Sample indices on the output grid (``length * upsampling`` samples)

        Returns
        -------
        np.array(g, n, w), complex
            Value of trace i, shifted for target g, at sample windows[g, k]. Computed with the same
            phase factors as :meth:`_analytic_sum_traces`, so the sum over i is the summed trace.
        """
        freqs, selection, spec_re, spec_im = self._get_spectra(length)
        output_length = length * self._upsampling
        spectra = (spec_re + 1j * spec_im).astype(np.complex64)  # (n, f)
        result = np.empty(offsets.shape + (windows.shape[1],), dtype=complex)
        for start in range(0, len(offsets), self._chunk_size):
            chunk = offsets[start:start + self._chunk_size]
            phase = (2 * np.pi * chunk[..., None] * freqs[None, None, :]).astype(np.float32)
            shifted = spectra[None] * np.exp(-1j * phase)  # (g, n, f): delays trace i by its offset
            # inverse DFT evaluated only at the window samples (integer arithmetic keeps the phase small)
            index = (selection[None, :, None] * windows[start:start + self._chunk_size, None, :]) % output_length
            kernel = np.exp(2j * np.pi * index / output_length)  # (g, f, w)
            # batched matrix product (BLAS); np.einsum would not use BLAS here
            result[start:start + self._chunk_size] = (
                2 * self._upsampling / output_length * np.matmul(shifted.astype(complex), kernel))
        return result

    def _coherence_fractions(self, analytic, offsets, length, peaks, half_width):
        """ Coherence fractions for the summed analytic traces (see :meth:`get_coherence_fractions`). """
        rows = np.arange(len(analytic))
        windows = (peaks[:, None] + np.arange(-half_width, half_width)[None, :]) % analytic.shape[1]
        single = np.abs(self._window_analytic_traces(offsets, length, windows))  # (g, n, w)
        denominator = single.max(axis=2).sum(axis=1)
        numerator = np.abs(analytic[rows, peaks])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denominator > 0, numerator / denominator, np.nan)

    def get_coherence_fractions(self, targets, window_width=100 * units.ns):
        """
        Returns the coherence fraction of the beamformed trace for every target::

            CF = max_t |A(t)| / sum_i max_{t in W} |a_i(t)|

        A is the analytic signal of the summed (beamformed) voltage trace, a_i that of trace i shifted
        for the target, both band limited to the passband and on the output grid; |.| is the Hilbert
        envelope. The numerator is the "amplitude" signal of :meth:`get_signals`. W is the window of
        width ``window_width`` around its peak (the window of the "power" signal). The maxima of the
        single traces are taken within W, not in the whole trace, so that the result does not depend on
        the trace length through the noise peaks of weak channels.

        0 <= CF <= 1. CF = 1 if all shifted traces peak at the same sample with the same phase, for any
        amplitudes. Timing errors, differences in pulse shape and noise (in particular channels without
        signal) lower it. Uncorrelated noise alone gives about 1.3 / sqrt(N) (100 ns window, 0.64 us
        traces), slowly growing with the length of the traces, in which the peak of |A| is searched
        (about 1.5 / sqrt(N) for 2.56 us). Traces that are zero everywhere do not contribute. NaN if all
        traces are zero.

        Parameters
        ----------
        targets : np.array(g, 3)
            Target positions

        window_width : float
            Time window around the peak of the envelope of the summed trace (Default: 100 ns)

        Returns
        -------
        coherence_fractions : np.array(g,)
        """
        _, coherence = self.get_signals(targets, kind="amplitude", window_width=window_width,
                                        return_coherence=True)
        return coherence

    def get_signals(self, targets, kind="power", window_width=100 * units.ns, return_sum_traces=False,
                    return_coherence=False):
        """
        Returns the signal of the beamformed trace for every target, as :func:`get_signal` does.

        Parameters
        ----------
        targets : np.array(g, 3)
            Target positions

        kind : str
            "amplitude", "power" or "hilbert_sum" (see :func:`get_signal`)

        window_width : float
            Time window around the peak of the envelope used for "power" and "hilbert_sum"
            (and for the coherence fractions)

        return_sum_traces : bool
            If True, also return the summed traces, np.array(g, length) (Default: False)

        return_coherence : bool
            If True, also return the coherence fractions (see :meth:`get_coherence_fractions`),
            np.array(g,) (Default: False)

        Returns
        -------
        signals : np.array(g,)
        sum_traces : np.array(g, length)
            Only if ``return_sum_traces`` is True
        coherence_fractions : np.array(g,)
            Only if ``return_coherence`` is True
        """
        if kind not in ("amplitude", "power", "hilbert_sum"):
            raise ValueError(f"get_signals(), kind = '{kind}' not supported")

        analytic, _, offsets, length = self._analytic_sum_traces(targets)
        envelope = np.abs(analytic)
        peaks = np.argmax(envelope, axis=1)
        rows = np.arange(len(analytic))
        dt = self.sampling_interval
        half_width = int(window_width / 2 // dt)

        if kind == "amplitude":
            signals = envelope[rows, peaks]
        else:
            window = (peaks[:, None] + np.arange(-half_width, half_width)[None, :]) % analytic.shape[1]
            scale = conversion_factor_integrated_signal * dt
            if kind == "power":
                signals = np.sum((analytic.real[rows[:, None], window] * scale) ** 2, axis=1)
            else:
                signals = np.sum(envelope[rows[:, None], window] * scale, axis=1)

        result = [signals]
        if return_sum_traces:
            result.append(analytic.real)
        if return_coherence:
            result.append(self._coherence_fractions(analytic, offsets, length, peaks, half_width))
        return result[0] if len(result) == 1 else tuple(result)
