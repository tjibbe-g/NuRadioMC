"""
Tests for the frequency-domain beamforming in NuRadioReco.utilities.interferometry:

* the tabulated delays (make_delay_function) against get_time_shifts_rit
* FrequencyDomainBeamformer against interfere_traces_rit + get_signal on a synthetic point source
* the sampling checks
* the coherence fractions (FrequencyDomainBeamformer.get_coherence_fractions, and the time-domain
  shift_traces_rit + get_coherence_fraction)
"""
import numpy as np
from scipy import signal
from radiotools import helper as hp
from radiotools.atmosphere import models, refractivity

from NuRadioReco.utilities import units, interferometry
from NuRadioReco.utilities.coding_helper import get_rng

ZENITH, AZIMUTH = 35 * units.deg, 60 * units.deg
OBS_LEVEL = 7.6 * units.m


def _setup(curved=True, n_antennas=48, seed=1):
    rng = get_rng(seed)
    positions = np.column_stack([
        rng.uniform(-150, 150, (n_antennas, 2)),
        OBS_LEVEL + rng.normal(0, 0.2, n_antennas)])
    atmosphere = models.Atmosphere(1)
    tab = refractivity.RefractivityTable(atmosphere.model, refractivity_at_sea_level=0.000292, curved=curved)
    axis = hp.spherical_to_cartesian(ZENITH, AZIMUTH)
    return rng, positions, atmosphere, tab, axis


def _band_limited(x, dt, band=(30 * units.MHz, 80 * units.MHz)):
    freqs = np.fft.rfftfreq(x.shape[-1], dt)
    spec = np.fft.rfft(x, axis=-1)
    spec[..., (freqs < band[0]) | (freqs > band[1])] = 0
    return np.fft.irfft(spec, x.shape[-1], axis=-1)


def _point_source_traces(rng, positions, tab, source, n_samples=512, dt=1.25 * units.ns, noise=0.2):
    """ Band-limited pulse from ``source`` plus noise, each trace windowed around its pulse. """
    tau = interferometry.get_time_shifts_rit(source, positions, tab)
    traces, times = [], []
    for t_arrival in tau:
        t = t_arrival - n_samples // 2 * dt + rng.uniform(-40, 40) * units.ns + np.arange(n_samples) * dt
        pulse = np.exp(-0.5 * ((t - t_arrival) / (3 * units.ns)) ** 2)
        traces.append(pulse + noise * rng.normal(size=n_samples))
        times.append(t)
    return _band_limited(np.array(traces), dt), np.array(times)


def _plane_points(atmosphere, axis, depth, spacing=10 * units.m, half_size=60 * units.m):
    dist = atmosphere.get_distance_xmax_geometric(ZENITH, depth, observation_level=OBS_LEVEL)
    centre = axis * dist + np.array([0, 0, OBS_LEVEL])
    e1 = np.cross(axis, [0, 0, 1])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    offsets = np.arange(-half_size, half_size + spacing / 2, spacing)
    return centre, np.array([centre + x * e1 + y * e2 for x in offsets for y in offsets])


def test_delay_function():
    for curved in (True, False):
        rng, positions, atmosphere, tab, axis = _setup(curved=curved)
        delays = interferometry.make_delay_function(tab, positions, axis)
        targets = []
        for depth in (300, 500, 700, 900):
            _, points = _plane_points(atmosphere, axis, depth, spacing=40, half_size=200)
            targets.append(points[rng.choice(len(points), 10, replace=False)])
        targets = np.concatenate(targets)
        exact = np.array([interferometry.get_time_shifts_rit(t, positions, tab) for t in targets])
        deviation = np.amax(np.abs(delays(targets) - exact))
        assert deviation < 0.01 * units.ns, f"curved={curved}: delays deviate by {deviation / units.ps:.3f} ps"


def test_beamformer_matches_time_domain():
    rng, positions, atmosphere, tab, axis = _setup()
    source, points = _plane_points(atmosphere, axis, 700)
    traces, times = _point_source_traces(rng, positions, tab, source)
    dt = times[0, 1] - times[0, 0]

    beamformer = interferometry.FrequencyDomainBeamformer(
        traces, times, interferometry.make_delay_function(tab, positions, axis))

    for kind in ("power", "amplitude", "hilbert_sum"):
        old = np.array([
            interferometry.get_signal(
                interferometry.interfere_traces_rit(p, positions, traces, times, tab), dt, kind=kind)
            for p in points])
        new = beamformer.get_signals(points, kind=kind)
        correlation = np.corrcoef(old, new)[0, 1]
        assert correlation > 0.999, f"{kind}: map correlation {correlation:.5f}"
        assert np.argmax(old) == np.argmax(new), f"{kind}: different maximum"
        assert abs(new.max() / old.max() - 1) < 0.01, f"{kind}: maxima differ by {new.max() / old.max() - 1:.4f}"

    # the true source is the grid point in the centre
    assert np.argmax(beamformer.get_signals(points)) == len(points) // 2


def test_output_sampling_interval():
    """ 5 ns traces evaluated on a 1.25 ns grid give the signals of the same traces sampled at 1.25 ns. """
    rng, positions, atmosphere, tab, axis = _setup()
    source, points = _plane_points(atmosphere, axis, 700)
    traces, times = _point_source_traces(rng, positions, tab, source, n_samples=2048, dt=1.25 * units.ns)
    delays = interferometry.make_delay_function(tab, positions, axis)

    fine = interferometry.FrequencyDomainBeamformer(traces, times, delays)
    coarse = interferometry.FrequencyDomainBeamformer(
        traces[:, ::4], times[:, ::4], delays, output_sampling_interval=1.25 * units.ns)
    assert np.isclose(coarse.sampling_interval, 1.25 * units.ns)
    for kind in ("power", "amplitude", "hilbert_sum"):
        a, b = fine.get_signals(points, kind=kind), coarse.get_signals(points, kind=kind)
        assert np.allclose(a, b, rtol=1e-3, atol=0), f"{kind}: max rel. diff {np.max(np.abs(b / a - 1)):.2e}"


def test_sampling_checks():
    rng, positions, atmosphere, tab, axis = _setup(n_antennas=8)
    delays = interferometry.make_delay_function(tab, positions, axis, check=False)
    dt = 1.25 * units.ns
    times = 100 * units.ns * np.arange(8)[:, None] + np.arange(64)[None, :] * dt
    traces = _band_limited(rng.normal(size=(8, 64)), dt)

    # trailing zero padding is allowed
    padded_traces, padded_times = traces.copy(), times.copy()
    padded_traces[3, 50:] = 0
    padded_times[3, 50:] = 0
    interferometry.FrequencyDomainBeamformer(padded_traces, padded_times, delays)

    # a channel with another sampling interval is not
    bad_times = times.copy()
    bad_times[2] = bad_times[2, 0] + np.arange(64) * 2 * dt
    for bad in (bad_times,):
        try:
            interferometry.FrequencyDomainBeamformer(traces, bad, delays)
        except ValueError:
            pass
        else:
            raise AssertionError("Non-uniform sampling was not detected")


def test_coherence_fraction_window_values():
    """ The single shifted traces in the window agree with a full inverse FFT and add up to the beam. """
    rng, positions, atmosphere, tab, axis = _setup()
    _, points = _plane_points(atmosphere, axis, 700)
    traces, times = _point_source_traces(rng, positions, tab, points[len(points) // 2], noise=0.2)
    delays = interferometry.make_delay_function(tab, positions, axis)
    for traces_, times_, interval in ((traces, times, None), (traces[:, ::4], times[:, ::4], 1.25 * units.ns)):
        beamformer = interferometry.FrequencyDomainBeamformer(traces_, times_, delays, output_sampling_interval=interval)
        up = 1 if interval is None else 4
        targets = points[[0, 30, len(points) // 2, 100]]
        analytic, _, offsets, length = beamformer._analytic_sum_traces(targets)
        peaks = np.argmax(np.abs(analytic), axis=1)
        half_width = int(100 * units.ns / 2 // beamformer.sampling_interval)
        windows = (peaks[:, None] + np.arange(-half_width, half_width)[None, :]) % analytic.shape[1]
        single = beamformer._window_analytic_traces(offsets, length, windows)
        freqs, selection, spec_re, spec_im = beamformer._get_spectra(length)
        for g in range(len(targets)):
            full = np.zeros((len(traces_), length * up), dtype=complex)
            full[:, selection] = 2 * up * (spec_re + 1j * spec_im) * np.exp(-2j * np.pi * offsets[g][:, None] * freqs)
            reference = np.fft.ifft(full, axis=1)[:, windows[g]]
            assert np.max(np.abs(single[g] - reference)) < 1e-5 * np.max(np.abs(reference))
            assert np.allclose(single[g].sum(axis=0), analytic[g, windows[g]],
                               rtol=0, atol=1e-5 * np.max(np.abs(analytic[g])))
        coherence = beamformer.get_coherence_fractions(targets)
        amplitude = beamformer.get_signals(targets, kind="amplitude")
        assert np.allclose(coherence, amplitude / np.abs(single).max(axis=2).sum(axis=1))


def test_coherence_fraction_properties():
    rng, positions, atmosphere, tab, axis = _setup()
    source, points = _plane_points(atmosphere, axis, 700)
    traces, times = _point_source_traces(rng, positions, tab, source, noise=0)
    delays = interferometry.make_delay_function(tab, positions, axis)
    beamformer = interferometry.FrequencyDomainBeamformer(traces, times, delays)

    # identical noise-free pulses: 1 at the source, at most 1 everywhere
    grid = beamformer.get_coherence_fractions(points)
    at_source = beamformer.get_coherence_fractions(source)[0]
    assert abs(at_source - 1) < 1e-3, at_source
    assert grid.max() <= 1 + 1e-6 and np.argmax(grid) == len(points) // 2

    # independent of the amplitudes
    scale = np.exp(rng.uniform(np.log(0.1), np.log(10), len(traces)))
    scaled = interferometry.FrequencyDomainBeamformer(traces * scale[:, None], times, delays)
    assert abs(scaled.get_coherence_fractions(source)[0] - 1) < 1e-3

    # an all-zero trace does not count; all traces zero gives NaN
    with_zero = interferometry.FrequencyDomainBeamformer(
        np.vstack([traces, np.zeros(traces.shape[1])]), np.vstack([times, times[0]]),
        interferometry.make_delay_function(tab, np.vstack([positions, positions[0]]), axis))
    assert abs(with_zero.get_coherence_fractions(source)[0] - at_source) < 1e-6
    assert np.isnan(interferometry.FrequencyDomainBeamformer(
        np.zeros_like(traces), times, delays).get_coherence_fractions(source)[0])

    # timing errors lower it (mean over 20 realisations; about 0.95 / 0.80 / 0.33 for 1 / 2 / 5 ns).
    # A sum of envelopes instead of the envelope of the sum would give about 0.998 / 0.99 / 0.94.
    means = []
    for sigma in (1, 2, 5):
        means.append(np.mean([
            interferometry.FrequencyDomainBeamformer(
                traces, times + get_rng(100 + k).normal(0, sigma, (len(traces), 1)) * units.ns, delays
            ).get_coherence_fractions(source)[0] for k in range(20)]))
    assert 0.97 > means[0] > means[1] > means[2] and means[2] < 0.5, means

    # the same through get_signals
    signals, coherence = beamformer.get_signals(points[:5], kind="power", return_coherence=True)
    assert np.allclose(coherence, grid[:5]) and np.allclose(signals, beamformer.get_signals(points[:5]))


def test_coherence_fraction_output_sampling_interval():
    rng, positions, atmosphere, tab, axis = _setup()
    source, points = _plane_points(atmosphere, axis, 700)
    traces, times = _point_source_traces(rng, positions, tab, source, n_samples=2048, noise=0.2)
    delays = interferometry.make_delay_function(tab, positions, axis)
    fine = interferometry.FrequencyDomainBeamformer(traces, times, delays).get_coherence_fractions(points)
    coarse = interferometry.FrequencyDomainBeamformer(
        traces[:, ::4], times[:, ::4], delays, output_sampling_interval=1.25 * units.ns).get_coherence_fractions(points)
    assert np.allclose(fine, coarse, rtol=1e-3, atol=0), np.max(np.abs(coarse / fine - 1))


def test_shift_traces_rit():
    """ The single shifted traces add up to the beam of interfere_traces_rit (both interpolation methods). """
    rng, positions, atmosphere, tab, axis = _setup()
    source, points = _plane_points(atmosphere, axis, 700)
    traces, times = _point_source_traces(rng, positions, tab, source)
    for method in ("fourier", "linear"):
        for point in points[::21]:
            shifted = interferometry.shift_traces_rit(point, positions, traces, times, tab, interpolation_method=method)
            beam = interferometry.interfere_traces_rit(point, positions, traces, times, tab, interpolation_method=method)
            assert shifted.shape == (len(traces), len(beam))
            assert np.max(np.abs(shifted.sum(axis=0) - beam)) < 1e-10 * np.max(np.abs(beam)), method


def test_time_domain_coherence_fraction():
    rng, positions, atmosphere, tab, axis = _setup()
    source, points = _plane_points(atmosphere, axis, 700)
    dt = 1.25 * units.ns

    def cf(traces, times, point, method="fourier"):
        shifted = interferometry.shift_traces_rit(point, positions, traces, times, tab, interpolation_method=method)
        return interferometry.get_coherence_fraction(shifted, dt)

    # numerator = get_signal "amplitude" of the time-domain beam; window = window of get_signal "power"
    traces, times = _point_source_traces(rng, positions, tab, source, noise=0.2)
    for method in ("fourier", "linear"):
        for point in (source, points[10]):
            shifted = interferometry.shift_traces_rit(point, positions, traces, times, tab, interpolation_method=method)
            beam = interferometry.interfere_traces_rit(point, positions, traces, times, tab, interpolation_method=method)
            envelope = np.abs(signal.hilbert(shifted.sum(axis=0)))
            half_width = int(100 * units.ns / 2 // dt)
            window = (np.argmax(envelope) + np.arange(-half_width, half_width)) % len(envelope)
            single_max = np.abs(signal.hilbert(shifted, axis=1))[:, window].max(axis=1).sum()
            assert np.isclose(interferometry.get_coherence_fraction(shifted, dt) * single_max,
                              interferometry.get_signal(beam, dt, kind="amplitude"), rtol=1e-9)
            power = np.sum((shifted.sum(axis=0)[window] * interferometry.conversion_factor_integrated_signal * dt) ** 2)
            assert np.isclose(power, interferometry.get_signal(beam.copy(), dt, kind="power"), rtol=1e-9)

    # agrees with the frequency-domain version for traces band limited to the passband (0.0005 measured)
    time_domain = np.array([cf(traces, times, point) for point in points])
    beamformer = interferometry.FrequencyDomainBeamformer(
        traces, times, interferometry.make_delay_function(tab, positions, axis))
    assert np.max(np.abs(beamformer.get_coherence_fractions(points) - time_domain)) < 2e-3

    # noise-free: 1 at the source, at most 1 everywhere, independent of amplitudes, NaN if all zero
    clean, clean_times = _point_source_traces(get_rng(2), positions, tab, source, noise=0)
    grid = np.array([cf(clean, clean_times, point) for point in points])
    assert abs(cf(clean, clean_times, source) - 1) < 1e-3 and grid.max() <= 1 + 1e-9
    assert np.argmax(grid) == len(points) // 2
    scale = np.exp(get_rng(3).uniform(np.log(0.1), np.log(10), len(clean)))
    assert abs(cf(clean * scale[:, None], clean_times, source) - 1) < 1e-3
    assert np.isnan(interferometry.get_coherence_fraction(np.zeros((3, 100)), dt))

    # timing errors lower it (about 0.95 / 0.82 / 0.34 for 1 / 2 / 5 ns)
    means = [np.mean([cf(clean, clean_times + get_rng(100 + k).normal(0, sigma, (len(clean), 1)) * units.ns, source)
                      for k in range(20)]) for sigma in (1, 2, 5)]
    assert 0.97 > means[0] > means[1] > means[2] and means[2] < 0.5, means


if __name__ == "__main__":
    test_delay_function()
    test_beamformer_matches_time_domain()
    test_output_sampling_interval()
    test_sampling_checks()
    test_coherence_fraction_window_values()
    test_coherence_fraction_properties()
    test_coherence_fraction_output_sampling_interval()
    test_shift_traces_rit()
    test_time_domain_coherence_fraction()
    print("All interferometry tests passed")
