"""
Tests for the frequency-domain beamforming in NuRadioReco.utilities.interferometry:

* the tabulated delays (make_delay_function) against get_time_shifts_rit
* FrequencyDomainBeamformer against interfere_traces_rit + get_signal on a synthetic point source
* the sampling checks
"""
import numpy as np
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


if __name__ == "__main__":
    test_delay_function()
    test_beamformer_matches_time_domain()
    test_output_sampling_interval()
    test_sampling_checks()
    print("All interferometry tests passed")
