from NuRadioReco.modules.base.module import register_run
from NuRadioReco.utilities import units, interferometry
from NuRadioReco.utilities.coding_helper import get_rng

from NuRadioReco.framework.parameters import showerParameters as shp

from radiotools import helper as hp, coordinatesystems
from radiotools.atmosphere import models, refractivity

from collections import defaultdict
import numpy as np
import sys
import copy
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from numba import jit

import logging

logger = logging.getLogger("NuRadioReco.efieldRadioInterferometricReconstruction")

"""
This module hosts to classes
    - efieldInterferometricDepthReco
    - efieldInterferometricAxisReco (TODO: Not yet implemented)

The radio-interferometric reconstruction (RIT) was proposed in [1].
The implementation here is based on work published in [2].

[1]: H. Schoorlemmer, W. R. Carvalho Jr., arXiv:2006.10348
[2]: F. Schlueter, T. Huege, doi:10.1088/1748-0221/16/07/P07048

"""


def normal(x, A, x0, sigma):
    """Gauss curve"""
    return A / np.sqrt(2 * np.pi * sigma**2) * np.exp(-1 / 2 * ((x - x0) / sigma) ** 2)


class efieldInterferometricDepthReco:
    """
    This class reconstructs the depth of the maximum of the longitudinal profile of the
    beam-formed radio emission: X_RIT along a given axis. X_RIT is found to correlate with X_max.
    This correlation may depend on the zenith angle, the frequency band, and detector layout
    (if the detector is very irregular).

    For the reconstruction, a shower axis is needed. The radio emission in the vxB polarisation is used
    (and thus the arrival direction is needed).

    """

    def __init__(self):
        self._debug = None
        self._at = None
        self._tab = None
        self._interpolation = None
        self._signal_kind = None
        self._beamforming = "frequency"
        self._passband = (25 * units.MHz, 85 * units.MHz)
        self._sampling_interval = None
        self._beamformer = None
        self._beamformer_inputs = None
        self._rng = get_rng()
        pass

    def begin(self, interpolation=True, signal_kind="power", debug=False, seed=None,
              beamforming="frequency", passband=(25 * units.MHz, 85 * units.MHz), sampling_interval=None):
        """
        Set module config.

        Parameters
        ----------

        interpolation : bool
            If true, use a linear interpolation to match sampling of the beamformed signal trace and the individual time-shifted antenna traces.
            Default is True, False is not yet implemented

        signal_kind : str
            Define which signal "metric" is used on the beamformed traces. Default "power" : sum over the squared amplitudes in a 100 ns window around the peak.
            Other options are "amplitude" or "hilbert_sum"

        debug : bool
            If true, show some debug plots (Default: False).

        seed : int or None
            Seed for the random generator used by `efieldInterferometricAxisReco` for the search grid and the smearing
            of the MC axis and core (see `NuRadioReco.utilities.coding_helper.get_rng`, Default: None).

        beamforming : str
            "frequency" (default): beamform all positions of a grid/profile at once in the frequency domain
            (:class:`NuRadioReco.utilities.interferometry.FrequencyDomainBeamformer`) with tabulated delays
            (:func:`NuRadioReco.utilities.interferometry.make_delay_function`).
            "time": the previous implementation, one position at a time
            (:func:`NuRadioReco.utilities.interferometry.interfere_traces_rit`).

        passband : tuple of float
            Frequency range used by the "frequency" beamforming. The traces have to be band limited to it
            (Default: 25 - 85 MHz, LOFAR's 30 - 80 MHz band including the filter flanks).

        sampling_interval : float or None
            Only for "frequency" beamforming: sampling interval of the beamformed traces on which the signal
            is evaluated, e.g. 1.25 ns to evaluate LOFAR traces sampled at 5 ns as if upsampled to 800 MHz
            (has to divide the sampling interval of the traces). None: that of the traces (Default).
        """
        if beamforming not in ("frequency", "time"):
            raise ValueError(f"beamforming has to be 'frequency' or 'time', not '{beamforming}'")
        self._debug = debug
        self._rng = get_rng(seed)
        self._interpolation = interpolation
        self._signal_kind = signal_kind
        self._beamforming = beamforming
        self._passband = passband
        self._sampling_interval = sampling_interval
        self._beamformer = None
        self._beamformer_inputs = None

        self._data = defaultdict(list)
        self._long_profile_plot = None
        pass

    def _get_beamformer(self, traces, times, station_positions, axis):
        """
        Returns the frequency-domain beamformer for these traces, built at the first call and
        reused as long as the same trace, time and position arrays are passed.
        """
        inputs = (traces, times, station_positions)
        if self._beamformer_inputs is None or any(a is not b for a, b in zip(inputs, self._beamformer_inputs)):
            delay_function = interferometry.make_delay_function(self._tab, station_positions, axis)
            self._beamformer = interferometry.FrequencyDomainBeamformer(
                traces, times, delay_function, passband=self._passband,
                output_sampling_interval=self._sampling_interval)
            self._beamformer_inputs = inputs
        return self._beamformer

    def sample_longitudinal_profile(
        self,
        traces,
        times,
        station_positions,
        shower_axis,
        core,
        depths=None,
        distances=None,
    ):
        """
        Returns the longitudinal profile of the interferometic signal sampled along the shower axis.

        Parameters
        ----------

        traces : array(number_of_antennas, samples)
            Electric field traces (one polarisation of it, usually vxB) for all antennas/stations.

        times : array(number_of_antennas, samples)
            Time vectors corresponding to the electric field traces.

        station_positions : array(number_of_antennas, 3)
            Position of each antenna.

        shower_axis : array(3,)
            Axis/direction along which the interferometric signal is sampled. Anchor is "core".

        core : array(3,)
            Shower core. Keep in mind that the altitudes (z-coordinate) matters.

        depths : array (optinal)
            Define the positions (slant depth along the axis) at which the interferometric signal is sampled.
            Instead of "depths" you can provide "distances".

        distances : array (optinal)
            Define the positions (geometrical distance from core along the axis) at which the interferometric signal is sampled.
            Instead of "distances" you can provide "depths".

        Returns
        -------

        signals : array
            Interferometric singals sampled along the given axis
        """

        zenith = hp.get_angle(np.array([0, 0, 1]), shower_axis)
        tstep = times[0, 1] - times[0, 0]
        self.sum_traces = []
        if depths is not None:
            signals = np.zeros(len(depths))
            depths_or_distances = depths
        else:
            if distances is None:
                sys.exit("depths or distances has to be not None!")
            signals = np.zeros(len(distances))
            depths_or_distances = distances

        fig, ax = plt.subplots()

        if self._beamforming == "frequency":
            points, valid = [], []
            for idx, dod in enumerate(depths_or_distances):
                if depths is not None:
                    try:
                        # here z coordinate of core has to be the altitude of the observation_level
                        dist = self._at.get_distance_xmax_geometric(
                            zenith, dod, observation_level=core[-1]
                        )
                    except ValueError:
                        continue
                else:
                    dist = dod
                if dist < 0:
                    continue
                points.append(shower_axis * dist + core)
                valid.append(idx)

            if len(points):
                beamformer = self._get_beamformer(traces, times, station_positions, shower_axis)
                valid_signals, sum_traces = beamformer.get_signals(
                    np.array(points), kind=self._signal_kind, return_sum_traces=True)
                signals[valid] = valid_signals
                for idx, sum_trace in zip(valid, sum_traces):
                    ax.plot(sum_trace, label=f"{depths_or_distances[idx]}")
                    self.sum_traces.append(sum_trace)

            fig.suptitle("Sum_trace at different depths")
            return signals, fig

        for idx, dod in enumerate(depths_or_distances):
            if depths is not None:
                try:
                    # here z coordinate of core has to be the altitude of the observation_level
                    dist = self._at.get_distance_xmax_geometric(
                        zenith, dod, observation_level=core[-1]
                    )
                except ValueError:
                    signals[idx] = 0
                    continue
            else:
                dist = dod

            if dist < 0:
                signals[idx] = 0
                continue

            point_on_axis = shower_axis * dist + core
            if self._interpolation:
                sum_trace = interferometry.interfere_traces_rit(
                    point_on_axis, station_positions, traces, times, tab=self._tab
                )
            else:
                # sum_trace = interferometry.interfere_traces_padding(
                #     point_on_axis, station_positions, core, traces, times, tab=self._tab)
                sys.exit("Not implemented")

            ax.plot(sum_trace, label=f"{dod}")
            self.sum_traces.append(sum_trace)

            signal = interferometry.get_signal(sum_trace, tstep, kind=self._signal_kind)
            signals[idx] = signal

        fig.suptitle("Sum_trace at different depths")

        return signals, fig

    def reconstruct_interferometric_depth(
        self,
        traces,
        times,
        station_positions,
        shower_axis,
        core,
        lower_depth=400,
        upper_depth=1000,
        bin_size=20,
        return_profile=False,
    ):
        """
        Returns Gauss-parameters fitted to the "peak" of the interferometic
        longitudinal profile along the shower axis.

        A initial samping range and size in defined by "lower_depth", "upper_depth", "bin_size".
        However if the "peak", i.e., maximum signal is found at an edge the sampling range in
        continually increased (with a min/max depth of 0/2000 g/cm^2). The Gauss is fitted around the
        found peak with a refined sampling (use 20 samples in this narrow range).

        Parameters
        ----------

        traces : array(number_of_antennas, samples)
            Electric field traces (one polarisation of it, usually vxB) for all antennas/stations.

        times : array(number_of_antennas, samples)
            Time vectors corresponding to the electric field traces.

        station_positions : array(number_of_antennas, 3)
            Position of each antenna.

        shower_axis : array(3,)
            Axis/direction along which the interferometric signal is sampled. Anchor is "core".

        core : array(3,)
            Shower core. Keep in mind that the altitudes (z-coordinate) matters.

        lower_depth : float
            Define the lower edge for the inital sampling (default: 400 g/cm2).

        upper_depth : float
            Define the upper edge for the inital sampling (default: 800 g/cm2).

        bin_size : float
            Define the step size pf the inital sampling (default: 100 g/cm2).
            The refined sampling around the peak region is / 10 this value.

        return_profile : bool
            If true return the sampled profile in addition to the Gauss parameter (default: False).

        Returns
        -------

        If return_profile is True

            depths_corse : np.array
                Depths along shower axis coarsely sampled

            depths_fine : np.array
                Depths along shower axis finely sampled (used in fitting)

            signals_corese : np.array
                Beamformed signals along shower axis coarsely sampled

            signals_fine : np.array
                Beamformed signals along shower axis finely sampled (used in fitting)

            popt : list
                List of fitted Gauss parameters (amplitude, position, width)

        If return_profile is False:

            popt : list
                List of fitted Gauss parameters (amplitude, position, width)

        If the coarse profile is all zero or not finite, or its maximum stays within 3 coarse points of
        the depth limits (0 and ~2000 g/cm^2), no fit is made: popt is [nan, nan, nan], the covariance
        (``self._peak_fit_pcov``) is all inf, depths_final and signals_final are empty and a warning is logged.

        """
        min_depth, max_depth = 0, 2000

        def add_depth(depths, signals_tmp, depth_add):
            signal_add, fig = self.sample_longitudinal_profile(
                traces, times, station_positions, shower_axis, core, depths=[depth_add],
            )
            plt.close(fig)  # close unneccesary plot
            if depth_add > depths[-1]:
                return np.append(depths, depth_add), np.append(signals_tmp, signal_add)
            return np.append(depth_add, depths), np.append(signal_add, signals_tmp)

        def failed(depths, signals_tmp, reason):
            logger.warning(f"Depth fit skipped, X_RIT set to NaN: {reason}")
            self._peak_fit_pcov = np.full((3, 3), np.inf)
            self._final_sum_trace = None
            popt = np.full(3, np.nan)
            if return_profile:
                return depths, np.array([]), signals_tmp, np.array([]), popt
            return popt

        depths = np.arange(lower_depth, upper_depth, bin_size)
        signals_tmp, self._initial_sum_trace = self.sample_longitudinal_profile(
            traces, times, station_positions, shower_axis, core, depths=depths
        )

        if not np.all(np.isfinite(signals_tmp)) or not np.amax(signals_tmp) > 0:
            return failed(depths, signals_tmp, "the coarse profile is all zero or not finite")

        # if max signal is at the upper edge add points there
        if np.argmax(signals_tmp) >= len(depths) - 4:
            while True:
                depth_add = np.amax(depths) + bin_size
                signal_add, _ = self.sample_longitudinal_profile(
                    traces,
                    times,
                    station_positions,
                    shower_axis,
                    core,
                    depths=[depth_add],
                )
                plt.close(_)  # close unneccesary plot
                depths = np.append(depths, depth_add)
                signals_tmp = np.append(signals_tmp, signal_add)

                if not np.argmax(signals_tmp) == len(depths) - 1 or depth_add > 2000:
                    break

        # if max signal is at the lower edge add points there
        elif np.argmax(signals_tmp) <= 4:
            while True:
                depth_add = np.amin(depths) - bin_size
                signal_add, _ = self.sample_longitudinal_profile(
                    traces,
                    times,
                    station_positions,
                    shower_axis,
                    core,
                    depths=[depth_add],
                )
                plt.close(_)  # close unneccesary plot
                depths = np.append(depth_add, depths)
                signals_tmp = np.append(signal_add, signals_tmp)

                if not np.argmax(signals_tmp) == 0 or depth_add <= 0:
                    break

        # the fine window below needs 3 coarse points on each side of the maximum (no negative
        # or out-of-range indices): extend further, re-checking both edges, within the depth limits
        while True:
            idx_max = np.argmax(signals_tmp)
            if idx_max > len(depths) - 4 and depths[-1] + bin_size <= max_depth:
                depths, signals_tmp = add_depth(depths, signals_tmp, depths[-1] + bin_size)
            elif idx_max < 3 and depths[0] - bin_size >= min_depth:
                depths, signals_tmp = add_depth(depths, signals_tmp, depths[0] - bin_size)
            else:
                break
        if not np.all(np.isfinite(signals_tmp)):
            return failed(depths, signals_tmp, "the coarse profile is not finite")
        if idx_max < 3 or idx_max > len(depths) - 4:
            return failed(depths, signals_tmp, f"the maximum ({depths[idx_max]:.0f} g/cm2) is within 3 points of "
                          f"the scanned range {depths[0]:.0f}-{depths[-1]:.0f} g/cm2")

        # popt, pkov = curve_fit(normal, depths, signals_tmp, p0=[np.amax(
        #     signals_tmp), depths[np.argmax(signals_tmp)], 100], maxfev=1000)

        depths_final = np.linspace(
            depths[idx_max - 3], depths[idx_max + 3], 26
        )  # 4 g/cm2 bins
        signals_final, self._final_sum_trace = self.sample_longitudinal_profile(
            traces, times, station_positions, shower_axis, core, depths=depths_final
        )

        popt, self._peak_fit_pcov = curve_fit(
            normal,
            depths_final,
            signals_final,
            p0=[np.amax(signals_final), depths_final[np.argmax(signals_final)], 100],
            maxfev=1000,
        )

        if return_profile:
            return depths, depths_final, signals_tmp, signals_final, popt
        # if return_profile:
        #     return depths, depths, signals_tmp, signals_tmp, popt

        return popt

    def get_coherence_fraction(self, traces, times, station_positions, shower_axis, core, depth,
                               window_width=100 * units.ns):
        """
        Returns the coherence fraction of the beamformed signal at a slant depth on the axis, or None
        if that depth is not on the axis above the core.

        CF = max_t |A(t)| / sum_i max_{t in W} |a_i(t)|, with A the analytic signal of the summed
        voltage trace, a_i those of the shifted single traces and W the window around the peak of |A|.
        It is computed in the same way as the beamformed signal of the chosen ``beamforming``:

        * "frequency": :meth:`NuRadioReco.utilities.interferometry.FrequencyDomainBeamformer.get_coherence_fractions`
          (tabulated delays, signals limited to ``passband``, on the ``sampling_interval`` grid)
        * "time": :func:`NuRadioReco.utilities.interferometry.shift_traces_rit` and
          :func:`NuRadioReco.utilities.interferometry.get_coherence_fraction` (exact delays, Fourier
          shifts and ``scipy.signal.hilbert`` of the full-band traces, as :func:`interfere_traces_rit`
          and :func:`get_signal`)

        Parameters
        ----------
        traces, times, station_positions, shower_axis, core
            As for :meth:`sample_longitudinal_profile`

        depth : float
            Slant depth in g/cm2, as the depths of :meth:`sample_longitudinal_profile` (no units applied)

        window_width : float
            Window around the peak of the beamformed envelope (Default: 100 ns, the window of the "power" signal)
        """
        zenith = hp.get_angle(np.array([0, 0, 1]), shower_axis)
        try:
            # here z coordinate of core has to be the altitude of the observation_level
            dist = self._at.get_distance_xmax_geometric(zenith, depth, observation_level=core[-1])
        except ValueError:
            return None
        if not dist >= 0:  # also catches NaN
            return None
        point = shower_axis * dist + core

        if self._beamforming == "frequency":
            beamformer = self._get_beamformer(traces, times, station_positions, shower_axis)
            return float(beamformer.get_coherence_fractions(point, window_width=window_width)[0])

        tstep = times[0, 1] - times[0, 0]
        shifted_traces = interferometry.shift_traces_rit(point, station_positions, traces, times, tab=self._tab)
        return float(interferometry.get_coherence_fraction(shifted_traces, tstep, window_width=window_width))

    def _window_arguments(self, shower, window_mode):
        """
        Keyword arguments for :func:`get_station_data` for the window mode. For "geometric" the reference
        geometry is the input geometry of ``shower`` (``use_interferometric_axis=False``); the diagnostics
        are collected in ``self._window_info``. Call after :meth:`update_atmospheric_model_and_refractivity_table`.
        """
        self._window_info = {"window_mode": window_mode}
        if window_mode != "geometric":
            return dict(window_mode=window_mode)
        ref_core, ref_axis, _ = get_geometry_and_transformation(shower, False)
        reference = dict(core=ref_core, axis=ref_axis, atmosphere=self._at, refractivity_table=self._tab,
                         passband=self._passband)
        return dict(window_mode=window_mode, reference=reference, diagnostics=self._window_info)

    def update_atmospheric_model_and_refractivity_table(self, shower):
        """
        Updates model of the atmosphere and tabulated, integrated refractive index according to shower properties.

        Parameters
        ----------

        shower : BaseShower
        """

        if self._at is None:
            self._at = models.Atmosphere(shower[shp.atmospheric_model])
            self._tab = refractivity.RefractivityTable(
                self._at.model,
                refractivity_at_sea_level=shower[shp.refractive_index_at_ground] - 1,
                curved=True,
            )

        elif self._at.model != shower[shp.atmospheric_model]:
            self._at = models.Atmosphere(shower[shp.atmospheric_model])
            self._tab = refractivity.RefractivityTable(
                self._at.model,
                refractivity_at_sea_level=shower[shp.refractive_index_at_ground] - 1,
                curved=True,
            )

        elif (
            self._tab._refractivity_at_sea_level
            != shower[shp.refractive_index_at_ground] - 1
        ):
            self._tab = refractivity.RefractivityTable(
                self._at.model,
                refractivity_at_sea_level=shower[shp.refractive_index_at_ground] - 1,
                curved=True,
            )

        else:
            pass

    @register_run()
    def run(
        self,
        evt,
        det,
        use_MC_geometry=True,
        use_MC_pulses=True,
        use_voltage_traces=True,
        long_plot=True,
        rit_plot=True,
        n_samples=None,
        use_interferometric_axis=False,
        tolerance=1.2e3,
        single_polarization=False,
        hist_reject=True,
        all_traces=False,
        window_mode="argmax",
    ):
        """
        Run interferometric reconstruction of depth of coherent signal.

        Parameters
        ----------

        evt : Event
            Event to run the module on.

        det : Detector
            Detector description

        use_MC_geometry : bool
            if true, take geometry from sim_shower. Results will than also be stored in sim_shower

        use_MC_pulses : bool
            if true, take electric field trace from sim_station

        use_voltage_traces : bool
            if True, use the maximum voltage trace for each antenna pair instead of efield trace

        long_plot : bool
            if True, generate longitudonal development plots for each shower analysed

        rit_plot: bool
            if True, plot the results of the rit

        n_samples: int
            Take specified number of samples around peak, if None use full trace

        use_interferometric_axis: bool
            if True, use the interferometric axis stored in shower parameters

        window_mode : str
            "argmax" (default) or "geometric": how the trace windows are chosen, see :func:`get_station_data`.
            The geometric windows use the input geometry of the shower (never the interferometric axis).
            The diagnostics of a geometric selection are stored in ``self._window_info``.
        """

        # TODO: Mimic imperfect time syncronasation by adding a time jitter here?

        # TODO: Make it more flexible. Choose shower from which the geometry and atmospheric properties are taken.
        # Also store xrit in this shower.
        if use_MC_geometry:
            shower = evt.get_first_sim_shower()
        else:
            shower = evt.get_first_shower()

        self.update_atmospheric_model_and_refractivity_table(shower)
        core, shower_axis, cs = get_geometry_and_transformation(
            shower, use_interferometric_axis
        )

        traces_vxB, times, pos, stations = get_station_data(
            evt,
            det,
            cs,
            use_MC_pulses,
            use_voltage_traces,
            n_samples,
            tolerance,
            single_polarization,
            hist_reject,
            all_traces,
            **self._window_arguments(shower, window_mode),
        )

        if long_plot:
            depths, depths_final, signals_tmp, signals_final, rit_parameters = (
                self.reconstruct_interferometric_depth(
                    traces_vxB, times, pos, shower_axis, core, return_profile=True
                )
            )

            fig, ax = plt.subplots(1)
            ax.plot(depths, signals_tmp, ".")
            ax.plot(depths_final, signals_final, ".")
            ax.plot(depths_final, normal(depths_final, *rit_parameters))
            if np.isfinite(rit_parameters[1]):
                ax.axvline(rit_parameters[1])
            self._long_profile_plot = fig
        else:
            rit_parameters = self.reconstruct_interferometric_depth(
                traces_vxB, times, pos, shower_axis, core
            )

        xrit = rit_parameters[1]
        shower.set_parameter(
            shp.interferometric_shower_maximum, xrit * units.g / units.cm2
        )

        coherence = None
        if np.isfinite(xrit):  # the depth fit returns NaN if it failed
            coherence = self.get_coherence_fraction(traces_vxB, times, pos, shower_axis, core, xrit)
        if coherence is not None:
            shower.set_parameter(shp.interferometric_coherence_fraction, coherence)

        # TODO: Add calibration Xmax(Xrit, theta, ...)?

        # for plotting
        if rit_plot:
            self._data["xrit"].append(xrit)
            self._data["xmax"].append(
                shower[shp.shower_maximum] / (units.g / units.cm2)
            )
            self._data["zenith"].append(shower[shp.zenith])

    def end(self):
        """
        Plot reconstructed depth vs true depth of shower maximum (Xmax).
        """

        fig, ax = plt.subplots(1)
        sct = ax.scatter(
            self._data["xmax"],
            self._data["xrit"],
            s=200,
            c=np.rad2deg(self._data["zenith"]),
        )
        cbi = plt.colorbar(sct, pad=0.02)
        cbi.set_label("zenith angle / deg")
        ax.set_xlabel(r"$X_\mathrm{max}$ / g$\,$cm$^{-2}$")
        ax.set_ylabel(r"$X_\mathrm{RIT}$ / g$\,$cm$^{-2}$")
        fig.tight_layout()
        plt.show()
        pass


class efieldInterferometricAxisReco(efieldInterferometricDepthReco):
    """
    Class to reconstruct the shower axis with beamforming.
    """

    def __init__(self):
        super().__init__()

    def find_maximum_in_plane(
        self, xs, ys, p_axis, station_positions, traces, times, cs
    ):
        """
        Sample interferometric signals in 2-d plane (vxB-vxvxB) perpendicular to a given axis on a rectangular/quadratic grid.
        The orientation of the plane is defined by the radiotools.coordinatesytem.cstrafo argument.

        Parameters
        ----------

        xs : array
            x-coordinates defining the sampling positions.

        ys : array
            y-coordinates defining the sampling positions.

        p_axis : array(3,)
            Origin of the 2-d plane along the axis.

        station_positions : array(number_of_antennas, 3)
            Position of each antenna.

        traces : array(number_of_antennas, samples)
            Electric field traces (one polarisation of it, usually vxB) for all antennas/stations.

        times : array(number_of_antennas, samples)
            Time vectors corresponding to the electric field traces.

        cs : radiotools.coordinatesytem.cstrafo

        Returns
        -------

        idx : int
            Index of the entry with the largest signal (np.argmax(signals))

        signals : array(len(xs), len(ys))
            Interferometric signal

        """
        signals = np.zeros((len(xs), len(ys)))
        tstep = times[0, 1] - times[0, 0]

        if self._beamforming == "frequency":
            points = np.array([
                p_axis + cs.transform_from_vxB_vxvxB(np.array([x, y, 0]))
                for x in xs for y in ys
            ])
            axis = p_axis - np.mean(station_positions, axis=0)
            beamformer = self._get_beamformer(traces, times, station_positions, axis / np.linalg.norm(axis))
            signals = beamformer.get_signals(points, kind=self._signal_kind).reshape(len(xs), len(ys))
            idx = np.argmax(signals)
            return idx, signals

        for xdx, x in enumerate(xs):
            for ydx, y in enumerate(ys):
                p = p_axis + cs.transform_from_vxB_vxvxB(np.array([x, y, 0]))

                sum_trace = interferometry.interfere_traces_rit(
                    p, station_positions, traces, times, tab=self._tab
                )
                signal = interferometry.get_signal(
                    sum_trace, tstep, kind=self._signal_kind
                )
                signals[xdx, ydx] = signal

        idx = np.argmax(signals)
        return idx, signals

    def sample_lateral_cross_section(
        self,
        traces,
        times,
        station_positions,
        shower_axis_inital,
        core,
        depth,
        cs,
        shower_axis_mc,
        core_mc,
        relative=False,
        initial_grid_spacing=60,
        centered_around_truth=True,
        cross_section_size=1000,
        deg_resolution=np.deg2rad(0.005),
    ):
        """
        Sampling the "cross section", i.e., 2d-lateral distribution of the beam formed signal for a slice in the atmosphere.
        It is looking for the maximum in the lateral distribution with an (stupid) iterative grid search.

        Returns the position and the strenght of the maximum signal.

        Parameters
        ----------

        traces : array(number_of_antennas, samples)
            Electric field traces (one polarisation of it, usually vxB) for all antennas/stations.

        times : array(number_of_antennas, samples)
            Time vectors corresponding to the electric field traces.

        station_positions : array(number_of_antennas, 3)
            Position of each antenna.

        shower_axis_inital : array(3,)
            Axis/direction which is used as initial guess for the true shower axis.
            Around this axis the interferometric signals are sample on 2-d planes.

        core : array(3,)
            Shower core which is used as initial guess. Keep in mind that the altitudes (z-coordinate) matters.

        depth : np.array

        cs : radiotools.coordinatesytem.cstrafo

        shower_axis_mc : np.array(3,)

        core_mc : np.array(3,)

        relative : bool (Default: False)
            If True, the size of the search grid is relative to the distance between the MC axis and the inital guess axis.
            The search grid will by a 20 x 20 and just include the MC axis. It is made sure that the MC axis is not at a
            grid point. If False, see `centered_around_truth`.

        initial_grid_spacing : double
            Initial spacing of your grid points in meters. (Default: 60m)

        centered_around_truth : bool (Default: True)
            Only used when `relative == False`. If True, the search grid will be constructed around the MC axis. The size
            and spacing between grid points is determined by `cross_section_size` and `initial_grid_spacing`. If False,
            the search grid is constructed around the inital guess axis. It ensured that the MC-axis is within the search grid.
            that means the grid size might be abitrary large (which makes the reconstruction very slow) if the inital axis is far off
            the MC axis.

        cross_section_size : float
            (Only used when `centered_around_truth == True`.) Side length on the 2-d planes (slice) along which the maximum around
            the initial axis is sampled in meters. (Default: 1000m)

        deg_resolution : float
            Target spacing for the grid spacing in terms of opening angle. Unit is radiants.
            Defines the stopping condition for the iterations. (Default: np.deg2rad(0.005))

        Returns
        -------

        point_found : np.array(3,)
            Position of the found maximum

        weight : float
            Amplitude/Strengt of the maximum

        """

        zenith_inital, _ = hp.cartesian_to_spherical(*np.split(shower_axis_inital, 3))
        dist = self._at.get_distance_xmax_geometric(
            zenith_inital, depth, observation_level=core[-1]
        )
        p_axis = shower_axis_inital * dist + core

        # we use the true core to make sure that it is within the inital search gri
        mc_at_plane = interferometry.get_intersection_between_line_and_plane(
            shower_axis_inital, p_axis, shower_axis_mc, core_mc
        )
        mc_vB = cs.transform_to_vxB_vxvxB(mc_at_plane, core=p_axis)
        # mc_points.append(mc_at_plane + core)

        dr_ref_target = np.tan(deg_resolution) * dist
        if relative:
            # ensure that true xmax is within the search grid but not on a grid point
            xlims = (np.array([-1.2, 1.2]) + self._rng.uniform(0, .1, 2)) * np.abs(mc_vB[0])
            ylims = (np.array([-1.2, 1.2]) + self._rng.uniform(0, .1, 2)) * np.abs(mc_vB[1])

            xs = np.linspace(*xlims, 20)
            ys = np.linspace(*ylims, 20)

        else:
            if centered_around_truth:
                xs = np.arange(
                    mc_vB[0]
                    - cross_section_size / 2
                    - self._rng.uniform(0, initial_grid_spacing, 1),
                    mc_vB[0] + cross_section_size / 2,
                    initial_grid_spacing,
                )
                ys = np.arange(
                    mc_vB[1]
                    - cross_section_size / 2
                    - self._rng.uniform(0, initial_grid_spacing, 1),
                    mc_vB[1] + cross_section_size / 2,
                    initial_grid_spacing,
                )

            else:
                # quadratic grid with true intersection contained
                max_dist = np.amax(
                    [np.abs(mc_vB[0]), np.abs(mc_vB[1]), 3 * initial_grid_spacing]) + initial_grid_spacing
                xlims = np.array([-max_dist, max_dist]) + \
                    self._rng.uniform(-0.1 * initial_grid_spacing,
                                    0.1 * initial_grid_spacing, 2)
                ylims = np.array([-max_dist, max_dist]) + \
                    self._rng.uniform(-0.1 * initial_grid_spacing,
                                    0.1 * initial_grid_spacing, 2)
                xs = np.arange(xlims[0], xlims[1] +
                            initial_grid_spacing, initial_grid_spacing)
                ys = np.arange(ylims[0], ylims[1] +
                            initial_grid_spacing, initial_grid_spacing)

        iloop = 0
        while True:

            idx, signals = self.find_maximum_in_plane(
                xs, ys, p_axis, station_positions, traces, times, cs=cs
            )

            if self._debug:
                # from AERAutilities import pyplots, pyplots_utils # for mpl rc
                plot_lateral_cross_section(
                    xs, ys, signals, mc_vB, title=r"%.1f$\,$g$\,$cm$^{-2}$" % depth
                )

            iloop += 1
            dr = np.sqrt((xs[1] - xs[0]) ** 2 + (ys[1] - ys[0]) ** 2)
            if iloop == 10 or dr < dr_ref_target:
                break

            # maximum
            x_max = xs[int(idx // len(ys))]
            y_max = ys[int(idx % len(ys))]

            # update range / grid
            dx = xs[1] - xs[0]
            dy = ys[1] - ys[0]
            if iloop >= 2:
                dx /= 2
                dy /= 2
            xs = np.linspace(x_max - dx, x_max + dx, 5)
            ys = np.linspace(y_max - dy, y_max + dy, 5)

        weight = np.amax(signals)

        xfound = xs[int(idx // len(ys))]
        yfound = ys[int(idx % len(ys))]
        point_found = p_axis + cs.transform_from_vxB_vxvxB(
            np.array([xfound, yfound, 0])
        )

        return point_found, weight

    def reconstruct_shower_axis(
        self,
        traces,
        times,
        station_positions,
        shower_axis,
        core,
        magnetic_field_vector,
        is_mc=True,
        initial_grid_spacing=20,
        cross_section_size=400,
        depths=[500, 600, 700, 800, 900, 1000],
    ):
        """
        Run interferometric reconstruction of the shower axis. Find the maxima of the interferometric signals
        within 2-d plane (slices) along a given axis (initial guess). Through those maxima (their position in the
        atmosphere) a straight line is fitted to reconstruct the shower axis.

        traces : array(number_of_antennas, samples)
            Electric field traces (one polarisation of it, usually vxB) for all antennas/stations.

        times : array(number_of_antennas, samples)
            Time vectors corresponding to the electric field traces.

        station_positions : array(number_of_antennas, 3)
            Position of each antenna.

        shower_axis_inital : array(3,)
            Axis/direction which is used as initial guess for the true shower axis.
            Around this axis the interferometric signals are sample on 2-d planes.

        core : array(3,)
            Shower core which is used as initial guess. Keep in mind that the altitudes (z-coordinate) matters.

        magnetic_field_vector : array(3,)
            Magnetic field vector of the site you are using.

        is_mc : bool
            If true, interprete the provided shower axis as truth and add some gaussian smearing to optain an
            inperfect initial guess for the shower axis (Default: True).

        initial_grid_spacing : double
            Spacing of your grid points in meters (Default: 60m)

        cross_section_size : double
            Side length on the 2-d planes (slice) along which the maximum around the initial axis is sampled in meters
            (Default: 1000m).

        """

        if is_mc:
            zenith_mc, azimuth_mc = hp.cartesian_to_spherical(*shower_axis)

            # smeare mc axis.
            zenith_inital = zenith_mc + np.deg2rad(self._rng.normal(0, 0.5))
            azimuth_inital = azimuth_mc + np.deg2rad(self._rng.normal(0, 0.5))
            shower_axis_inital = hp.spherical_to_cartesian(
                zenith=zenith_inital, azimuth=azimuth_inital
            )

        else:
            shower_axis_inital = shower_axis
            core_inital = core
            zenith_inital, azimuth_inital = hp.cartesian_to_spherical(*shower_axis)

            shower_axis, core = None, None

            raise ValueError("is_mc=False is not yet properly implemented!")

        cs = coordinatesystems.cstrafo(
            zenith_inital, azimuth_inital, magnetic_field_vector=magnetic_field_vector
        )

        if is_mc:
            # core_inital = cs.transform_from_vxB_vxvxB_2D(
            #     np.array([self._rng.normal(0, 100), self._rng.normal(0, 100), 0]), core
            # )
            core_inital = np.array([core[0] + self._rng.normal(0, 10), core[1] + self._rng.normal(0, 25), core[2]])

        deg_resolution = np.deg2rad(0.005)
        init_found_points = []
        init_weights = []

        found_points = []
        weights = []

        relative = False
        centered_around_truth = True

        def sample_lateral_cross_section_placeholder(dep, spacing):
            """
            Run sample_lateral_cross_section for a particular depth.

            Parameters
            ----------

            dep : double
                Depth along the axis at which the cross section is sampled in g/cm2.

            """
            return self.sample_lateral_cross_section(
                traces,
                times,
                station_positions,
                shower_axis_inital,
                core_inital,
                dep,
                cs,
                shower_axis,
                core,
                relative=relative,
                initial_grid_spacing=spacing,
                centered_around_truth=centered_around_truth,
                cross_section_size=cross_section_size,
                deg_resolution=deg_resolution,
            )

        for depth, spacing in zip(depths, initial_grid_spacing):
            found_point, weight = sample_lateral_cross_section_placeholder(
                depth, spacing
            )

            init_found_points.append(found_point)
            init_weights.append(weight)

        if self._bootstrap:
            final_depths = np.linspace(
                depths[np.argmax(init_weights)] - 50,
                depths[np.argmax(init_weights)] + 50,
                6,
            )

            for depth, spacing in zip(final_depths, initial_grid_spacing):
                found_point, weight = sample_lateral_cross_section_placeholder(
                    depth, spacing
                )

                found_points.append(found_point)
                weights.append(weight)
        else:
            found_points = init_found_points
            weights = init_weights

        if 0:
            while True:
                if np.argmax(weights) != 0:
                    break

                new_depth = depths[0] - (depths[1] - depths[0])
                print("extend to", new_depth)
                found_point, weight = sample_lateral_cross_section_placeholder(
                    new_depth
                )

                depths = [new_depth] + depths
                found_points = [found_point] + found_points
                weights = [weight] + weights

            while True:
                if np.argmax(weights) != len(weights):
                    break

                new_depth = depths[-1] + (depths[1] - depths[0])
                print("extend to", new_depth)
                found_point, weight = sample_lateral_cross_section_placeholder(
                    new_depth
                )

                depths.append(new_depth)
                found_points.append(found_point)
                weights.append(weight)

        found_points = np.array(found_points)
        weights = np.array(weights)

        axis_bounds = np.deg2rad(0.5)
        core_bounds = 25
        popt, self._axis_pcov = curve_fit(
            interferometry.fit_axis,
            found_points[:, -1],
            found_points.flatten(),
            sigma=np.amax(weights) / np.repeat(weights, 3),
            p0=[zenith_inital, azimuth_inital, core_inital[0], core_inital[1]],
            # bounds=(
            #     (zenith_inital-axis_bounds, azimuth_inital-axis_bounds, core[0]-core_bounds, core[1]-core_bounds),
            #     (zenith_inital+axis_bounds, azimuth_inital+axis_bounds, core[0]+core_bounds, core[1]+core_bounds)
            # )
        )
        direction_rec = hp.spherical_to_cartesian(*popt[:2])
        core_rec = interferometry.fit_axis(np.array([core[-1]]), *popt)

        return direction_rec, core_rec

    @register_run()
    def run(
        self,
        evt,
        det,
        use_MC_geometry=True,
        use_MC_pulses=True,
        use_voltage_traces=True,
        n_samples=None,
        cross_section_size=1000,
        cross_section_spacing=60,
        depths=[500, 600, 700, 800, 900, 1000],
        tolerance=1.2e3,
        bootstrap=False,
        single_polarization=False,
        hist_reject=True,
        all_traces=False,
        window_mode="argmax",
    ):
        """
        Run interferometric reconstruction of depth of coherent signal.

        Parameters
        ----------

        evt : Event
            Event to run the module on.

        det : Detector
            Detector description

        use_MC_geometry : bool
            if true, take geometry from sim_shower. Results will than also be stored in sim_shower

        use_MC_pulses : bool
            if true, take electric field trace from sim_station

        use_voltage_traces : bool
            if True, use the maximum voltage trace for each antenna pair instead of efield trace

        n_samples: int
            Take specified number of samples around peak, if None use full trace

        window_mode : str
            "argmax" (default) or "geometric": how the trace windows are chosen, see :func:`get_station_data`.
            The diagnostics of a geometric selection are stored in ``self._window_info``.
        """

        # TODO: Mimic imperfect time syncronasation by adding a time jitter here?

        # TODO: Make it more flexible. Choose shower from which the geometry and atmospheric properties are taken.
        # Also store xrit in this shower.
        self._bootstrap = bootstrap

        if use_MC_geometry:
            shower = evt.get_first_sim_shower()
        else:
            shower = evt.get_first_shower()

        self.update_atmospheric_model_and_refractivity_table(shower)
        core, shower_axis, cs = get_geometry_and_transformation(shower, False)

        traces_vxB, times, pos, stations = get_station_data(
            evt,
            det,
            cs,
            use_MC_pulses,
            use_voltage_traces,
            n_samples,
            tolerance,
            single_polarization,
            hist_reject,
            all_traces,
            **self._window_arguments(shower, window_mode),
        )
        

        direction_rec, core_rec = self.reconstruct_shower_axis(
            traces_vxB,
            times,
            pos,
            shower_axis,
            core,
            is_mc=True,
            magnetic_field_vector=shower[shp.magnetic_field_vector],
            initial_grid_spacing=cross_section_spacing,
            cross_section_size=cross_section_size,
            depths=depths,
        )

        shower.set_parameter(shp.interferometric_shower_axis, direction_rec)
        shower.set_parameter(shp.interferometric_core, core_rec)

    def end(self):
        pass


def get_geometry_and_transformation(shower, use_interferometric_axis):
    """
    Returns core (def. as intersection between shower axis and observation plane,
    shower axis, and radiotools.coordinatesytem for given shower.

    Parameters
    ----------

    shower : BaseShower

    use_interferometric_axis: bool
        if True, returns the interferometric axis, if False returns the pre-calculated axis
    """

    observation_level = shower[shp.observation_level]

    # if not np.isclose(core[-1], observation_level):
    #     sys.exit("Code down the road expect that to be equal!")

    if use_interferometric_axis:
        shower_axis = shower[shp.interferometric_shower_axis]
        zenith = shower_axis[0]
        azimuth = shower_axis[1]

        core = shower[shp.interferometric_core]
    else:
        zenith = shower[shp.zenith]
        azimuth = shower[shp.azimuth]
        shower_axis = hp.spherical_to_cartesian(zenith, azimuth)

        core = shower[shp.core]

    magnetic_field_vector = shower[shp.magnetic_field_vector]

    cs = coordinatesystems.cstrafo(
        zenith, azimuth, magnetic_field_vector=magnetic_field_vector
    )

    return core, shower_axis, cs


def window_trace(trace: np.ndarray, time: np.ndarray, n_sampling: int):
    """Samples trace around its peak with n_samples corresponding
    to n_sampling

    Args:
        trace (np.ndarray): trace to window
        time (np.ndarray): timeseries to window
        n_sampling (int): n_samples to window with

    Returns:
        trace: windowed trace
        time: windowed timeseries
    """
    hw = n_sampling // 2
    m = np.argmax(np.abs(trace))

    if m < hw:
        m = hw
    if m > len(trace) - hw:
        m = len(trace) - hw

    # copies: a view would keep the full-length arrays alive until all channels are read
    trace = trace[m - hw : m + hw].copy()
    time = time[m - hw : m + hw].copy()

    return trace, time


def get_station_data(
    evt,
    det,
    cs,
    use_MC_pulses,
    use_voltage_trace: bool = False,
    n_sampling=None,
    tolerance=300,
    single_polarization=True,
    hist_reject=True,
    all_traces=False,
    window_mode="argmax",
    reference=None,
    diagnostics=None,
):
    """
    Returns station data in a proper format

    Parameters
    ----------

    evt : Event

    det : Detector

    cs : radiotools.coordinatesystems.cstrafo

    use_MC_pulses : bool
        if true take electric field trace from sim_station

    use_voltage_trace : bool, default False
        if true use the voltage traces

    n_sampling : int
        if not None clip trace with n_sampling // 2 around np.argmax(np.abs(trace))

    tolerance: int
        tolerance in selection in histogram rejection in ns. Traces with a start time outside
        of this amount will be rejected as bad trace

    single_polarization: bool
        If true, a single dominant antenna polarization will be chosen

    hist_reject: bool
        Use histogram rejection method to reject bad traces instead of selecting all traces.
        This method can only be used in conjunction with n_sampling, as it makes a histogram of
        the start times of all traces. The bin with the largest amount of traces will be taken
        as general start time, traces that start within the specified tolerance will be selected.
        All other traces will be rejected.

    all_traces : bool
        If true, start time found using the histogram rejection. Afterwards takes n_sampling number
        of samples for all traces within event.

    window_mode : str
        "argmax" (default): the windows and selection described above.
        "geometric": see :func:`get_station_data_geometric` (voltage traces, single polarisation only);
        ``tolerance`` and ``hist_reject`` are ignored, ``all_traces=True`` raises, ``n_sampling`` and
        ``reference`` are required.

    reference : dict or None
        Only for window_mode "geometric": the reference geometry, see :func:`get_station_data_geometric`.

    diagnostics : dict or None
        Only for window_mode "geometric": if a dict is given, it is filled with the per-run diagnostics
        of :func:`get_station_data_geometric`.

    Returns
    -------

    final_traces : np.array
        If use_voltage_trace=False: the electric field traces in the vxB polarisation (takes first
        electric field stored in a station) for all stations/observers. Else: the maximum voltage
        trace per each observer.

    times : np.array
        The electric field or voltage traces time series for all stations/observers.

    pos : np.array
        Positions for all stations/observers.

    stations : np.array
        Corresponding stations with positions/selected channels
    """
    if window_mode not in ("argmax", "geometric"):
        raise ValueError(f"window_mode has to be 'argmax' or 'geometric', not '{window_mode}'")
    if window_mode == "geometric":
        if all_traces:
            raise ValueError("window_mode 'geometric' cannot be combined with all_traces=True "
                             "(all_traces needs the hist_reject bin)")
        if n_sampling is None:
            raise ValueError("window_mode 'geometric' needs n_sampling")
        if not (use_voltage_trace and single_polarization):
            raise ValueError("window_mode 'geometric' is only implemented for voltage traces with "
                             "single_polarization=True")
        if reference is None:
            raise ValueError("window_mode 'geometric' needs the reference geometry")
        return get_station_data_geometric(evt, det, n_sampling, reference, use_MC_pulses=use_MC_pulses,
                                          diagnostics=diagnostics)

    final_traces = []
    times = []
    pos = []

    x_channels = []
    x_times = []
    y_channels = []
    y_times = []
    x_pos = []
    y_pos = []
    x_stations = []
    y_stations = []

    for station in evt.get_stations():

        if use_MC_pulses:
            station = station.get_sim_station()

        if use_voltage_trace and single_polarization:
            channels_in_station = det.get_channel_ids(station.get_id())

            for i in range(0, len(channels_in_station), 2):
                x_id = channels_in_station[i]
                y_id = channels_in_station[i + 1]

                try:
                    channel_y = evt.get_station(station.get_id()).get_channel(y_id)
                    trace_y = channel_y.get_trace()
                    time_y = channel_y.get_times()

                    if n_sampling is not None:
                        trace_y, time_y = window_trace(trace_y, time_y, n_sampling)

                    y_channels.append(trace_y)
                    y_times.append(time_y)
                    channel_pos = np.array(
                        [
                            det.get_channel(station.get_id(), x_id)["ant_position_x"],
                            det.get_channel(station.get_id(), x_id)["ant_position_y"],
                            det.get_channel(station.get_id(), x_id)["ant_position_z"],
                        ]
                    )
                    y_pos.append(
                        channel_pos + det.get_absolute_position(station.get_id())
                    )
                    y_stations.append(station.get_id())
                except KeyError:
                    channel_y = None

                try:
                    channel_x = evt.get_station(station.get_id()).get_channel(x_id)
                    trace_x = channel_x.get_trace()
                    time_x = channel_x.get_times()

                    if n_sampling is not None:
                        trace_x, time_x = window_trace(trace_x, time_x, n_sampling)

                    x_channels.append(trace_x)
                    x_times.append(time_x)

                    channel_pos = np.array(
                        [
                            det.get_channel(station.get_id(), x_id)["ant_position_x"],
                            det.get_channel(station.get_id(), x_id)["ant_position_y"],
                            det.get_channel(station.get_id(), x_id)["ant_position_z"],
                        ]
                    )
                    x_pos.append(
                        channel_pos + det.get_absolute_position(station.get_id())
                    )
                    x_stations.append(station.get_id())
                except KeyError:
                    channel_x = None

        elif use_voltage_trace and not single_polarization:
            channels_in_station = det.get_channel_ids(station.get_id())

            for i in range(0, len(channels_in_station), 2):
                y_id = channels_in_station[i]
                x_id = channels_in_station[i + 1]

                try:
                    channel_y = evt.get_station(station.get_id()).get_channel(y_id)
                    trace_y = channel_y.get_trace()
                except KeyError:
                    channel_y = None

                try:
                    channel_x = evt.get_station(station.get_id()).get_channel(x_id)
                    trace_x = channel_x.get_trace()
                except KeyError:
                    channel_x = None

                if channel_x is None and channel_y is None:
                    continue
                elif channel_x is not None and channel_y is None:
                    trace_to_keep = channel_x
                    time = channel_x.get_times()
                    kept_id = x_id
                elif channel_x is None and channel_y is not None:
                    trace_to_keep = channel_y
                    time = channel_y.get_times()
                    kept_id = y_id
                else:
                    if trace_y.max() > trace_x.max():
                        trace_to_keep = trace_y
                        time = channel_y.get_times()
                        kept_id = y_id
                    else:
                        trace_to_keep = trace_x
                        time = channel_x.get_times()
                        kept_id = x_id

                if not trace_to_keep.all():
                    continue

                if n_sampling is not None:
                    trace_to_keep, time = window_trace(trace_to_keep, time, n_sampling)

                final_traces.append(trace_to_keep)
                times.append(time)

                channel_pos = np.array(
                    [
                        det.get_channel(station.get_id(), kept_id)["ant_position_x"],
                        det.get_channel(station.get_id(), kept_id)["ant_position_y"],
                        det.get_channel(station.get_id(), kept_id)["ant_position_z"],
                    ]
                )
                pos.append(channel_pos + det.get_absolute_position(station.get_id()))

        else:
            for electric_field in station.get_electric_fields():
                traces = cs.transform_to_vxB_vxvxB(
                    cs.transform_from_onsky_to_ground(electric_field.get_trace())
                )
                trace_vxB = traces[0]
                time = copy.copy(electric_field.get_times())

                if n_sampling is not None:
                    trace_vxB, time = window_trace(trace_vxB, time, n_sampling)

                final_traces.append(trace_vxB)
                times.append(time)
                """
                Break is used for the neutrino detection, which uses a different
                definition of a station, for LOFAR data where station consist of 
                multiple antannae where we want the efield from, remove it. From this
                adjustments are also made for the station positions.
                """
                pos.append(
                    electric_field.get_position()
                    + det.get_absolute_position(station.get_id())
                )
                # break  # just take the first efield. TODO: Improve this

    # pos.append(det.get_absolute_position(station.get_id()))
    if use_voltage_trace:
        # Pad length of inhomogeneaus arrays before np.array'ing them
        max_len = np.max([arr.shape[0] for arr in x_channels])
        x_channels = np.array(
            [np.pad(channel, (0, max_len - channel.shape[0])) for channel in x_channels]
        )
        y_channels = np.array(
            [np.pad(channel, (0, max_len - channel.shape[0])) for channel in y_channels]
        )
    else:
        max_len = np.max([len(trace) for trace in final_traces])
        final_traces = np.array(
            [np.pad(channel, (0, max_len - channel.shape[0])) for channel in final_traces]
        )
        times = np.array(
            [np.pad(channel, (0, max_len - channel.shape[0])) for channel in times]
        )


    if use_voltage_trace and single_polarization:
        if x_channels.max(axis=1).mean() > y_channels.max(axis=1).mean():
            final_traces = x_channels
            times = np.array(
                [
                    np.pad(channel, (0, max_len - channel.shape[0]))
                    for channel in x_times
                ]
            )
            pos = np.array(x_pos)
            stations = np.array(x_stations)
        else:
            final_traces = y_channels
            times = np.array(
                [
                    np.pad(channel, (0, max_len - channel.shape[0]))
                    for channel in y_times
                ]
            )
            pos = np.array(y_pos)
            stations = np.array(y_stations)
    else:
        final_traces = np.array(final_traces)
        times = np.array(times)
        pos = np.array(pos)

    if hist_reject:
        hist, edges = np.histogram(times[:, 0], bins=1000)
        selection = edges[hist.argmax()]
        mask = (times[:, 0] > selection - tolerance) & (
            times[:, 0] < selection + tolerance
        )
        times, final_traces, pos = times[mask], final_traces[mask], pos[mask]

    if all_traces:  # Takes all traces at start time instead of subset
        full_traces, full_times, pos, stations = get_station_data(
            evt,
            det,
            None,
            False,
            True,
            None,
            single_polarization=True,
            hist_reject=False,
            all_traces=False,
        )
        select_from = np.argwhere(full_times[0] > selection)[0][0]
        final_traces, times = (
            full_traces[:, select_from : select_from + n_sampling],
            full_times[:, select_from : select_from + n_sampling],
        )

    if single_polarization:
        return final_traces, times, pos, stations
    else:
        return final_traces, times, pos, None


GEOMETRIC_WINDOW_DATA_GRID = 5 * units.ns  # window starts are rounded to LOFAR's 200 MHz sampling grid


def get_station_data_geometric(evt, det, n_sampling, reference, use_MC_pulses=False, diagnostics=None,
                               search_half_width=1000 * units.ns, t0_sampling_interval=1.25 * units.ns):
    """
    Returns station data (voltage traces, single polarisation) in windows placed at the expected
    arrival time of the pulse instead of around the maximum of each trace (window_mode "geometric").

    1. The polarisation is chosen as by :func:`get_station_data`: the one with the larger mean of the
       maxima of the windows around the trace maxima (``window_trace``).
    2. All-zero traces of that polarisation are skipped (and counted).
    3. Reference point: ``reference["depth"]`` (default 650 g/cm^2) on the reference axis; delays
       tau_i = :func:`NuRadioReco.utilities.interferometry.get_time_shifts_rit` from it to each antenna.
    4. T0: time of the peak of the Hilbert envelope of the beamformed sum of the full traces towards
       that point (:class:`NuRadioReco.utilities.interferometry.FrequencyDomainBeamformer`, ``reference["passband"]``,
       output on a ``t0_sampling_interval`` grid), searched within +- ``search_half_width`` of the seed
       median_i(time of max|trace_i| - tau_i).
    5. Window: ``n_sampling`` samples centred on T0 + tau_i, start rounded to the 5 ns data grid,
       clamped to the trace (clamps are counted). All traces must have the same length.

    No histogram rejection is applied.

    Parameters
    ----------
    evt : Event

    det : Detector

    n_sampling : int
        Window length in samples

    reference : dict
        "core" (array(3,), z = observation level), "axis" (array(3,), unit vector pointing to the
        source), "atmosphere" (radiotools ``Atmosphere``, for ``get_distance_xmax_geometric``),
        "refractivity_table" (radiotools ``RefractivityTable``), "passband" (tuple of float) and
        optionally "depth" (slant depth of the reference point in g/cm^2, no units; default 650).

    use_MC_pulses : bool
        As in :func:`get_station_data` (selects the station object; the traces are the channels of
        ``evt``'s station in both cases)

    diagnostics : dict or None
        If a dict is given, it is filled with: "window_mode", "polarization", "channel_ids",
        "stations", "n_used", "n_zero_skipped", "n_clamped", "window_start" (times of the first
        window samples), "t0", "seed", "t0_minus_seed", "peak_inside_search", "reference_point".

    search_half_width : float
        Half width of the T0 search around the seed (Default: 1 us)

    t0_sampling_interval : float
        Output sampling interval of the beamformed trace used to find T0 (Default: 1.25 ns)

    Returns
    -------
    traces, times, positions, stations : np.array
        As :func:`get_station_data` with single_polarization=True
    """
    pairs = {"x": [], "y": []}  # (station id, channel id, trace, times, position)
    for station in evt.get_stations():
        if use_MC_pulses:
            station = station.get_sim_station()
        station_id = station.get_id()
        channels_in_station = det.get_channel_ids(station_id)
        for i in range(0, len(channels_in_station), 2):
            x_id = channels_in_station[i]
            y_id = channels_in_station[i + 1]
            channel_pos = np.array([
                det.get_channel(station_id, x_id)["ant_position_x"],
                det.get_channel(station_id, x_id)["ant_position_y"],
                det.get_channel(station_id, x_id)["ant_position_z"],
            ]) + det.get_absolute_position(station_id)
            for pol, channel_id in (("y", y_id), ("x", x_id)):
                try:
                    channel = evt.get_station(station_id).get_channel(channel_id)
                except KeyError:
                    continue
                pairs[pol].append((station_id, channel_id, channel.get_trace(), channel.get_times(), channel_pos))

    # 1. polarisation as in get_station_data: mean of the maxima of the argmax windows
    window_max_mean = {}
    for pol in ("x", "y"):
        windows = [window_trace(trace, time, n_sampling)[0] for _, _, trace, time, _ in pairs[pol]]
        length = max(len(w) for w in windows)
        window_max_mean[pol] = np.array([np.pad(w, (0, length - len(w))) for w in windows]).max(axis=1).mean()
    polarization = "x" if window_max_mean["x"] > window_max_mean["y"] else "y"

    # 2. skip all-zero traces
    channels = [c for c in pairs[polarization] if np.any(c[2])]
    n_zero = len(pairs[polarization]) - len(channels)
    lengths = {len(c[2]) for c in channels}
    if len(lengths) != 1:
        raise ValueError(f"window_mode 'geometric' needs traces of equal length, found lengths {sorted(lengths)}")
    traces = np.array([c[2] for c in channels])
    times = np.array([c[3] for c in channels])
    positions = np.array([c[4] for c in channels])
    stations = np.array([c[0] for c in channels])
    dt = times[0, 1] - times[0, 0]
    ratio = int(round(GEOMETRIC_WINDOW_DATA_GRID / dt))
    if n_sampling > traces.shape[1]:
        raise ValueError(f"n_sampling ({n_sampling}) is longer than the traces ({traces.shape[1]} samples)")

    # 3. reference point and delays
    core = np.asarray(reference["core"], dtype=float)
    axis = np.asarray(reference["axis"], dtype=float)
    zenith = np.arccos(axis[2])
    dist = reference["atmosphere"].get_distance_xmax_geometric(
        zenith, reference.get("depth", 650.0), observation_level=core[-1])
    point = axis * dist + core
    tau = interferometry.get_time_shifts_rit(point, positions, reference["refractivity_table"])

    # 4. T0 from the beamformed envelope, searched around the seed
    rows = np.arange(len(traces))
    seed = float(np.median(times[rows, np.argmax(np.abs(traces), axis=1)] - tau))
    beamformer = interferometry.FrequencyDomainBeamformer(
        traces, times, lambda targets: np.atleast_2d(tau), passband=reference["passband"],
        output_sampling_interval=t0_sampling_interval)
    analytic, t_first = beamformer.analytic_sum_traces(np.zeros((1, 3)))
    envelope = np.abs(analytic[0])
    t_beam = t_first[0] + np.arange(len(envelope)) * beamformer.sampling_interval
    in_search = np.abs(t_beam - seed) <= search_half_width
    k = np.argmax(np.where(in_search, envelope, -1))
    t0 = float(t_beam[k])

    # 5. windows centred on the expected arrival times
    t_expected = t0 + tau
    span = n_sampling * dt
    starts = np.round((t_expected - span / 2 - times[:, 0]) / GEOMETRIC_WINDOW_DATA_GRID).astype(int) * ratio
    clamped = (starts < 0) | (starts + n_sampling > traces.shape[1])
    starts = np.clip(starts, 0, traces.shape[1] - n_sampling)
    idx = starts[:, None] + np.arange(n_sampling)[None, :]
    out_traces, out_times = traces[rows[:, None], idx], times[rows[:, None], idx]

    if n_zero or clamped.any():
        logger.info(f"geometric windows: {n_zero} all-zero traces skipped, {int(clamped.sum())} windows clamped")
    if diagnostics is not None:
        diagnostics.update(
            window_mode="geometric", polarization=polarization, channel_ids=[int(c[1]) for c in channels],
            stations=[int(c[0]) for c in channels], n_used=len(channels), n_zero_skipped=int(n_zero),
            n_clamped=int(clamped.sum()), window_start=out_times[:, 0].tolist(), t0=t0, seed=seed,
            t0_minus_seed=t0 - seed, peak_inside_search=bool(in_search[k]), reference_point=point.tolist())
    return out_traces, out_times, positions, stations


def window_trace(trace: np.ndarray, time: np.ndarray, n_sampling: int):
    """Samples trace around its peak with n_samples corresponding
    to n_sampling

    Args:
        trace (np.ndarray): trace to window
        time (np.ndarray): timeseries to window
        n_sampling (int): n_samples to window with

    Returns:
        trace: windowed trace
        time: windowed timeseries
    """
    hw = n_sampling // 2
    m = np.argmax(np.abs(trace))

    if m < hw:
        m = hw
    if m > len(trace) - hw:
        m = len(trace) - hw

    # copies: a view would keep the full-length arrays alive until all channels are read
    trace = trace[m - hw : m + hw].copy()
    time = time[m - hw : m + hw].copy()

    return trace, time


def plot_lateral_cross_section(xs, ys, signals, mc_pos=None, fname=None, title=None):
    """
    Plot the lateral distribution of the beamformed singal (in the vxB, vxvxB directions).

    Parameters
    ----------

    xs : np.array
        Positions on x-axis (vxB) at which the signal is sampled (on a 2d grid)

    ys : np.array
        Positions on y-axis (vxvxB) at which the signal is sampled (on a 2d grid)

    signals : np.array
        Signals sampled on the 2d grid defined by xs and ys.

    mc_pos : np.array(2,)
        Intersection of the (MC-)axis with the "slice" of the lateral distribution plotted.

    fname : str
        Name of the figure. If given the figure is saved, if fname is None the fiture is shown.

    title : str
        Title of the figure (Default: None)
    """

    yy, xx = np.meshgrid(ys, xs)

    fig, ax = plt.subplots(1)
    pcm = ax.pcolormesh(xx, yy, signals, shading="gouraud")
    ax.plot(xx, yy, "ko", markersize=3)
    cbi = plt.colorbar(pcm, pad=0.02)
    cbi.set_label(r"$f_{B_{j}}$ / eV$\,$m$^{-2}$")

    idx = np.argmax(signals)
    xfound = xs[int(idx // len(ys))]
    yfound = ys[int(idx % len(ys))]

    ax.plot(
        xfound,
        yfound,
        ls=None,
        marker="o",
        color="C1",
        markersize=10,
        label="found maximum",
    )
    if mc_pos is not None:
        ax.plot(
            mc_pos[0],
            mc_pos[1],
            ls=None,
            marker="*",
            color="r",
            markersize=10,
            label=r"intersection with $\hat{a}_\mathrm{MC}$",
        )

    ax.legend()
    ax.set_ylabel(r"$\vec{v} \times \vec{v} \times \vec{B}$ / m")
    ax.set_xlabel(r"$\vec{v} \times \vec{B}$ / m")
    if title is not None:
        ax.set_title(title)  # r"slant depth = %d g / cm$^2$" % depth)

    plt.tight_layout()
    if fname is not None:
        # "rit_xy_%d_%d_%s.png" % (depth, iloop, args.label))
        plt.savefig(fname)
    else:
        plt.show()
