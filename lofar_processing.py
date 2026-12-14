import os
import logging
import pipeline
import re
import shutil

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pickle as pkl

from pathlib import Path
from astropy.time import Time
from typing import Literal
from scipy.signal import hilbert

import NuRadioReco.modules.eventTypeIdentifier
from NuRadioReco.utilities import units
from NuRadioReco.detector import detector
from NuRadioReco.modules.io.LOFAR.readLOFARData import LOFAR_event_id_to_unix
from NuRadioReco.modules.io.LOFAR import readLOFARData
from NuRadioReco.modules import (
    channelBandPassFilter,
    voltageToEfieldConverter,
    channelResampler,
)
from NuRadioReco.modules.io.eventWriter import eventWriter
from NuRadioReco.framework.parameters import showerParameters as shp
from NuRadioReco.framework.parameters import stationParameters as stnp
from NuRadioReco.modules.LOFAR import (
    stationRFIFilter,
    stationGalacticCalibrator,
    stationPulseFinder,
    planeWaveDirectionFitter_LOFAR,
)
from NuRadioReco.modules.LOFAR.beacon_cal import beacon_in_memory as bim
from NuRadioReco.modules.LOFAR.beacon_cal import lofar_beacon_calibration as lbc
from NuRadioReco.modules.efieldRadioInterferometricReconstruction import (
    efieldInterferometricDepthReco,
    efieldInterferometricAxisReco,
)

LOFAR_PATH = (
    "/vol/astro5/lofar/tgottmer/NuRadioMC/NuRadioReco/detector/LOFAR/LOFAR.json"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(processName)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def get_sim_files(
    df: pd.DataFrame, files: Literal["all", "sample", "match"], n_sims: int = None
) -> dict:
    """Gets closes simulation files based on x_max of the associated
    LOFAR data file.

    Args:
        df (pd.DataFrame): DataFrame containing info about the lofar data files
        files (str): all for all sims, match for only the matching sim

    Returns:
        dict: contains hdf5 and long filepaths to closest matching simulation
            per event_id.
    """
    final_files = {}

    for i, series in df.iterrows():
        event_id = int(series["event_id"])
        x_max = series["xreco"]
        if files == "all" or files == "match":
            hdf5, long = pipeline.get_filepaths([event_id])
        elif files == "sample":
            hdf5, long = pipeline.get_filepaths([event_id], n_sims)
        diff_x_max = 1e3

        if files == "match":
            for fp_5, fp_long in zip(hdf5, long):
                try:
                    with open(fp_long) as f:
                        first_line = f.readline()
                except FileNotFoundError:
                    continue

                try:
                    rows_to_read = int(re.search(r"\d+", first_line).group())
                except AttributeError:
                    continue

                df = pd.read_table(
                    fp_long, header=1, sep=r"\s+", nrows=rows_to_read, index_col=0
                )
                sim_x_max = df["CHARGED"].idxmax()
                diff = abs(sim_x_max - x_max)

                if diff < diff_x_max:
                    closest_sim_files = [fp_5, fp_long]
                    diff_x_max = diff

            final_files[event_id] = closest_sim_files
        else:
            final_files[event_id] = (hdf5, long)

    return final_files


def snr_and_noise(event, t_expected, n_noise=16384, search=50.0, guard=300.0, edge_frac=0.1,
                  robust=False):
    """SNR per channel and a noise block per channel from one common window.
 
    t_expected : expected pulse time in ns, per channel ({cid: t}) or one number for the event.
                 With one number, widen `search` to cover the arrival spread across the array
                 (several hundred ns at larger zenith angles).
    The window ends `guard` ns before the earliest pulse peak in the event and has n_noise
    samples; if the trace is too short it is shortened (with a printed note).
    Returns
      snr   : {cid: (snr, envelope_peak, noise_rms)}
      noise : {cid: block (n samples, mean removed)}
      info  : {"t_start", "dt", "n", "max_misalignment_ns"}
    """
    ch = {c: (np.asarray(v["time"], float), np.asarray(v["trace"], float)) for c, v in event.items()}
    t_pk, env_pk = {}, {}
    for c, (t, v) in ch.items():
        env = np.abs(hilbert(v))
        te = t_expected[c] if isinstance(t_expected, dict) else t_expected
        near = np.flatnonzero(np.abs(t - te) <= search)
        k = near[np.argmax(env[near])]
        t_pk[c], env_pk[c] = t[k], env[k]
    dt = np.median(np.diff(next(iter(ch.values()))[0]))
    t_end = min(t_pk.values()) - guard
    t_first = max(t[0] + edge_frac * (t[-1] - t[0]) for t, _ in ch.values())   # after the edge taper
    n = min(n_noise, int((t_end - t_first) // dt))
    if n < 2000:
        raise ValueError(f"only {n} pulse-free samples before the pulse; lower guard or edge_frac")
    if n < n_noise:
        print(f"note: noise window shortened to {n} samples")
    t_start = t_end - n * dt
    noise, snr, mis = {}, {}, []
    for c, (t, v) in ch.items():
        i0 = int(np.searchsorted(t, t_start))
        mis.append(abs(t[i0] - t_start))
        x = v[i0:i0 + n] - v[i0:i0 + n].mean()
        rms = 1.4826 * np.median(np.abs(x)) if robust else np.sqrt(np.mean(x ** 2))
        noise[c], snr[c] = x, (env_pk[c] / rms, env_pk[c], rms)
    spread = float(np.max(mis) - np.min(mis))
    if spread > 0.05 * dt:
        print(f"note: channel time axes differ by up to {spread:.2f} ns within a sample; "
              "the blocks are aligned to the nearest sample")
    return snr, noise, {"t_start": t_start, "dt": dt, "n": n, "max_misalignment_ns": spread}


def lofar_data_processing(
    df: pd.DataFrame,
    output_dir: Path,
    sim_files: dict,
    snr: float,
    write_out: bool = False,
    use_simulations: bool = True,
    station_set: list = [
        "CS002",
        "CS003",
        "CS004",
        "CS005",
        "CS006",
        "CS007",
    ],
) -> None:
    det = detector.Detector(LOFAR_PATH, source="json", antenna_by_depth=False)
    reader = readLOFARData.readLOFARData(restricted_station_set=station_set)
    eventTypeIdentifier = NuRadioReco.modules.eventTypeIdentifier.eventTypeIdentifier()
    rfi_filter = stationRFIFilter.stationRFIFilter()
    bandpass_filter = channelBandPassFilter.channelBandPassFilter()
    calibrator = stationGalacticCalibrator.stationGalacticCalibrator()
    pulse_finder = stationPulseFinder.stationPulseFinder()
    event_writer = eventWriter()
    resampler = channelResampler.channelResampler()

    sim_id = 0
    diagnostic_dir = output_dir / "diagnostic_plots"
    nur_dir = output_dir / "nur"
    py_dir = output_dir / "python_files"
    timing_dir = output_dir / "timing"
    data_dict = {}

    interferometric_depth_module = efieldInterferometricDepthReco()
    interferometric_depth_module.begin(debug=True, sampling_interval=pipeline.RIT_SAMPLING_INTERVAL)
    axis_reco = efieldInterferometricAxisReco()
    axis_reco.begin(debug=False, sampling_interval=pipeline.RIT_SAMPLING_INTERVAL)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(output_dir.parent / "logs", exist_ok=True)
    os.makedirs(diagnostic_dir, exist_ok=True)
    os.makedirs(nur_dir, exist_ok=True)
    os.makedirs(output_dir / "pickle", exist_ok=True)
    os.makedirs(py_dir, exist_ok=True)
    os.makedirs(timing_dir, exist_ok=True)

    # Copy relevant pythoon files containing all parameters as i forget
    shutil.copy("NuRadioMC/gen_data.py", py_dir)
    shutil.copy("NuRadioMC/gen_data.sh", py_dir)
    shutil.copy("NuRadioMC/gen_lofar_data.py", py_dir)
    shutil.copy("NuRadioMC/lofar_processing.py", py_dir)
    shutil.copy("NuRadioMC/pipeline.py", py_dir)
    shutil.copy(
        "NuRadioMC/NuRadioReco/modules/efieldRadioInterferometricReconstruction.py",
        py_dir,
    )

    for i, series in df.iterrows():
        event_id = series.at["event_id"]
        logger.info(f"Reading {event_id}")
        det.update(Time(LOFAR_event_id_to_unix(event_id), format="unix"))

        try:
            reader.begin(event_id, logger_level=logging.INFO)
        except FileNotFoundError:
            logger.warning(f"Couldn't find file for {event_id}")
            reader = readLOFARData.readLOFARData(
                restricted_station_set=station_set,
            )
            continue
        except ValueError:
            logger.warning(f"Error during reading of event {event_id}")
            reader = readLOFARData.readLOFARData(restricted_station_set=station_set)
            continue

        # Get dirty long traces for timing calibration
        dirty_evt = next(reader.run(det, trace_length=262144))
        dirty_trace_dict = {}
        for station_id in dirty_evt.get_station_ids():
            for channel_id in dirty_evt.get_station(station_id).get_channel_ids():
                channel = dirty_evt.get_station(station_id).get_channel(channel_id)
                dirty_trace_dict[channel_id] = {
                    "trace": channel.get_trace().astype(np.float16),
                    "time": channel.get_times().astype(np.float32),
                }
        del dirty_evt

        evt = next(reader.run(det))

        eventTypeIdentifier.begin()
        for station in evt.get_stations():
            eventTypeIdentifier.run(
                evt, station, mode="forced", forced_event_type="cosmic_ray"
            )

        logger.info("Cleaning RFI...")
        # Apply RFI cleaning and bandpass filters
        rfi_filter.begin(reader=reader, rfi_cleaning_trace_length=8192)
        rfi_filter.run(evt)
        rfi_filter.end()

        logger.info("Bandpassing...")
        for station in evt.get_stations():
            bandpass_filter.run(
                evt,
                station,
                det,
                passband=[30 * units.MHz, 80 * units.MHz],
                filter_type="gaussian_tapered",
                roll_width=2.5 * units.MHz,
            )
            bandpass_filter.run(
                evt,
                station,
                det,
                passband=[30 * units.MHz, 80 * units.MHz],
                filter_type="hann_tapered",
                half_hann_percent=0.1,
            )

        logger.info("Calibrating")
        # Calibrate the traces based on Galactic noise
        calibrator.begin()
        calibrator.run(evt, det)
        calibrator.end()

        logger.info("Finding pulses...")
        # Find stations with significant pulse and corresponding good channels in those stations
        pulse_finder.begin()
        pulse_finder.run(evt, det)
        pulse_finder.end()
        event_dict = {}
        for station in evt.get_stations():
            for ch in station.iter_channels():
                event_dict[ch.get_id()] = {"trace": ch.get_trace(), "time": ch.get_times()}
        snrs, noise_blocks, info = snr_and_noise(event_dict, next(iter(event_dict.values()))["time"][32768], search=1e4)
        ch_params = {"snrs": snrs, "noise": noise_blocks, "info": info,
                     "energy_best": float(series.at["energy"])}  # eV, for pipeline.SIM_AMPLITUDE
        
        # Upsample to 0.4 GHz
        # logger.info("Resampling...")
        # resampler.begin()
        # for station in evt.get_stations():
        #     resampler.run(evt, station, det, sampling_rate=0.8 * units.GHz)
        # resampler.end()

        clean_trace_dict = {}
        for station_id in evt.get_station_ids():
            for channel_id in evt.get_station(station_id).get_channel_ids():
                channel = evt.get_station(station_id).get_channel(channel_id)
                clean_trace_dict[channel_id] = {
                    "trace": channel.get_trace(),
                    "time": channel.get_times(),
                }

        evt.get_first_shower().set_parameter(shp.azimuth, series.at["azimuth"])
        evt.get_first_shower().set_parameter(shp.zenith, series.at["zenith"])
        evt.get_first_shower().set_parameter(
            shp.core, [series.at["core_x"], series.at["core_y"], 7.6]
        )
        evt.get_first_shower().set_parameter(shp.atmospheric_model, np.int64(1))
        evt.get_first_shower().set_parameter(
            shp.refractive_index_at_ground, np.float64(1.000292)
        )
        evt.get_first_shower().set_parameter(
            shp.shower_maximum, series.at["xreco"] * (units.g / units.cm2)
        )
        evt.get_first_shower().get_parameters()
        if write_out:
            event_writer.begin(str(nur_dir / f"{event_id}.nur"))
            event_writer.run(evt)

        logger.info("Timing calibration...")
        with open("/vol/astro5/lofar/tgottmer/test_traces/positions.pkl", "rb") as file:
            positions = pkl.load(file)

        # Best-known shower core of THIS event, (x, y) in metres, in the same frame as positions[c]["json"]
        core = (series.at["core_x"], series.at["core_y"])

        cal, corr, notes = bim.calibrate(
            clean_trace_dict, dirty_trace_dict, positions, core=core
        )
        calibrated = lbc.apply_corrections(clean_trace_dict, corr)
        calibrated = {
            c: v for c, v in calibrated.items() if corr.get(str(c), (0.0, 1))[1] != 0
        }

        with open(timing_dir / f"cal_{event_id}.pkl", "wb") as file:
            pkl.dump(cal, file)
        with open(timing_dir / f"corr_{event_id}.pkl", "wb") as file:
            pkl.dump(corr, file)
        with open(timing_dir / f"notes_{event_id}.pkl", "wb") as file:
            pkl.dump(notes, file)

        # Make timing calibrated event (unchanged)
        for station_id in evt.get_station_ids():
            station = evt.get_station(station_id)
            for channel_id in station.get_channel_ids():
                if channel_id not in calibrated:
                    station.remove_channel(channel_id)
                else:
                    station.get_channel(channel_id).set_trace(
                        calibrated[channel_id]["trace"], sampling_rate="same"
                    )
 

        logger.info("Cutting on Cherenkov radius...")
        evt = pipeline.apply_cut(
            evt, 
            det, 
            "Cherenkov_data", 
            radius=1.5, 
            xmax=650, 
            zenith=series.at["zenith"],
            core=[series.at["core_x"], series.at["core_y"]]
        )

        try:
            logger.info("Running axis interferometry...")
            axis_reco.run(
                evt,
                det,
                use_MC_geometry=False,
                use_MC_pulses=False,
                use_voltage_traces=True,
                n_samples=pipeline.AXIS_N_SAMPLES,
                cross_section_size=200,
                cross_section_spacing=[10, 10, 10, 10, 10, 10],
                depths=[400, 500, 600, 700, 800, 900],
                bootstrap=True,
                single_polarization=True,
                hist_reject=True,
                all_traces=False,
                window_mode=pipeline.RIT_WINDOW_MODE,
            )

            logger.info("Running depth interferometry...")
            interferometric_depth_module.run(
                evt,
                det,
                use_MC_geometry=False,
                use_MC_pulses=False,
                use_voltage_traces=True,
                n_samples=pipeline.DEPTH_N_SAMPLES,
                use_interferometric_axis=True,
                single_polarization=True,
                hist_reject=True,
                all_traces=False,
                window_mode=pipeline.RIT_WINDOW_MODE,
            )
        except Exception as err:
            logger.exception(f"Failed interferometry for {event_id}, traceback: {err}")

        try:
            data_dict[event_id] = evt.get_first_shower().get_parameters()
        except KeyError:
            data_dict[event_id] = {}
            data_dict[event_id] = evt.get_first_shower().get_parameters()

        try:
            data_dict[f"{event_id}_axis_cov"] = axis_reco._axis_pcov
            data_dict[f"{event_id}_depth_cov"] = (
                interferometric_depth_module._peak_fit_pcov
            )
            long_profile_plot = interferometric_depth_module._long_profile_plot
            init_sum_trace = interferometric_depth_module._initial_sum_trace
            # final_sum_trace = interferometric_depth_module._final_sum_trace commented out as this causes errors if interferometry has failed

            long_profile_plot.suptitle(f"Longitudonal profile ID {event_id} {sim_id}")
            init_sum_trace.suptitle(f"Initial sum trace ID {event_id} {sim_id}")
            # final_sum_trace.suptitle(f"Final sum trace ID {event_id} {sim_id}")

            long_profile_plot.savefig(output_dir / f"{event_id}_{sim_id}.png")
            init_sum_trace.savefig(
                diagnostic_dir / f"init_sum_trace_{event_id}_{sim_id}.png"
            )
            # final_sum_trace.savefig(
            #     diagnostic_dir / f"final_sum_trace_{event_id}_{sim_id}.png"
            # )
            plt.close(long_profile_plot)
            plt.close(init_sum_trace)
            # plt.close(final_sum_trace)
        except AttributeError:
            logger.info(f"Wasn't able to store covariances and/or profiles for event {event_id}")

        logger.info(f"Dumping event -- Last event {event_id}")
        with open(
            output_dir / "pickle" / f"data_dump_{event_id}.pkl",
            "wb",
        ) as f:
            pkl.dump(data_dict, f)

        data_dict = {}


        if use_simulations:
            logger.info("Generating simulation data...")
            pipeline.generate_data(
                sim_files[event_id][0],
                sim_files[event_id][1],
                output_dir.parents[0] / "sim",
                [2, 3, 4, 5, 6, 7],
                core_position=[series.at["core_x"], series.at["core_y"]],
                snr_cut=snr,
                timing_jitter=None,
                add_noise=True,
                ch_params=ch_params,
            )
    interferometric_depth_module.end()
