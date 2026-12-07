import logging
import lofar_processing
import multiprocessing
import pipeline
import argparse

import pickle as pkl
import pandas as pd
import numpy as np

from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

TITLE = "bias/data-noise"
OUTPUT_DIR = Path(f"analysis/{TITLE}/data")
NUM_THREADS = 4
SNR = 5
event_ids = [
    232403880,
    160673071,
    207593143,
    242669237,
    219052349,
    121086557,
    265652112,
    229844746,
    181115064,
    133264362,
    161112298
]

station_set = ["CS002", "CS003", "CS004", "CS005", "CS006", "CS007",
            #    "CS001", "CS011", "CS013", "CS017",  # Non-superterp stations within r < 500m km of center
]

logger.info(f"Starting {TITLE} with SNR {SNR}")

def processing_wrapper(df_chunk):
    """Wrapper for the lofar_data_processing function to
    make the pipeline usable for multiprocessing.

    Args:
        df_chunk (pd.DataFrame): chunk of dataframe with events to analyse
    """
    sim_files = lofar_processing.get_sim_files(df_chunk, "all", 15)
    lofar_processing.lofar_data_processing(df_chunk, OUTPUT_DIR, sim_files, SNR, station_set=station_set, use_simulations=True)


with open("/vol/astro5/lofar/tgottmer/old_analysis/xmax_statistics_PAPER_2021.dat", "rb") as f:
    data = pkl.load(f, encoding="latin1")

df = pd.DataFrame.from_dict(data["events_passed_all"])
df.columns = [
    "event_id",
    "zenith",
    "azimuth",
    "core_x",
    "core_y",
    "d_ratio",
    "p_ratio",
    "energy",
    "xreco",
    "xreco_radio_only",
    "sigma_x",
    "sigma_e",
    "sigma_logE_radio",
    "std_core",
    "sigma_x_combined",
    "sigme_e_combined",
    "std_core_combined",
    17,
    18,
    19,
    "p_passed",
    "r_passed",
    "q_passed",
    "combchi2",
    "radiochi2",
    "nof_stations",
    "median_SNR",
    27,
    28,
]

parser = argparse.ArgumentParser()
parser.add_argument("--chunk_id", type=int, help="Chunk to use from dataframe")
args = parser.parse_args()

chunk_id = args.chunk_id
filtered_df = df.loc[df["std_core"] < 10]
# filtered_df = df.loc[df["event_id"].isin(event_ids)]
df_splits = np.array_split(filtered_df, NUM_THREADS)

processing_wrapper(df_splits[chunk_id])
# pool = multiprocessing.Pool(NUM_THREADS)
# pool.map(processing_wrapper, df_splits)
