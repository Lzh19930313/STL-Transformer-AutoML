# STL–Transformer–AutoML for regional groundwater depth estimation

Companion repository for *A data-driven framework for regional groundwater depth estimation under limited monitoring conditions*.

**Draft status.** This starter contains a synthetic input generator and a check of the temporal partitions. The research scripts, optimized TPOT pipelines and final model configurations are pending verification. The example below checks the time windows only.

## Study design

The study estimates monthly regional groundwater depth (RGWD) using historical regional observations and measurements from two fixed monitoring wells in each basin. The first stage models the trend, seasonal and residual components separately. The second stage uses contemporaneous well measurements to calibrate the preliminary estimate for each target month. This step requires the two measurements for that month.

## Run the synthetic example

Use Python 3.10 or later. Both example scripts use only the Python standard library. Run these commands from the directory containing this README.

    python make_synthetic_example.py
    python check_windows.py

The first command creates synthetic_rgwd.csv for a fictitious basin. It will not overwrite an existing file. The second command checks the dates and counts of the input and target windows. The output should match the table below. The check performs no model fitting or evaluation.

| Scenario | Training period | Test period | Training months | Input months | Output months | Training pairs per component |
|---|---|---|---:|---:|---:|---:|
| T1 | Jan 2010–Dec 2023 | Jan 2024–May 2025 | 168 | 12 | 17 | 140 |
| T2 | Jan 2010–Dec 2022 | Jan 2023–May 2025 | 156 | 12 | 29 | 116 |
| T3 | Jan 2010–Dec 2021 | Jan 2022–May 2025 | 144 | 12 | 41 | 92 |

For a training period of n months and an output length of H months, each training pair uses 12 consecutive months as input and the next H months as targets. The window advances one month at a time and yields n − 12 − H + 1 overlapping pairs. At inference, the final 12 training months are the input for all H outputs.

## Example data dictionary

Each row represents a month in chronological order. Depth is measured in metres.

| Field | Description |
|---|---|
| year | Calendar year |
| month | Calendar month, 1 through 12 |
| GWDmax | Groundwater depth at the deeper of two fixed example wells |
| GWDmin | Groundwater depth at the shallower of two fixed example wells |
| RGWD | Synthetic regional groundwater depth |

## Data availability

The authors have not obtained permission to redistribute the original groundwater monitoring data. The example uses mathematical functions and artificial noise. It contains no original records. Reproducing the numerical results reported in the paper requires authorized access to the original monitoring data.
