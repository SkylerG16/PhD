# TITLE
# StepsTwoThreeMonthly.py
# TITLE

# This script runs PyFLEXTRKR Steps 2 and 3 for a user-defined month.
# It runs the tracking period from the first scan of the month through to
# the last scan of the first day of the NEXT month, then trims the output
# sparse netCDF to remove any tracks that only appear on that overflow day.
# This ensures no track overlap between adjacent monthly outputs.

import sys
sys.path.append('/home/563/sg3241/Notebooks/PhD/CustomFunctions')
sys.path.append('/home/563/sg3241/Notebooks')
sys.path.insert(0, '/scratch/v46/sg3241/tmp/PyFLEXTRKR/')
from CustomFunctions1 import *

import logging
logging.basicConfig(level=logging.INFO)
logging.getLogger('pyflextrkr').setLevel(logging.ERROR)

from pyflextrkr.gettracks import gettracknumbers
from pyflextrkr.trackstats_driver import trackstats_driver

import os
import glob
import shutil
import argparse
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime, timedelta
from calendar import monthrange

# =============================================================================
# GRAB VARIABLES FROM SHELL SCRIPT
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--radar_id', type=str)
parser.add_argument('--year',     type=int)
parser.add_argument('--month',    type=int)
args = parser.parse_args()

RadarIDno             = args.radar_id
RadarYear             = args.year
RadarMonth            = args.month
TrackingVersionOption = 5

# =============================================================================
# DERIVED DATES
# =============================================================================
# Period runs from Day 1 of the chosen month through to Day 1 of the next month
# (to catch tracks that straddle the midnight at the end of the month)
PeriodStart = datetime(RadarYear, RadarMonth, 1, 0, 0, 0)

# First day of next month
if RadarMonth == 12:
    NextMonthYear  = RadarYear + 1
    NextMonthMonth = 1
else:
    NextMonthYear  = RadarYear
    NextMonthMonth = RadarMonth + 1

OverflowDate = datetime(NextMonthYear, NextMonthMonth, 1, 0, 0, 0)
PeriodEnd    = datetime(NextMonthYear, NextMonthMonth, 1, 23, 59, 59)

MonthLabel = f'{str(RadarYear).zfill(4)}{str(RadarMonth).zfill(2)}'

# =============================================================================
# PATHS  — unique per radar+month so parallel jobs never collide
# =============================================================================
BasePath    = f'/scratch/v46/sg3241/tmp/PyFLEXTRKRnetCDFs/V{TrackingVersionOption}/QCgrid/Radar{RadarIDno}/'
StagingPath = os.path.join(BasePath, f'Staging_{RadarIDno}_{MonthLabel}') + '/'
OutputPath  = os.path.join(BasePath, f'TrackingPeriods/{MonthLabel}/')
StatsPath   = os.path.join(OutputPath, 'Stats/')

os.makedirs(StagingPath, exist_ok=True)
os.makedirs(StatsPath,   exist_ok=True)

print(f"Radar:        {RadarIDno}")
print(f"Month:        {MonthLabel}")
print(f"Period:       {PeriodStart} --> {PeriodEnd}")
print(f"Staging path: {StagingPath}")
print(f"Output path:  {OutputPath}")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def datetime_from_cellidfile(filepath):
    basename = os.path.basename(filepath)
    parts    = basename.replace('.nc', '').split('_')
    return pd.Timestamp(f"{parts[1]} {parts[2][:2]}:{parts[2][2:4]}:{parts[2][4:6]}")

def datetime_from_trackfile(filepath):
    basename = os.path.basename(filepath)
    parts    = basename.replace('.nc', '').split('_')
    return pd.Timestamp(f"{parts[1]} {parts[2][:2]}:{parts[2][2:4]}:{parts[2][4:6]}")

# =============================================================================
# GATHER CELLID AND TRACK FILES ACROSS ALL DAY FOLDERS IN RANGE
# =============================================================================
AllDates = []
CurrentDate = PeriodStart.date()
while CurrentDate <= PeriodEnd.date():
    AllDates.append(CurrentDate)
    CurrentDate += timedelta(days=1)

print(f"\nDate range spans {len(AllDates)} days ({AllDates[0]} to {AllDates[-1]})")

AllCellidFiles = []
AllTrackFiles  = []
MissingDays    = []

for d in AllDates:
    yyyy      = str(d.year).zfill(4)
    mm        = str(d.month).zfill(2)
    dd        = str(d.day).zfill(2)
    DayFolder = os.path.join(BasePath, f'{yyyy}/{yyyy}{mm}{dd}/SingleTimes/')

    DayCellidFiles = sorted([
        f for f in glob.glob(os.path.join(DayFolder, 'cellidfile_*.nc'))
        if not os.path.islink(f)
    ])
    DayTrackFiles = sorted([
        f for f in glob.glob(os.path.join(DayFolder, 'track_*.nc'))
        if not os.path.islink(f)
    ])

    if len(DayCellidFiles) == 0:
        print(f"  WARNING: No cellid files found for {d}, continuing without it.")
        MissingDays.append(d)
    else:
        AllCellidFiles.extend(DayCellidFiles)

    if len(DayTrackFiles) == 0:
        if d not in MissingDays:
            print(f"  WARNING: No track files found for {d}, continuing without it.")
    else:
        AllTrackFiles.extend(DayTrackFiles)

print(f"\nFound {len(AllCellidFiles)} cellid files across {len(AllDates) - len(MissingDays)} days")
print(f"Found {len(AllTrackFiles)} track files")

if len(AllCellidFiles) == 0:
    print("ERROR: No cellid files found for the entire period. Aborting.")
    sys.exit(1)

if len(AllTrackFiles) == 0:
    print("ERROR: No track files found for the entire period. Aborting.")
    sys.exit(1)

# =============================================================================
# FILTER TO PERIOD AND SYMLINK INTO STAGING DIRECTORY
# =============================================================================
PeriodStartPD = pd.Timestamp(PeriodStart)
PeriodEndPD   = pd.Timestamp(PeriodEnd)

StagedCellidFiles = []
StagedTrackFiles  = []

for f in AllCellidFiles:
    t = datetime_from_cellidfile(f)
    if PeriodStartPD <= t <= PeriodEndPD:
        link = os.path.join(StagingPath, os.path.basename(f))
        if not os.path.exists(link):
            os.symlink(f, link)
        StagedCellidFiles.append(link)

for f in AllTrackFiles:
    t = datetime_from_trackfile(f)
    if PeriodStartPD <= t <= PeriodEndPD:
        link = os.path.join(StagingPath, os.path.basename(f))
        if not os.path.exists(link):
            os.symlink(f, link)
        StagedTrackFiles.append(link)

# Drop the first staged track file — it references a cellid file
# from one step before the period start which is not in the staging directory
if StagedTrackFiles:
    first_track = StagedTrackFiles.pop(0)
    if os.path.islink(first_track):
        os.unlink(first_track)
    print(f"\nDropped first track file from staging: {os.path.basename(first_track)}")

print(f"Staged {len(StagedCellidFiles)} cellid files")
print(f"Staged {len(StagedTrackFiles)} track files")

if len(StagedCellidFiles) == 0 or len(StagedTrackFiles) == 0:
    print("ERROR: Staging produced empty file lists. Aborting.")
    shutil.rmtree(StagingPath)
    sys.exit(1)

# =============================================================================
# BUILD CONFIG
# =============================================================================
t_start = datetime_from_cellidfile(StagedCellidFiles[0])
t_end   = datetime_from_cellidfile(StagedCellidFiles[-1])

epoch          = pd.Timestamp('1970-01-01')
start_basetime = (t_start - epoch).total_seconds()
end_basetime   = (t_end   - epoch).total_seconds()
startdate_str  = t_start.strftime('%Y%m%d.%H%M%S')
enddate_str    = t_end.strftime('%Y%m%d.%H%M%S')

print(f"\nTracking period: {t_start} --> {t_end}")

config = {
    'feature_type'                  : 'radar_cells',
    'tracking_outpath'              : StagingPath,
    'stats_outpath'                 : StatsPath,
    'cloudid_filebase'              : 'cellidfile_',
    'singletrack_filebase'          : 'track_',
    'tracknumbers_filebase'         : 'tracknumbers_',
    'trackstats_filebase'           : 'trackstats_',
    'trackstats_sparse_filebase'    : 'trackstats_sparse_',
    'pixeltracking_filebase'        : 'celltracks_',
    'startdate'                     : startdate_str,
    'enddate'                       : enddate_str,
    'start_basetime'                : start_basetime,
    'end_basetime'                  : end_basetime,
    'time_format'                   : 'yyyymodd.hhmmss',
    'datatimeresolution'            : 5.0 / 60.0,
    'dx'                            : 1000.0,
    'dy'                            : 1000.0,
    'pixel_radius'                  : 1.0,
    'area_method'                   : 'fixed',
    'feature_varname'               : 'feature_number',
    'nfeature_varname'              : 'nfeatures',
    'featuresize_varname'           : 'npix_feature',
    'ref_varname'                   : 'dbz_comp',
    'x_dimname'                     : 'lon',
    'y_dimname'                     : 'lat',
    'time_dimname'                  : 'time',
    'timegap'                       : 0.25,
    'othresh'                       : 0.3,
    'nmaxlinks'                     : 10,
    'maxnclouds'                    : 1000,
    'fillval'                       : -9999,
    'duration_range'                : [4, 288],
    'duration_range_auto_update'    : True,
    'duration_range_round_base'     : 1,
    'remove_shorttracks'            : 1,
    'trackstats_dense_netcdf'       : 1,
    'match_pixel_dt_thresh'         : 60.0,
    'tracks_dimname'                : 'tracks',
    'times_dimname'                 : 'times',
    'run_parallel'                  : 0,
    'terrain_file'                  : None,
    'rangemask_varname'             : None,
}

# =============================================================================
# RUN GETTRACKNUMBERS AND TRACKSTATS
# =============================================================================
print("\n--- Step 2: gettracknumbers ---")
gettracknumbers(config)
print("gettracknumbers complete.")

print("\n--- Step 3: trackstats ---")
trackstats_outfile = trackstats_driver(config)
print(f"trackstats complete. Output: {trackstats_outfile}")

# =============================================================================
# CLEAN UP STAGING DIRECTORY
# =============================================================================
print(f"\nCleaning up staging directory: {StagingPath}")
shutil.rmtree(StagingPath)
print("Staging directory removed.")

# =============================================================================
# TRIM OVERFLOW DAY TRACKS
# Find all tracks whose FIRST appearance is on the overflow day (Day 1 of next
# month) and remove them from the sparse netCDF. Tracks that started in the
# chosen month but spill into the overflow day are kept in full.
# =============================================================================
print(f"\n--- Trimming overflow day tracks (first appearance on {OverflowDate.date()}) ---")

OverflowDatePD = pd.Timestamp(OverflowDate.date())

# Find the sparse trackstats file
sparse_files = glob.glob(os.path.join(StatsPath, 'trackstats_sparse_*.nc'))
if len(sparse_files) == 0:
    print("ERROR: No sparse trackstats file found. Cannot trim.")
    sys.exit(1)

sparse_file = sparse_files[0]
print(f"Opening: {sparse_file}")

ds = xr.open_dataset(sparse_file)

base_time      = ds['base_time'].values        # (sparse_index,) datetime64
tracks_indices = ds['tracks_indices'].values   # (sparse_index,) int
track_duration = ds['track_duration'].values   # (tracks,) int

# For each track, find the timestamp of its first sparse entry
n_tracks = ds.dims['tracks']
track_first_time = {}

for i in range(len(tracks_indices)):
    tid = int(tracks_indices[i])
    t   = pd.Timestamp(base_time[i])
    if tid not in track_first_time:
        track_first_time[tid] = t
    else:
        if t < track_first_time[tid]:
            track_first_time[tid] = t

# Identify tracks to REMOVE — those whose first appearance is on the overflow day
tracks_to_remove = set(
    tid for tid, t in track_first_time.items()
    if t.date() >= OverflowDatePD.date()
)

print(f"Total tracks before trimming: {n_tracks}")
print(f"Tracks to remove (first seen on overflow day): {len(tracks_to_remove)}")
print(f"Tracks to keep: {n_tracks - len(tracks_to_remove)}")

# Build mask of sparse_index entries to keep
sparse_keep_mask = np.array([
    int(tracks_indices[i]) not in tracks_to_remove
    for i in range(len(tracks_indices))
])

# Build mask of track entries to keep
tracks_keep_mask = np.array([
    i not in tracks_to_remove
    for i in range(n_tracks)
])

# Apply masks
ds_trimmed = ds.isel(
    sparse_index = np.where(sparse_keep_mask)[0],
    tracks       = np.where(tracks_keep_mask)[0],
)

# Re-index tracks dimension from 0
ds_trimmed = ds_trimmed.assign_coords(
    tracks       = np.arange(ds_trimmed.dims['tracks']),
    sparse_index = np.arange(ds_trimmed.dims['sparse_index']),
)

# Also update tracks_indices to reflect new track numbering
old_to_new = {
    old: new for new, old in enumerate(np.where(tracks_keep_mask)[0])
}
new_tracks_indices = np.array([
    old_to_new[int(tracks_indices[i])]
    for i in range(len(tracks_indices))
    if sparse_keep_mask[i]
], dtype=np.int32)

ds_trimmed['tracks_indices'] = xr.DataArray(
    new_tracks_indices,
    dims=['sparse_index']
)

ds.close()

# Overwrite the sparse file with the trimmed version
trimmed_outfile = sparse_file.replace('.nc', '_trimmed.nc')
ds_trimmed.to_netcdf(trimmed_outfile)
print(f"Trimmed sparse file written to: {trimmed_outfile}")

# Replace the original with the trimmed version
os.remove(sparse_file)
os.rename(trimmed_outfile, sparse_file)
print(f"Replaced original sparse file with trimmed version.")

print(f"\nAll done. Final output: {sparse_file}")

# =============================================================================
# DELETE TRACKNUMBERS AND DENSE TRACKSTATS — KEEP ONLY SPARSE
# =============================================================================
print(f"\nCleaning up tracknumbers and dense trackstats files...")

for f in glob.glob(os.path.join(StatsPath, 'tracknumbers_*.nc')):
    os.remove(f)
    print(f"  Deleted: {os.path.basename(f)}")

for f in glob.glob(os.path.join(StatsPath, 'trackstats_2*.nc')):
    os.remove(f)
    print(f"  Deleted: {os.path.basename(f)}")

print("Cleanup complete. Only sparse trackstats file retained.")
