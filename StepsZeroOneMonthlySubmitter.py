# TITLE
# StepsZeroOneMonthlySubmitter.py
# TITLE

# This python file submits one PBS job per month between the user-defined
# start and end months (inclusive). Each job runs StepsZeroOneMonthly.sh
# for a single radar, year, and month.

import subprocess
from datetime import date

# --- USER SETTINGS ---
RadarID = '22'

# Start and end months (inclusive)
StartYear  = 2024
StartMonth = 1
EndYear    = 2024
EndMonth   = 3

# --- LOOP OVER EVERY MONTH ---
Year  = StartYear
Month = StartMonth

while (Year < EndYear) or (Year == EndYear and Month <= EndMonth):

    # Build a unique job name for this month
    job_name = f"SZO_{RadarID}_{str(Year).zfill(4)}{str(Month).zfill(2)}"

    # Build the qsub command
    qsub_command = (
        f"qsub "
        f"-N {job_name} "
        f"-v RADAR_ID={RadarID},YEAR={Year},MONTH={Month} "
        f"/home/563/sg3241/Notebooks/PhD/StepsZeroOneMonthly.sh"
    )

    print(f"Submitting job for {str(Year).zfill(4)}-{str(Month).zfill(2)}: {job_name}")
    result = subprocess.run(qsub_command, shell=True, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"  Submitted: {result.stdout.strip()}")
    else:
        print(f"  ERROR: {result.stderr.strip()}")

    # Advance to next month
    if Month == 12:
        Month = 1
        Year += 1
    else:
        Month += 1

print("\nAll monthly jobs submitted.")
