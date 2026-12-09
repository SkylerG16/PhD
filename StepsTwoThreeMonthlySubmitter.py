# TITLE
# StepsTwoThreeMonthlySubmitter.py
# TITLE

import subprocess
from datetime import date

RadarID    = '22'
StartYear  = 2024
StartMonth = 1
EndYear    = 2024
EndMonth   = 1

Year  = StartYear
Month = StartMonth

while (Year < EndYear) or (Year == EndYear and Month <= EndMonth):

    job_name = f"MTS_{RadarID}_{str(Year).zfill(4)}{str(Month).zfill(2)}"

    qsub_command = (
        f"qsub "
        f"-N {job_name} "
        f"-v RADAR_ID={RadarID},YEAR={Year},MONTH={Month} "
        f"/home/563/sg3241/Notebooks/PhD/StepsTwoThreeMonthly.sh"
    )

    print(f"Submitting: {job_name}")
    result = subprocess.run(qsub_command, shell=True, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"  Submitted: {result.stdout.strip()}")
    else:
        print(f"  ERROR: {result.stderr.strip()}")

    if Month == 12:
        Month = 1
        Year += 1
    else:
        Month += 1

print("\nAll monthly track stats jobs submitted.")
