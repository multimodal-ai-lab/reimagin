from main import run_agent

# Run one vision task instance and save the execution trace under ../outputs/.
# (Requires the task data extracted under ../tasks — see the README "Data" section.)
run_agent("../tasks/mmsi/processed/val_mmsi_1", "../outputs/quickstart", task_type="vision")
