import subprocess
import time
import gc
import psutil
import os
import datetime
import threading
import logging
import signal
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

BASE_DIR = Path("/media/bigdata/weather_station")
PROCESSING_POLL_SECONDS = 30


def secure_runtime_permissions():
    """Keep application source and private runtime files out of Apache's reach."""
    private_patterns = ("*.py", "*.sh", "*.log", "*.pkl", "*.pt", "*.pth")
    for pattern in private_patterns:
        for path in BASE_DIR.glob(pattern):
            try:
                path.chmod(0o600)
            except OSError as exc:
                logging.warning("Could not restrict %s: %s", path, exc)
    for path in BASE_DIR.rglob("*.py[co]"):
        try:
            path.chmod(0o600)
        except OSError as exc:
            logging.warning("Could not restrict %s: %s", path, exc)
    private_config = BASE_DIR / "config" / "storm_alerts.json"
    if private_config.exists():
        try:
            private_config.chmod(0o600)
        except OSError as exc:
            logging.warning("Could not restrict %s: %s", private_config, exc)


def _file_signature(path):
    try:
        stat = Path(path).stat()
        return stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


def _latest_camera_signature():
    generated_names = {"latest.jpg", "latest_thumbnail.jpg"}
    images = [
        p for p in (BASE_DIR / "images").glob("*.jpg")
        if p.name not in generated_names
    ]
    if not images:
        return None
    latest = max(images, key=lambda path: path.stat().st_mtime_ns)
    stat = latest.stat()
    return latest.name, stat.st_mtime_ns, stat.st_size


def processing_input_signature():
    """Only inputs that can change generated weather products."""
    return (
        _file_signature(BASE_DIR / "all_data.csv"),
        _file_signature(BASE_DIR / "all_system_data.csv"),
        _latest_camera_signature(),
    )

                   
def run_script_with_timeout(cmd, timeout_seconds):
    """
    Run a child script and enforce a hard timeout so the watchdog can recover
    from hangs (e.g., a processing script blocking on I/O forever).
    """
    with subprocess.Popen(cmd, preexec_fn=os.setsid) as proc:
        try:
            proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            logging.error(
                f"Script timed out after {timeout_seconds}s: {' '.join(cmd)}. "
                "Killing process group and restarting."
            )
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise

        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def clean_ram():
    """Attempt to free up memory by running garbage collection."""
    gc.collect()
    logging.info("Garbage collection completed.")


def kill_zombie_processes():
    """Terminate any zombie processes to release system resources."""
    for proc in psutil.process_iter(['pid', 'status']):
        if proc.info['status'] == psutil.STATUS_ZOMBIE:
            try:
                os.kill(proc.info['pid'], 9)
                logging.info(f"Terminated zombie process with PID {proc.info['pid']}")
            except Exception as ex:
                logging.error(f"Failed to kill process {proc.info['pid']}: {ex}")





def run_git_commit():
    """Runs the git auto-commit script in a loop."""
    while True:
        try:
            subprocess.run(["python", "git_auto_commit.py"], check=True)
            retry_time = 36000  # 10 hour
        except subprocess.CalledProcessError as e:
            retry_time = 300  # 5 minutes
            logging.error(f"Git auto-commit script crashed with exit code {e.returncode}. Restarting in {retry_time} seconds...")
        except Exception as e:
            retry_time = 300  # 5 minutes
            logging.error(f"Unexpected error in git auto-commit script: {e}. Restarting in {retry_time} seconds...")
        
        # Clean up RAM and kill zombie processes
        clean_ram()
        kill_zombie_processes()

        # Wait before restarting
        logging.info("Next git supervisor restart in %d seconds", retry_time)
        time.sleep(retry_time)


def run_email_alerts():
    """Runs the email alert system script once per hour."""
    while True:
        try:
            # Run the email alert system script
            subprocess.run(["python", "email_alert_system.py"], check=True)
            logging.info("Email alert check completed. Next check in 1 hour.")
            
            # Wait for 1 hour before running again (3600 seconds)
            wait_time = 3600
            
        except subprocess.CalledProcessError as e:
            wait_time = 300  # 5 minutes if there was an error
            logging.error(f"Email alert script crashed with exit code {e.returncode}. Restarting in {wait_time} seconds...")
        except Exception as e:
            wait_time = 300  # 5 minutes if there was an error
            logging.error(f"Unexpected error in email alert script: {e}. Restarting in {wait_time} seconds...")
        
        clean_ram()
        kill_zombie_processes()

        time.sleep(wait_time)





def run_ingest():
    """Runs the weather ingest script in a loop."""
    ingest_timeout = 300  # 5 minutes
    while True:
        try:
            run_script_with_timeout(["python", "server_weather_ingest.py"], ingest_timeout)
            retry_time = 30
        except subprocess.CalledProcessError as e:
            retry_time = 5
            logging.error(f"Ingest script crashed with exit code {e.returncode}. Restarting in {retry_time} seconds...")
        except subprocess.TimeoutExpired:
            retry_time = 5
            logging.error(f"Ingest script exceeded {ingest_timeout}s timeout. Restarting in {retry_time} seconds...")
        except Exception as e:
            retry_time = 5
            logging.error(f"Unexpected error in ingest script: {e}. Restarting in {retry_time} seconds...")
        
        clean_ram()
        kill_zombie_processes()

        time.sleep(retry_time)


def plant_plot():
    """Runs the plant plot script in a loop."""
    while True:
        try:
            subprocess.run(["python", "../plant_station/data_plot.py"], check=True)
            retry_time = 120
        except subprocess.CalledProcessError as e:
            retry_time = 5
            logging.error(f"Plant plot script crashed with exit code {e.returncode}. Restarting in {retry_time} seconds...")
        except Exception as e:
            retry_time = 5
            logging.error(f"Unexpected error in plant plot script: {e}. Restarting in {retry_time} seconds...")
        
        clean_ram()
        kill_zombie_processes()

        time.sleep(retry_time)


def plant_ingest():
    """Runs the plant ingest script in a loop."""
    while True:
        try:
            subprocess.run(["python", "../plant_station/plant_data_ingest.py"], check=True)
            retry_time = 30
        except subprocess.CalledProcessError as e:
            retry_time = 5
            logging.error(f"Plant ingest script crashed with exit code {e.returncode}. Restarting in {retry_time} seconds...")
        except Exception as e:
            retry_time = 5
            logging.error(f"Unexpected error in plant ingest script: {e}. Restarting in {retry_time} seconds...")
        
        clean_ram()
        kill_zombie_processes()

        time.sleep(retry_time)


def run_processing():
    """Run processing initially and thereafter only when an input changes."""
    processing_timeout = 1800  # 30 minutes
    last_processed_signature = None
    while True:
        current_signature = processing_input_signature()
        if current_signature == last_processed_signature:
            time.sleep(PROCESSING_POLL_SECONDS)
            continue
        attempted_signature = current_signature
        try:
            run_script_with_timeout(["python", "server_weather_processing.py"], processing_timeout)
            last_processed_signature = attempted_signature
            proc_retry_time = PROCESSING_POLL_SECONDS
            logging.info("Weather processing complete; waiting for changed inputs")
        except subprocess.CalledProcessError as e:
            proc_retry_time = 5
            logging.error(f"Processing script crashed with exit code {e.returncode}. Restarting in {proc_retry_time} seconds...")
        except subprocess.TimeoutExpired:
            proc_retry_time = 5
            logging.error(
                f"Processing script exceeded {processing_timeout}s timeout. "
                f"Restarting in {proc_retry_time} seconds..."
            )
        except Exception as e:
            proc_retry_time = 5
            logging.error(f"Unexpected error in processing script: {e}. Restarting in {proc_retry_time} seconds...")
        
        clean_ram()
        kill_zombie_processes()

        time.sleep(proc_retry_time)


if __name__ == "__main__":
    secure_runtime_permissions()
    # Create threads for each process
    threads = [
        threading.Thread(target=run_ingest),
        #threading.Thread(target=plant_plot),
        #threading.Thread(target=plant_ingest),
        threading.Thread(target=run_processing),
        threading.Thread(target=run_email_alerts),
        threading.Thread(target=run_git_commit),
    ]


    # Start all threads
    for t in threads:
        t.start()

    # Join threads to keep the main thread alive
    for t in threads:
        t.join()
