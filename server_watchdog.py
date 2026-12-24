import subprocess
import time
import gc
import psutil
import os
import datetime
import threading
import logging
import signal
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

BASE_DIR = Path("/media/data/weather_station")
PROCESSING_POLL_SECONDS = 30
# Processing starts only after its inputs have stayed unchanged this long.  One
# Pi upload burst (both CSVs plus one or two camera images) normally spans up to
# about 60 s; without this wait the second image of a pair started a second,
# redundant run (2026-12-05: 36 of 74 runs in 4 h found nothing new).
PROCESSING_QUIET_SECONDS = 90
# Upper bound on that wait when inputs keep changing (for example a backlog
# catch-up), so products are never held back indefinitely.
PROCESSING_MAX_DEFER_SECONDS = 600

INGEST_POLL_SECONDS = 30
# The ingest script runs only when an uploaded file changed (2026-12-05: 388 of
# 427 runs in 4 h found nothing new).  A file changed this recently may still be
# in transfer, in which case the ingest script defers it; such a state is not
# recorded as handled, so the next poll runs the ingest again.
INGEST_MIN_SETTLED_SECONDS = 10
INGEST_INPUTS = (BASE_DIR / "weather_data.csv", BASE_DIR / "system_usage.csv")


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


def _upload_signature(path):
    try:
        stat = Path(path).stat()
    except FileNotFoundError:
        return None
    # Inode and ctime catch an upload that replaces the file by rename while
    # keeping the sender's mtime (rsync -t).
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def ingest_input_signature():
    """State of the uploaded files the ingest script reads."""
    return tuple(_upload_signature(path) for path in INGEST_INPUTS)


def ingest_inputs_settled(min_age_seconds):
    """True when no uploaded file was modified or replaced in the last min_age_seconds."""
    now = time.time()
    for path in INGEST_INPUTS:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        if now - max(stat.st_mtime, stat.st_ctime) < min_age_seconds:
            return False
    return True

                   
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





def run_email_alerts():
    """Runs the email alert system script once per hour."""
    while True:
        try:
            # Run the email alert system script
            subprocess.run([sys.executable, "email_alert_system.py"], check=True)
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
    """Run the weather ingest script whenever an uploaded file has changed."""
    ingest_timeout = 300  # 5 minutes
    handled_signature = None
    while True:
        signature = ingest_input_signature()
        if signature == handled_signature:
            time.sleep(INGEST_POLL_SECONDS)
            continue
        settled = ingest_inputs_settled(INGEST_MIN_SETTLED_SECONDS)
        try:
            run_script_with_timeout([sys.executable, "server_weather_ingest.py"], ingest_timeout)
            retry_time = INGEST_POLL_SECONDS
            # Skip later runs only while the uploads stay exactly as they were
            # before and after this run, and were not in transfer when it began.
            if settled and ingest_input_signature() == signature:
                handled_signature = signature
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



def run_processing():
    """Run processing initially and thereafter once changed inputs have settled."""
    processing_timeout = 1800  # 30 minutes
    last_processed_signature = None
    observed_signature = None
    observed_since = None
    pending_since = None
    while True:
        current_signature = processing_input_signature()
        now = time.monotonic()
        if current_signature == last_processed_signature:
            pending_since = None
            time.sleep(PROCESSING_POLL_SECONDS)
            continue
        if current_signature != observed_signature:
            observed_signature = current_signature
            observed_since = now
        if pending_since is None:
            pending_since = now
        quiet_for = now - observed_since
        pending_for = now - pending_since
        # The first run after start-up (and retries after a failed first run)
        # go ahead at once, as before.
        if (last_processed_signature is not None
                and quiet_for < PROCESSING_QUIET_SECONDS
                and pending_for < PROCESSING_MAX_DEFER_SECONDS):
            time.sleep(PROCESSING_POLL_SECONDS)
            continue
        logging.info(
            "Processing inputs unchanged for %.0f s (pending %.0f s); starting run",
            quiet_for, pending_for,
        )
        pending_since = None
        attempted_signature = current_signature
        try:
            run_script_with_timeout([sys.executable, "server_weather_processing.py"], processing_timeout)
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
        threading.Thread(target=run_processing),
        threading.Thread(target=run_email_alerts),
    ]


    # Start all threads
    for t in threads:
        t.start()

    # Join threads to keep the main thread alive
    for t in threads:
        t.join()
