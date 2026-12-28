"""Offline PCAP conversion at the sensor boundary, before agent processing."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from collections import Counter

from src.features.zeek_sensor import load_sensor

SENSOR_POLICY = Path(__file__).resolve().parents[2] / "sensors/local.zeek"


def tcp_checksum_counts(capture, work, env):
    """Count only status codes, independently of Zeek discarding damaged packets."""
    tshark = shutil.which("tshark")
    if not tshark:
        return None
    command = [str(Path(tshark).absolute()), "-n", "-r", str(capture), "-o", "tcp.check_checksum:TRUE",
               "-Y", "tcp", "-T", "fields", "-E", "occurrence=f", "-e", "tcp.checksum.status"]
    # Newer TShark versions report partial offloaded checksums as status 1.
    # Older versions lack the partial field and report them as bad.
    with TemporaryFile(dir=work) as statuses:
        for extra in (["-e", "tcp.checksum.partial"], []):
            try:
                subprocess.run(command + extra, cwd=work, env=env, check=True, timeout=600,
                               stdin=subprocess.DEVNULL, stdout=statuses, stderr=subprocess.DEVNULL)
                break
            except subprocess.CalledProcessError:
                if not extra:
                    return None
                statuses.seek(0)
                statuses.truncate()
            except (subprocess.TimeoutExpired, OSError):
                return None
        statuses.seek(0)
        counts = Counter()
        for line in statuses:
            status, _, partial = line.strip().partition(b"\t")
            if partial == b"1":
                counts["partial"] += 1
            else:
                counts[{b"0": "bad", b"1": "good"}.get(status, "other")] += 1
    result = {key: counts[key] for key in ("bad", "good", "other")}
    if extra:
        result["partial"] = counts["partial"]
    return result


def load_pcap(capture: Path, *, ignore_checksums=False):
    capture = capture.expanduser().resolve()
    if not capture.is_file():
        raise ValueError("--pcap requires an existing capture file.")
    if capture.stat().st_size == 0:
        raise ValueError("The capture file is empty.")
    zeek = shutil.which(os.environ.get("ZEEK_BIN") or "zeek")
    if not zeek:
        raise ValueError("Zeek not found. Install Zeek or set ZEEK_BIN to its executable path.")
    if not SENSOR_POLICY.is_file():
        raise ValueError("Missing sensor policy sensors/local.zeek.")
    # Do not forward API keys or other application credentials to the sensor.
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "ZEEKPATH", "ZEEK_PLUGIN_PATH")
           if k in os.environ}
    with TemporaryDirectory(prefix="topic04-zeek-") as work:
        try:
            command = [str(Path(zeek).absolute())]
            if ignore_checksums:
                command.append("-C")
            subprocess.run(
                [*command, "-r", str(capture), str(SENSOR_POLICY)],
                cwd=work, env=env, check=True, timeout=600,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            raise ValueError("Zeek exceeded the 600 second offline conversion limit.") from None
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"Zeek exited with status {exc.returncode}. Check the capture format, "
                             "read permissions and sensors/local.zeek compatibility.") from None
        except OSError:
            raise ValueError("Unable to start Zeek. Check ZEEK_BIN and executable permissions.") from None
        directory = Path(work)
        counts = tcp_checksum_counts(capture, work, env)
        if not (directory / "conn.log").is_file():
            if counts and counts["bad"] and not ignore_checksums:
                raise ValueError("Bad TCP checksums and no sessions. Compare with --ignore-checksums.")
            raise ValueError("Zeek produced no conn.log. Check for readable network traffic in the capture.")
        frame = load_sensor(directory)
        frame.attrs["tcp_checksums"] = counts
        if ignore_checksums:
            status = "ignored"
        elif counts and not counts["bad"] and counts.get("partial"):
            status = "partial_checksums"
        elif not counts or not (counts["bad"] + counts["good"]):
            status = "not_assessed"
        else:
            status = "errors_detected" if counts["bad"] else "no_error_reported"
        frame.attrs["checksum_status"] = status
        return frame
