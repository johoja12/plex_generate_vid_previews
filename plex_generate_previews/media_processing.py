"""
Media processing functions for video thumbnail generation.

Handles FFmpeg execution, BIF file generation, and all media processing
logic including HDR detection, skip frame heuristics, and GPU acceleration.
"""

import os
import re
import struct
import array
import glob
import time
import subprocess
import shutil
import sys
import http.client
import xml.etree.ElementTree
import tempfile
from typing import Optional, List, Tuple
from loguru import logger
from plexapi.exceptions import NotFound

from .utils import sanitize_path

# MediaInfo is no longer required - we use FFprobe for HDR detection
# Keep the import optional for backwards compatibility with any code that might use it
try:
    from pymediainfo import MediaInfo
    MediaInfo.can_parse()
except (ImportError, OSError, Exception):
    # MediaInfo not available - this is fine, we use FFprobe instead
    MediaInfo = None

from .config import Config
from .plex_client import retry_plex_call, get_hash_from_database

FFMPEG_PROBE_TIMEOUT = 60
FFMPEG_STALL_TIMEOUT = 180
MEDIA_PROCESS_EXIT_TIMEOUT = 5


def _stop_media_process(proc):
    if proc.poll() is not None:
        return
    proc.kill()
    try:
        proc.wait(timeout=MEDIA_PROCESS_EXIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        # A process blocked in a kernel filesystem read may exit only when the read ends.
        logger.warning(f"Media process {proc.pid} did not exit after being killed")


def _run_media_probe(cmd: List[str], timeout: float) -> subprocess.CompletedProcess:
    # Regular files let us abandon a blocked child without waiting for pipe EOF.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stdout, \
         tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stderr:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop_media_process(proc)
            raise
        stdout.seek(0)
        stderr.seek(0)
        return subprocess.CompletedProcess(cmd, returncode, stdout.read(), stderr.read())


def detect_hdr_ffprobe(video_file: str, ffprobe_path: str = "ffprobe", timeout: float = 10.0) -> bool:
    """
    Detect if a video file is HDR using ffprobe.

    Much faster than MediaInfo for remote storage since it uses limited analyzeduration
    and probesize, plus supports read timeouts.

    Args:
        video_file: Path to video file
        ffprobe_path: Path to ffprobe executable
        timeout: Timeout in seconds for the ffprobe command

    Returns:
        True if HDR is detected, False otherwise
    """
    import json

    cmd = [
        ffprobe_path,
        "-v", "quiet",
        "-analyzeduration", "5000000",  # 5 seconds max
        "-probesize", "5000000",  # 5MB max
        "-select_streams", "v:0",
        "-show_streams",
        "-print_format", "json",
        video_file
    ]

    try:
        start_time = time.time()
        result = _run_media_probe(cmd, timeout)
        elapsed = time.time() - start_time

        if result.returncode != 0:
            logger.debug(f"FFprobe failed for {video_file} (exit {result.returncode}) in {elapsed:.1f}s")
            return False

        data = json.loads(result.stdout)
        streams = data.get("streams", [])

        if not streams:
            logger.debug(f"FFprobe found no video streams in {video_file} ({elapsed:.1f}s)")
            return False

        stream = streams[0]

        # HDR indicators:
        # - color_transfer: smpte2084 (PQ/HDR10) or arib-std-b67 (HLG)
        # - color_primaries: bt2020
        color_transfer = stream.get("color_transfer", "")
        color_primaries = stream.get("color_primaries", "")

        is_hdr = color_transfer in ("smpte2084", "arib-std-b67") or color_primaries == "bt2020"

        logger.debug(f"FFprobe HDR detection for {video_file}: transfer={color_transfer}, primaries={color_primaries}, HDR={is_hdr} ({elapsed:.1f}s)")
        return is_hdr

    except subprocess.TimeoutExpired:
        logger.warning(f"FFprobe timed out after {timeout}s for {video_file}")
        return False
    except json.JSONDecodeError as e:
        logger.debug(f"FFprobe JSON parse error for {video_file}: {e}")
        return False
    except Exception as e:
        logger.debug(f"FFprobe error for {video_file}: {type(e).__name__}: {e}")
        return False


def probe_video_duration(video_file: str, ffprobe_path: str, timeout: float = 10.0) -> Optional[float]:
    """Read the video timeline without treating longer subtitle tracks as video.

    Ambiguous multi-video inputs and unavailable metadata retain the container
    duration fallback. Never derive expected coverage from generated frame count.
    """
    import json
    import math

    try:
        result = _run_media_probe(
            [ffprobe_path, "-v", "error", "-analyzeduration", "5000000",
             "-probesize", "5000000", "-select_streams", "v",
             "-show_entries", "stream=duration:stream_tags=DURATION",
             "-of", "json", video_file],
            timeout,
        )
        if result.returncode != 0:
            return None
        streams = json.loads(result.stdout).get("streams", [])
        if len(streams) != 1:
            return None
        stream = streams[0]
        try:
            duration = float(stream.get("duration", "nan"))
        except (ValueError, TypeError):
            duration = float("nan")
        if math.isfinite(duration) and duration > 0:
            return duration
        tag = stream.get("tags", {}).get("DURATION", "")
        match = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)", tag)
        if match:
            hours, minutes, seconds = map(float, match.groups())
            duration = hours * 3600 + minutes * 60 + seconds
            if math.isfinite(duration) and duration > 0:
                return duration
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError, AttributeError):
        pass
    return None


class CodecNotSupportedError(Exception):
    """
    Exception raised when a video codec is not supported by GPU hardware.

    This exception signals that the file should be processed by a CPU worker
    instead of attempting CPU fallback within the GPU worker thread.
    """
    pass


class ItemNotFoundError(Exception):
    """
    Exception raised when a media item is not found in Plex (404 error).

    This typically occurs when an item was deleted from Plex after being
    queued for processing. The item should be skipped gracefully rather
    than counted as a processing failure.
    """
    pass


class SlowProcessingError(Exception):
    """
    Exception raised when FFmpeg processing is too slow (< 1x speed for > 5 minutes).

    This indicates the file is likely problematic or the system is overloaded.
    The item should be marked as failed to prevent wasting resources.
    """
    pass


class PlexConnectionError(Exception):
    """
    Exception raised when there's a connection error to the Plex server.

    This indicates a Plex availability issue (timeout, connection refused, etc.),
    not a file-specific problem. Queue should be paused to allow user to fix
    Plex connectivity before continuing.
    """
    pass


def parse_ffmpeg_progress_line(line: str, total_duration: float, progress_callback=None):
    """
    Parse a single FFmpeg progress line and call progress callback if provided.
    
    Args:
        line: FFmpeg output line to parse
        total_duration: Total video duration in seconds
        progress_callback: Callback function for progress updates
    """
    # Parse duration
    if 'Duration:' in line:
        duration_match = re.search(r'Duration: (\d{2}):(\d{2}):(\d{2}\.\d{2})', line)
        if duration_match:
            hours, minutes, seconds = duration_match.groups()
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        return total_duration
    
    # Parse FFmpeg progress line with all data
    elif 'time=' in line:
        # Extract all FFmpeg data fields
        frame_match = re.search(r'frame=\s*(\d+)', line)
        fps_match = re.search(r'fps=\s*([0-9.]+)', line)
        q_match = re.search(r'q=([0-9.]+)', line)
        size_match = re.search(r'size=\s*(\d+)kB', line)
        time_match = re.search(r'time=(\d{2}):(\d{2}):(\d{2}\.\d{2})', line)
        bitrate_match = re.search(r'bitrate=\s*([0-9.]+)kbits/s', line)
        speed_match = re.search(r'speed=\s*([0-9]+\.?[0-9]*|\.[0-9]+)x', line)
        
        # Extract values
        frame = int(frame_match.group(1)) if frame_match else 0
        fps = float(fps_match.group(1)) if fps_match else 0
        q = float(q_match.group(1)) if q_match else 0
        size = int(size_match.group(1)) if size_match else 0
        bitrate = float(bitrate_match.group(1)) if bitrate_match else 0
        speed = speed_match.group(1) + "x" if speed_match else None
        
        if time_match:
            hours, minutes, seconds = time_match.groups()
            current_time = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            time_str = f"{hours}:{minutes}:{seconds}"
            
            # Update progress
            progress_percent = 0
            if total_duration and total_duration > 0:
                progress_percent = min(100, int((current_time / total_duration) * 100))
            
            # Calculate remaining time from FFmpeg data
            remaining_time = 0
            if total_duration and total_duration > 0 and current_time < total_duration:
                remaining_time = total_duration - current_time
            
            # Call progress callback with all FFmpeg data
            if progress_callback:
                progress_callback(progress_percent, current_time, total_duration, speed or "0.0x", 
                                remaining_time, frame, fps, q, size, time_str, bitrate)
    
    return total_duration


def _detect_codec_error(returncode: int, stderr_lines: List[str]) -> bool:
    """
    Detect if FFmpeg failure is due to unsupported codec/hardware decoder error.
    
    Checks exit codes and stderr patterns to identify codec-related errors.
    Based on FFmpeg documentation: exit code -22 (EINVAL) and 69 (max error rate)
    are common for unsupported codecs, but stderr parsing is more reliable.
    
    Args:
        returncode: FFmpeg exit code
        stderr_lines: List of stderr output lines (case-insensitive matching)
        
    Returns:
        bool: True if codec/decoder error detected, False otherwise
    """
    # Combine all stderr lines into a single lowercase string for pattern matching
    stderr_text = ' '.join(stderr_lines).lower()
    
    # Pattern list for codec/decoder errors (based on FFmpeg documentation and common error messages)
    # Focus ONLY on errors that indicate the codec is not supported by the hardware decoder
    # Avoid patterns that could indicate other issues (corruption, memory, permissions, etc.)
    codec_error_patterns = [
        # Specific decoder errors (indicate codec not available for hardware decoder)
        'no decoder for',
        'unknown decoder',
        'decoder not found',
        'could not find codec',
        'unsupported codec id',
        # Hardware decoder specific errors (clearly indicate hardware decoder limitations)
        'hardware decoder not found',
        'hardware decoder unavailable',
        'hwaccel decoder not found',
        'hwaccel decoder unavailable',
        # Generic codec errors (check these carefully - only in GPU context after failure)
        'unsupported codec',
        'codec not supported',
        # VAAPI hardware decoder failures (corrupt streams that crash the HW decoder)
        'failed to sync surface',
        'internal decoding error',
        'failed to transfer data to output frame',
        # Generic hwaccel initialization failure
        'hwaccel initialisation error',
    ]
    
    # Check for codec error patterns in stderr (primary detection method)
    for pattern in codec_error_patterns:
        if pattern in stderr_text:
            return True
    
    # Check exit codes that may indicate codec issues
    # -22 (EINVAL) - invalid argument, often codec-related
    # 234 (wrapped -22 on Unix systems)
    # 69 (max error rate) - FFmpeg hits error rate limit, often due to decode failures
    # 1 (generic error) when combined with codec error patterns in stderr
    # Note: We check returncode != 0 to avoid false positives on success
    if returncode != 0:
        # Primary codes for codec errors
        if returncode in [-22, 234, 69]:
            return True
        # For other non-zero codes, rely on stderr patterns (already checked above)
    
    return False


def heuristic_allows_skip(ffmpeg_path: str, video_file: str,
                          gpu: Optional[str] = None, gpu_device_path: Optional[str] = None) -> bool:
    """
    Using the first 10 frames of file to decide if -skip_frame:v nokey is safe.
    Uses -err_detect explode + -xerror to bail immediately on the first decode error.
    Returns True if the probe succeeds, else False. Logs a short tail if available.
    Raises RuntimeError if the probe exceeds its deadline.

    Args:
        ffmpeg_path: Path to FFmpeg executable
        video_file: Path to video file to probe
        gpu: GPU type ('NVIDIA', 'AMD', 'INTEL', 'WINDOWS_GPU', 'APPLE', or None)
        gpu_device_path: GPU device path (e.g., '/dev/dri/renderD128' for VAAPI)
    """
    logger.debug(f"Running skip_frame heuristic for {video_file} (GPU={gpu})")
    start_time = time.time()

    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    cmd = [
        ffmpeg_path,
        "-hide_banner", "-nostats",
        "-v", "error",            # only errors
        "-xerror",                # make errors set non-zero exit
        "-err_detect", "explode", # fail fast on decode issues
    ]

    # Add hardware acceleration for faster decoding (before -i flag)
    if gpu:
        if gpu == 'NVIDIA':
            cmd += ["-hwaccel", "cuda"]
        elif gpu == 'WINDOWS_GPU':
            cmd += ["-hwaccel", "d3d11va"]
        elif gpu == 'APPLE':
            cmd += ["-hwaccel", "videotoolbox"]
        elif gpu_device_path and gpu_device_path.startswith('/dev/dri/'):
            cmd += ["-hwaccel", "vaapi", "-vaapi_device", gpu_device_path]

    cmd += [
        "-skip_frame:v", "nokey",
        "-threads:v", "1",
        "-i", video_file,
        "-an", "-sn", "-dn",
        "-frames:v", "10",         # stop as soon as one frame decodes
        "-f", "null", null_sink
    ]
    try:
        proc = _run_media_probe(cmd, FFMPEG_PROBE_TIMEOUT)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"FFmpeg skip-frame probe timed out after {FFMPEG_PROBE_TIMEOUT}s: {video_file}"
        ) from e
    elapsed = time.time() - start_time
    ok = (proc.returncode == 0)
    if not ok:
        last = (proc.stderr or "").strip().splitlines()[-1:]  # tail(1)
        logger.debug(f"skip_frame probe FAILED in {elapsed:.1f}s: rc={proc.returncode} msg={last}")
    else:
        logger.debug(f"skip_frame probe OK in {elapsed:.1f}s")
    return ok


def generate_images(video_file: str, output_folder: str, gpu: Optional[str], 
                   gpu_device_path: Optional[str], config: Config, progress_callback=None) -> tuple:
    """
    Generate thumbnail images from a video using FFmpeg.

    Runs FFmpeg with hardware acceleration when configured. If the skip-frame
    heuristic allowed it, attempts with '-skip_frame:v nokey' first. If that
    yields zero images or returns non-zero, automatically retries without '-skip_frame'.
    
    If GPU processing fails with a codec error (detected via stderr parsing for
    patterns like "Codec not supported", "Unsupported codec", etc., or exit codes
    -22/EINVAL or 69/max error rate) and CPU threads are available, automatically
    falls back to CPU processing. This ensures files are processed even when the
    GPU doesn't support the codec (e.g., AV1 on RTX 2060 SUPER).

    Args:
        video_file: Path to input video file
        output_folder: Directory where thumbnail images will be written
        gpu: GPU type ('NVIDIA', 'AMD', 'INTEL', 'WINDOWS_GPU', 'APPLE', or None)
        gpu_device_path: GPU device path (e.g., '/dev/dri/renderD128' for VAAPI)
        config: Configuration object
        progress_callback: Optional progress callback for UI updates

    Returns:
        (success, image_count, hw_used, seconds, speed):
            success (bool): True if at least one image was produced
            image_count (int): Number of images written
            hw_used (bool): Whether hardware acceleration was actually used
                           (False if CPU fallback occurred)
            seconds (float): Elapsed processing time (last attempt)
            speed (str): Reported or computed FFmpeg speed string
    """
    # Detect HDR using FFprobe (faster than MediaInfo, especially for remote storage)
    # FFprobe path is derived from FFmpeg path (same directory)
    ffprobe_path = config.ffmpeg_path.replace("ffmpeg", "ffprobe") if "ffmpeg" in config.ffmpeg_path else "ffprobe"
    is_hdr = detect_hdr_ffprobe(video_file, ffprobe_path, timeout=10.0)

    fps_value = round(1 / config.plex_bif_frame_interval, 6)

    # Base video filter for SDR content
    base_scale = "scale=w=320:h=240:force_original_aspect_ratio=decrease"
    vf_parameters = f"fps=fps={fps_value}:round=up,{base_scale}"

    # Apply HDR tonemapping filter chain if HDR detected
    if is_hdr:
        vf_parameters = f"fps=fps={fps_value}:round=up,zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p,{base_scale}"
    
    def _run_ffmpeg(use_skip: bool, gpu_override: Optional[str] = None, gpu_device_path_override: Optional[str] = None) -> tuple:
        """Run FFmpeg once and return (returncode, seconds, speed, stderr_lines, total_duration)."""
        # Build FFmpeg command with proper argument ordering
        # Hardware acceleration flags must come BEFORE the input file (-i)
        args = [
            config.ffmpeg_path, "-loglevel", "info",
            "-filter_threads", "4",
        ]

        # Add hardware acceleration for decoding (before -i flag)
        # Allow overriding GPU settings for CPU fallback
        effective_gpu = gpu_override if gpu_override is not None else gpu
        effective_gpu_device_path = gpu_device_path_override if gpu_device_path_override is not None else gpu_device_path
        
        use_gpu = effective_gpu is not None
        if use_gpu:
            if effective_gpu == 'NVIDIA':
                args += ["-hwaccel", "cuda"]
            elif effective_gpu == 'WINDOWS_GPU':
                args += ["-hwaccel", "d3d11va"]
            elif effective_gpu == 'APPLE':
                args += ["-hwaccel", "videotoolbox"]
            elif effective_gpu_device_path and effective_gpu_device_path.startswith('/dev/dri/'):
                args += ["-hwaccel", "vaapi", "-vaapi_device", effective_gpu_device_path]

        # Add skip_frame option for faster decoding (if safe)
        if use_skip:
            args += ["-skip_frame:v", "nokey"]

        # Add input file and output options
        args += [
            "-i", video_file, "-an", "-sn", "-dn",
            "-q:v", str(config.thumbnail_quality),
            "-vf", vf_parameters,
            f'{output_folder}/img-%06d.jpg'
        ]

        start_local = time.time()
        logger.debug(f'Executing: {" ".join(args)}')

        # Use file polling approach for non-blocking, high-frequency progress monitoring
        import threading
        thread_id = threading.get_ident()
        output_file = os.path.join(tempfile.gettempdir(), f'ffmpeg_output_{os.getpid()}_{thread_id}_{time.time_ns()}.log')
        last_progress = time.monotonic()
        furthest_time = 0.0
        furthest_frame = 0

        # Track progress
        total_duration = None
        speed_local = "0.0x"
        ffmpeg_output_lines = []
        line_count = 0

        # Track average processing speed over time
        speed_samples = []  # List of (timestamp, speed) tuples
        SLOW_THRESHOLD = 5 * 60  # 5 minutes in seconds
        SPEED_WINDOW = 5 * 60  # 5 minute window for average calculation

        def speed_capture_callback(progress_percent, current_duration, total_duration_param, speed_value,
                                  remaining_time=None, frame=0, fps=0, q=0, size=0, time_str="00:00:00.00", bitrate=0):
            nonlocal speed_local, speed_samples, last_progress, furthest_time, furthest_frame
            if current_duration > furthest_time or frame > furthest_frame:
                last_progress = time.monotonic()
                furthest_time = max(furthest_time, current_duration)
                furthest_frame = max(furthest_frame, frame)
            avg_speed_value = None  # Default to None if not calculated yet

            if speed_value and speed_value != "0.0x":
                speed_local = speed_value

                # Track average processing speed
                try:
                    # Parse speed value (e.g., "0.5x" -> 0.5)
                    speed_num = float(speed_value.replace('x', ''))
                    current_time = time.time()

                    # Add current speed sample
                    speed_samples.append((current_time, speed_num))

                    # Remove samples older than the window
                    cutoff_time = current_time - SPEED_WINDOW
                    speed_samples = [(t, s) for t, s in speed_samples if t > cutoff_time]

                    # Calculate average speed if we have enough data (at least 5 minutes of samples)
                    if speed_samples and (current_time - speed_samples[0][0]) >= SLOW_THRESHOLD:
                        avg_speed = sum(s for _, s in speed_samples) / len(speed_samples)
                        avg_speed_value = f"{avg_speed:.2f}x"
                        if avg_speed < 1.0:
                            raise SlowProcessingError(
                                f"Processing too slow (average {avg_speed:.2f}x over 5 minutes): {video_file}"
                            )
                    elif speed_samples:
                        # Calculate average even if we haven't reached 5 minutes yet
                        avg_speed = sum(s for _, s in speed_samples) / len(speed_samples)
                        avg_speed_value = f"{avg_speed:.2f}x"
                except (ValueError, AttributeError):
                    # If speed parsing fails, ignore
                    pass

            if progress_callback:
                progress_callback(progress_percent, current_duration, total_duration_param, speed_value,
                                remaining_time, frame, fps, q, size, time_str, bitrate, media_file=video_file, avg_speed=avg_speed_value)

        proc = None
        try:
            with open(output_file, 'w', encoding='utf-8') as stderr:
                proc = subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stderr=stderr, stdout=subprocess.DEVNULL
                )
            if progress_callback:
                progress_callback(0, 0, 0, "0.0x", media_file=video_file)

            time.sleep(0.02)
            while proc.poll() is None:
                if os.path.exists(output_file):
                    try:
                        with open(output_file, 'r', encoding='utf-8', errors='replace') as f:
                            lines = f.readlines()
                            if len(lines) > line_count:
                                for i in range(line_count, len(lines)):
                                    line = lines[i].strip()
                                    if line:
                                        ffmpeg_output_lines.append(line)
                                        total_duration = parse_ffmpeg_progress_line(line, total_duration, speed_capture_callback)
                                line_count = len(lines)
                    except (OSError, IOError):
                        pass
                if time.monotonic() - last_progress >= FFMPEG_STALL_TIMEOUT:
                    raise RuntimeError(
                        f"FFmpeg made no thumbnail progress for {FFMPEG_STALL_TIMEOUT}s: {video_file}"
                    )
                time.sleep(0.005)

            # Process any remaining data
            if os.path.exists(output_file):
                try:
                    with open(output_file, 'r', encoding='utf-8', errors='replace') as f:
                        lines = f.readlines()
                        if len(lines) > line_count:
                            for i in range(line_count, len(lines)):
                                line = lines[i].strip()
                                if line:
                                    ffmpeg_output_lines.append(line)
                                    total_duration = parse_ffmpeg_progress_line(line, total_duration, speed_capture_callback)
                except (OSError, IOError):
                    pass
        except BaseException:
            if proc is not None:
                _stop_media_process(proc)
            raise
        finally:
            try:
                os.remove(output_file)
            except OSError:
                pass

        end_local = time.time()
        seconds_local = round(end_local - start_local, 1)
        # Calculate fallback speed if needed
        if speed_local == "0.0x" and total_duration and total_duration > 0 and seconds_local > 0:
            calculated_speed = total_duration / seconds_local
            speed_local = f"{calculated_speed:.0f}x"

        # Store return code and stderr for later error analysis
        # Don't log error here - we'll check if images were generated first
        # (FFmpeg can exit with non-zero code but still produce valid output, e.g., after SIGTERM)
        return proc.returncode, seconds_local, speed_local, ffmpeg_output_lines, total_duration

    # Decide initial skip usage from heuristic
    use_skip_initial = heuristic_allows_skip(config.ffmpeg_path, video_file, gpu, gpu_device_path)

    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)

    # First attempt
    rc, seconds, speed, stderr_lines, total_duration = _run_ffmpeg(use_skip_initial)

    # Retry once without skip_frame only if FFmpeg returned non-zero and we tried with skip
    # (If we didn't use skip initially, retrying without skip would just repeat the same command)
    did_retry = False
    retry_rc = rc
    retry_stderr_lines = stderr_lines
    
    if rc != 0 and use_skip_initial:
        did_retry = True
        logger.warning(f"No thumbnails generated from {video_file} with -skip_frame; retrying without skip-frame")
        # Clean up any partial files from first attempt (no need to rename if we're retrying)
        for img in glob.glob(os.path.join(output_folder, '*.jpg')):
            try:
                os.remove(img)
            except Exception:
                pass
        retry_rc, seconds, speed, retry_stderr_lines, retry_total_duration = _run_ffmpeg(use_skip=False)
        # Update rc, stderr_lines, and total_duration to retry results for codec error detection
        rc = retry_rc
        stderr_lines = retry_stderr_lines
        total_duration = retry_total_duration
    
    # Count images first to see if we have any (even if rc != 0, we might have partial success)
    image_count = len(glob.glob(os.path.join(output_folder, 'img*.jpg')))

    # Container duration may include subtitles extending beyond the video.
    video_duration = probe_video_duration(video_file, ffprobe_path)
    if video_duration is not None:
        total_duration = video_duration

    # Calculate expected number of images based on video duration
    # We need this to determine if the processing was interrupted early
    expected_image_count = 0
    completion_percentage = 0.0
    if total_duration and total_duration > 0:
        # Expected images = video_duration / frame_interval
        expected_image_count = int(total_duration / config.plex_bif_frame_interval)
        if expected_image_count > 0:
            completion_percentage = (image_count / expected_image_count) * 100

    # Check for codec errors after both attempts (with and without skip_frame)
    # If in GPU context and codec error detected, raise exception for worker pool to handle
    if rc != 0 and image_count == 0 and gpu is not None:
        if _detect_codec_error(rc, stderr_lines):
            # Log relevant stderr excerpt for debugging
            stderr_excerpt = '\n'.join(stderr_lines[-5:]) if len(stderr_lines) > 0 else "No stderr output"
            logger.warning(f"GPU processing failed with codec error (exit code {rc}) for {video_file}; will hand off to CPU worker")
            logger.debug(f"FFmpeg stderr excerpt (last 5 lines): {stderr_excerpt}")
            # Clean up any partial files from GPU attempts
            for img in glob.glob(os.path.join(output_folder, '*.jpg')):
                try:
                    os.remove(img)
                except Exception:
                    pass
            # Raise exception to signal worker pool to re-queue for CPU worker
            raise CodecNotSupportedError(f"Codec not supported by GPU for {video_file} (exit code {rc})")

    # CPU fallback: Only perform CPU fallback when not in GPU context (e.g., when gpu is None)
    # This preserves the existing fallback behavior for non-GPU processing paths
    did_cpu_fallback = False
    if rc != 0 and image_count == 0 and gpu is None:
        # Detect if failure is due to unsupported codec (even on CPU, for edge cases)
        if _detect_codec_error(rc, stderr_lines):
            logger.warning(f"Processing failed with codec error (exit code {rc}) for {video_file}; file may be corrupted or unsupported")
            # For CPU context, we can't fallback further, so just log and continue
            # The function will return failure status

    # Rename images only after all retries and error checks are complete
    # This ensures we don't rename images that will be cleaned up due to errors
    if image_count > 0:
        # Rename images from img-*.jpg format to timestamp-based names
        for image in glob.glob(f'{output_folder}/img*.jpg'):
            frame_no = int(os.path.basename(image).strip('-img').strip('.jpg')) - 1
            frame_second = frame_no * config.plex_bif_frame_interval
            os.rename(image, os.path.join(output_folder, f'{frame_second:010d}.jpg'))
        # Re-count after renaming to get final count (includes both renamed and any existing timestamped images)
        image_count = len(glob.glob(os.path.join(output_folder, '*.jpg')))

    hw = (gpu is not None and not did_cpu_fallback)

    # Determine success criteria:
    # 1. Must have generated at least some images
    # 2. If we know the expected count, must have at least 90% completion
    #    (to avoid marking interrupted/incomplete processing as successful)
    # 3. If we don't know expected count (total_duration=0), accept any images (legacy behavior)
    MIN_COMPLETION_PERCENTAGE = 90.0

    if expected_image_count > 0:
        # We know how many images we should have - check completion percentage
        success = completion_percentage >= MIN_COMPLETION_PERCENTAGE
    else:
        # Fallback: if we couldn't determine expected count, accept any images
        success = image_count > 0

    # Check for GPU partial failures: hardware decoder crashed partway through
    # (e.g., VAAPI "Failed to sync surface" producing only 19% of expected images)
    # The image_count == 0 check above only catches total failures; this catches partial ones
    if not success and gpu is not None and rc != 0:
        if _detect_codec_error(rc, stderr_lines):
            stderr_excerpt = '\n'.join(stderr_lines[-5:]) if stderr_lines else "No stderr output"
            logger.warning(f"GPU hardware decoder failed partially for {video_file} "
                          f"(exit code {rc}, {image_count}/{expected_image_count} images); "
                          f"will hand off to CPU worker")
            logger.debug(f"FFmpeg stderr excerpt (last 5 lines): {stderr_excerpt}")
            # Clean up any partial/renamed images
            for img in glob.glob(os.path.join(output_folder, '*.jpg')):
                try:
                    os.remove(img)
                except Exception:
                    pass
            raise CodecNotSupportedError(
                f"GPU hardware decoder failed for {video_file} (exit code {rc}, "
                f"{image_count}/{expected_image_count} images)"
            )

    if success:
        fallback_suffix = " (CPU fallback)" if did_cpu_fallback else (" (retry no-skip)" if did_retry else "")
        completion_info = f" ({completion_percentage:.1f}% of expected {expected_image_count})" if expected_image_count > 0 else ""
        logger.info(f'Generated Video Preview for {video_file} HW={hw} TIME={seconds}seconds SPEED={speed} IMAGES={image_count}{completion_info}{fallback_suffix}')

        # If FFmpeg exited with non-zero but we got images, log as debug (not error)
        # This commonly happens with SIGTERM (exit 255) during graceful shutdown
        if rc != 0:
            logger.debug(f'FFmpeg exited with code {rc} but successfully generated {image_count} images for {video_file}')
    else:
        fallback_suffix = " (after CPU fallback)" if did_cpu_fallback else (" after retry" if did_retry else "")

        # Provide detailed failure reason based on completion percentage
        if image_count == 0:
            logger.error(f'Failed to generate thumbnails for {video_file}; 0 images produced{fallback_suffix}')
        elif expected_image_count > 0 and completion_percentage < MIN_COMPLETION_PERCENTAGE:
            logger.error(f'Incomplete thumbnail generation for {video_file}; only {image_count}/{expected_image_count} images ({completion_percentage:.1f}%) produced - need {MIN_COMPLETION_PERCENTAGE}%{fallback_suffix}')
            logger.error(f'FFmpeg exit code: {rc}')

            # Log last 10 lines of stderr to understand why FFmpeg stopped early
            if stderr_lines:
                stderr_excerpt = '\n'.join(stderr_lines[-10:])
                logger.error(f'FFmpeg stderr (last 10 lines):\n{stderr_excerpt}')
            else:
                logger.error('No FFmpeg stderr output available')

            # Clean up incomplete images so they can be regenerated
            logger.info(f'Cleaning up {image_count} incomplete thumbnail images from {output_folder}')
            for img in glob.glob(os.path.join(output_folder, '*.jpg')):
                try:
                    os.remove(img)
                except Exception as e:
                    logger.warning(f'Failed to remove incomplete image {img}: {e}')
            image_count = 0  # Update count after cleanup
        else:
            logger.error(f'Failed to generate thumbnails for {video_file}; {image_count} images produced{fallback_suffix}')

        # Log FFmpeg error details only when we truly failed (no images generated)
        if rc != 0:
            logger.error(f'FFmpeg failed with return code {rc} for {video_file}')

            # Check for permission-related errors in FFmpeg output
            permission_keywords = ['permission denied', 'access denied']
            permission_errors = []
            for line in stderr_lines:
                line_lower = line.lower()
                for keyword in permission_keywords:
                    if keyword.lower() in line_lower:
                        permission_errors.append(line.strip())
                        break

            # Log permission errors at INFO level so users can see them without DEBUG
            if permission_errors:
                logger.info(f'Permission error detected while processing {video_file}:')
                for error_line in permission_errors[:3]:  # Show up to 3 permission error lines
                    logger.info(f'  {error_line}')
                if len(permission_errors) > 3:
                    logger.info(f'  ... and {len(permission_errors) - 3} more permission-related error(s)')

            # Always log full FFmpeg output at DEBUG level for detailed troubleshooting
            if logger.level("DEBUG").no <= logger._core.min_level:
                logger.debug(f"FFmpeg output ({len(stderr_lines)} lines):")
                for i, line in enumerate(stderr_lines[-10:]):
                    logger.debug(f"  {i+1:3d}: {line}")

    # Build error detail string for failed processing (persisted to DB by caller)
    error_detail = None
    if not success:
        parts = []
        if rc != 0:
            parts.append(f"FFmpeg exit code {rc}")
        if image_count == 0:
            parts.append("0 images produced")
        elif expected_image_count > 0:
            parts.append(f"{image_count}/{expected_image_count} images ({completion_percentage:.1f}%)")
        if stderr_lines:
            # Include last 3 meaningful stderr lines (skip blank/progress lines)
            meaningful = [l.strip() for l in stderr_lines if l.strip() and 'frame=' not in l and 'size=' not in l]
            excerpt = meaningful[-3:] if meaningful else stderr_lines[-3:]
            parts.append("stderr: " + " | ".join(excerpt))
        error_detail = "; ".join(parts) if parts else "Unknown failure"

    return success, image_count, hw, seconds, speed, error_detail


def _setup_bundle_paths(bundle_hash: str, config: Config) -> Tuple[str, str, str]:
    """
    Set up all bundle-related paths.

    Args:
        bundle_hash: Bundle hash from Plex
        config: Configuration object
        
    Returns:
        Tuple of (indexes_path, index_bif, tmp_path)
    """
    bundle_file = sanitize_path(f'{bundle_hash[0]}/{bundle_hash[1::1]}.bundle')
    bundle_path = sanitize_path(os.path.join(config.plex_config_folder, 'Media', 'localhost', bundle_file))
    indexes_path = sanitize_path(os.path.join(bundle_path, 'Contents', 'Indexes'))
    index_bif = sanitize_path(os.path.join(indexes_path, 'index-sd.bif'))
    tmp_path = sanitize_path(os.path.join(config.working_tmp_folder, bundle_hash))
    return indexes_path, index_bif, tmp_path


def _ensure_directories(indexes_path: str, tmp_path: str, media_file: str) -> bool:
    """
    Ensure required directories exist.
    
    Args:
        indexes_path: Path to indexes directory
        tmp_path: Path to temporary directory
        media_file: Media file path for error messages
        
    Returns:
        True if directories are ready, False if creation failed
    """
    if not os.path.isdir(indexes_path):
        try:
            os.makedirs(indexes_path)
        except PermissionError as e:
            logger.error(f'Permission denied creating index path {indexes_path} for {media_file}: {e}')
            logger.info(f'Please check directory permissions for: {os.path.dirname(indexes_path)}')
            return False
        except OSError as e:
            logger.error(f'Error generating images for {media_file}. `{type(e).__name__}:{str(e)}` error when creating index path {indexes_path}')
            return False
    
    if not os.path.isdir(tmp_path):
        try:
            os.makedirs(tmp_path)
        except PermissionError as e:
            logger.error(f'Permission denied creating tmp path {tmp_path} for {media_file}: {e}')
            logger.info(f'Please check directory permissions for: {os.path.dirname(tmp_path)}')
            return False
        except OSError as e:
            logger.error(f'Error generating images for {media_file}. `{type(e).__name__}:{str(e)}` error when creating tmp path {tmp_path}')
            return False
    
    return True


def _cleanup_temp_directory(tmp_path: str) -> None:
    """
    Clean up temporary directory, logging warnings on failure.
    
    Args:
        tmp_path: Path to temporary directory
    """
    try:
        if os.path.exists(tmp_path):
            shutil.rmtree(tmp_path)
    except Exception as cleanup_error:
        logger.warning(f"Failed to clean up temp directory {tmp_path}: {cleanup_error}")


def _generate_and_save_bif(media_file: str, tmp_path: str, index_bif: str, 
                           gpu: Optional[str], gpu_device_path: Optional[str], 
                           config: Config, progress_callback=None) -> None:
    """
    Generate images and create BIF file.
    
    Args:
        media_file: Path to media file
        tmp_path: Temporary directory for images
        index_bif: Path to output BIF file
        gpu: GPU type for acceleration
        gpu_device_path: GPU device path
        config: Configuration object
        progress_callback: Callback function for progress updates
        
    Raises:
        CodecNotSupportedError: If codec is not supported by GPU
        RuntimeError: If thumbnail generation produced 0 images
    """
    try:
        gen_result = generate_images(media_file, tmp_path, gpu, gpu_device_path, config, progress_callback)
    except CodecNotSupportedError:
        # Clean up temp directory before re-raising
        _cleanup_temp_directory(tmp_path)
        raise
    except Exception as e:
        logger.error(f'Error generating images for {media_file}. `{type(e).__name__}:{str(e)}` error when generating images')
        _cleanup_temp_directory(tmp_path)
        raise RuntimeError(f"Failed to generate images: {e}")
    
    # Determine image count and error detail from result or by scanning
    image_count = 0
    error_detail = None
    if isinstance(gen_result, tuple) and len(gen_result) >= 2:
        success, image_count = bool(gen_result[0]), int(gen_result[1])
        if len(gen_result) >= 6:
            error_detail = gen_result[5]
    else:
        if os.path.isdir(tmp_path):
            image_count = len(glob.glob(os.path.join(tmp_path, '*.jpg')))

    if image_count == 0:
        logger.error(f'No thumbnails generated for {media_file}; skipping BIF creation')
        _cleanup_temp_directory(tmp_path)
        if error_detail:
            raise RuntimeError(f"FFmpeg failed for {media_file}: {error_detail}")
        raise RuntimeError(f"Thumbnail generation produced 0 images for {media_file}")
    
    # Generate BIF file
    try:
        generate_bif(index_bif, tmp_path, config)
    except PermissionError as e:
        # Remove BIF if generation failed
        try:
            if os.path.exists(index_bif):
                os.remove(index_bif)
        except Exception as remove_error:
            logger.warning(f"Failed to remove failed BIF file {index_bif}: {remove_error}")
        logger.error(f'Permission denied generating BIF file {index_bif} for {media_file}: {e}')
        logger.info(f'Please check write permissions for: {os.path.dirname(index_bif)}')
        raise
    except Exception as e:
        # PermissionError is already handled above, so this catches other exceptions
        logger.error(f'Error generating images for {media_file}. `{type(e).__name__}:{str(e)}` error when generating bif')
        # Remove BIF if generation failed
        try:
            if os.path.exists(index_bif):
                os.remove(index_bif)
        except Exception as remove_error:
            logger.warning(f"Failed to remove failed BIF file {index_bif}: {remove_error}")
        raise


def generate_bif(bif_filename: str, images_path: str, config: Config) -> None:
    """
    Build a .bif file from thumbnail images.
    
    Args:
        bif_filename: Path to output .bif file
        images_path: Directory containing .jpg thumbnail images
        config: Configuration object
        
    Raises:
        PermissionError: If permission denied accessing files or directories
    """
    magic = [0x89, 0x42, 0x49, 0x46, 0x0d, 0x0a, 0x1a, 0x0a]
    version = 0

    try:
        images = [img for img in os.listdir(images_path) if os.path.splitext(img)[1] == '.jpg']
    except PermissionError as e:
        logger.error(f'Permission denied reading images directory {images_path}: {e}')
        logger.info(f'Please check read permissions for: {images_path}')
        raise
    images.sort()

    try:
        f = open(bif_filename, "wb")
    except PermissionError as e:
        logger.error(f'Permission denied writing BIF file {bif_filename}: {e}')
        logger.info(f'Please check write permissions for: {os.path.dirname(bif_filename)}')
        raise
    
    try:
        with f:
            array.array('B', magic).tofile(f)
            f.write(struct.pack("<I", version))
            f.write(struct.pack("<I", len(images)))
            f.write(struct.pack("<I", 1000 * config.plex_bif_frame_interval))
            array.array('B', [0x00 for x in range(20, 64)]).tofile(f)

            bif_table_size = 8 + (8 * len(images))
            image_index = 64 + bif_table_size
            timestamp = 0

            # Get the length of each image
            for image in images:
                try:
                    statinfo = os.stat(os.path.join(images_path, image))
                except PermissionError as e:
                    logger.error(f'Permission denied reading image file {os.path.join(images_path, image)}: {e}')
                    logger.info(f'Please check read permissions for: {images_path}')
                    raise
                f.write(struct.pack("<I", timestamp))
                f.write(struct.pack("<I", image_index))
                timestamp += 1
                image_index += statinfo.st_size

            f.write(struct.pack("<I", 0xffffffff))
            f.write(struct.pack("<I", image_index))

            # Now copy the images
            for image in images:
                try:
                    with open(os.path.join(images_path, image), "rb") as img_file:
                        data = img_file.read()
                except PermissionError as e:
                    logger.error(f'Permission denied reading image file {os.path.join(images_path, image)}: {e}')
                    logger.info(f'Please check read permissions for: {images_path}')
                    raise
                f.write(data)
    except PermissionError:
        # Re-raise PermissionError (already logged above)
        raise
    logger.debug(f'Generated BIF file: {bif_filename}')


def process_item(item_key: str, gpu: Optional[str], gpu_device_path: Optional[str], 
                config: Config, plex, progress_callback=None) -> None:
    """
    Process a single media item: generate thumbnails and BIF file.
    
    This is the core processing function that handles:
    - Plex API queries
    - Path mapping for remote generation
    - Bundle hash generation
    - Plex directory structure creation
    - Thumbnail generation with FFmpeg
    - BIF file creation
    - Cleanup
    
    Args:
        item_key: Plex media item key
        gpu: GPU type for acceleration
        gpu_device_path: GPU device path
        config: Configuration object
        plex: Plex server instance
        progress_callback: Callback function for progress updates
    """
    # Query media parts directly from database (no Plex API call needed!)
    from .plex_client import get_media_parts_from_database

    media_parts_data = get_media_parts_from_database(config.plex_config_folder, int(item_key))

    if not media_parts_data:
        # No media parts found in database - item may not exist or was deleted
        logger.info(f"Item {item_key} has no media parts in database - may have been deleted. Skipping.")
        raise ItemNotFoundError(f"Item {item_key} has no media parts in Plex database")

    scopes = getattr(config, "preview_part_scopes", {})
    scope = scopes.get(str(item_key)) if isinstance(scopes, dict) else None
    if scope is not None:
        media_parts_data = [(path, bundle) for path, bundle in media_parts_data if path in scope]
        if not media_parts_data:
            raise ItemNotFoundError("Selected cached media versions are no longer present")

    # Track if we successfully processed at least one media part
    processed_any = False
    processing_error = None
    skip_reasons = []  # Collect specific skip/error reasons per media part

    for plex_file_path, bundle_hash in media_parts_data:
        # We now have both file path and bundle hash from the database
        if not plex_file_path:
            logger.warning(f'Skipping media part with no file path in item {item_key}')
            skip_reasons.append("Media part has no file path in Plex database")
            continue

        logger.debug(f'Processing media part: {plex_file_path} (hash: {bundle_hash})')

        if not bundle_hash:
            logger.warning(f"No bundle hash found in database for {plex_file_path}")

        # Apply path mapping
        media_file = sanitize_path(plex_file_path)
        
        if config.plex_path_mappings:
            # Sort mappings by length of remote path (descending) to ensure most specific match wins
            sorted_mappings = sorted(config.plex_path_mappings, key=lambda x: len(x[0]), reverse=True)
            for remote, local in sorted_mappings:
                if remote in plex_file_path:
                    media_file = sanitize_path(plex_file_path.replace(remote, local, 1))
                    break
        elif config.plex_videos_path_mapping and config.plex_local_videos_path_mapping:
            # Fallback for legacy behavior (though load_config should have populated plex_path_mappings)
            media_file = sanitize_path(plex_file_path.replace(config.plex_videos_path_mapping, config.plex_local_videos_path_mapping))

        # Validate bundle_hash has sufficient length (at least 2 characters)
        if not bundle_hash or len(bundle_hash) < 2:
            hash_value = f'"{bundle_hash}"' if bundle_hash else '(empty)'
            reason = f'Invalid or missing bundle hash {hash_value} for {media_file}'
            logger.warning(f'Skipping {media_file} due to invalid or missing bundle hash (API and database): {hash_value} (length: {len(bundle_hash) if bundle_hash else 0}, required: >= 2)')
            skip_reasons.append(reason)
            continue

        if not os.path.isfile(media_file):
            # Build specific error reason
            if os.path.islink(media_file):
                try:
                    symlink_target = os.readlink(media_file)
                    reason = f'Broken symlink: {media_file} -> {symlink_target} (target not found)'
                except OSError:
                    reason = f'Broken symlink: {media_file} (cannot read target)'
            elif os.path.exists(media_file):
                reason = f'Path exists but is not a file: {media_file}'
            else:
                reason = f'File not found: {media_file}'
                if media_file != plex_file_path:
                    reason += f' (mapped from {plex_file_path})'

            logger.warning(f'Skipping: {reason}')
            skip_reasons.append(reason)
            logger.debug(f'Original Plex path: {plex_file_path}')
            logger.debug(f'Mapped path: {media_file}')

            # Check if parent directory exists to help debug mapping issues
            parent_dir = os.path.dirname(media_file)
            if os.path.exists(parent_dir):
                logger.debug(f'Parent directory exists: {parent_dir}')
                try:
                    # List directory contents (limit to first 10 items)
                    contents = os.listdir(parent_dir)
                    logger.debug(f'Directory contents (first 10): {contents[:10]}')
                except Exception as e:
                    logger.debug(f'Could not list directory contents: {e}')
            else:
                logger.debug(f'Parent directory does NOT exist: {parent_dir}')

                # Walk up path to find first existing directory
                current_path = parent_dir
                while current_path and current_path != '/':
                    parent = os.path.dirname(current_path)
                    if os.path.exists(parent):
                        logger.debug(f'Found existing ancestor directory: {parent}')
                        try:
                             logger.debug(f'Contents of {parent} (first 10): {os.listdir(parent)[:10]}')
                        except:
                             pass
                        break
                    current_path = parent
            continue

        try:
            indexes_path, index_bif, tmp_path = _setup_bundle_paths(bundle_hash, config)
            logger.debug(f"Bundle paths for {media_file}: hash={bundle_hash}, BIF={index_bif}")
        except Exception as e:
            reason = f'Bundle path error for {media_file}: {type(e).__name__}: {str(e)}'
            logger.error(f'Error generating bundle_file for {media_file} due to {type(e).__name__}:{str(e)}')
            skip_reasons.append(reason)
            continue

        if os.path.isfile(index_bif):
            if config.regenerate_thumbnails:
                logger.debug(f'Deleting existing BIF file at {index_bif} to regenerate thumbnails for {media_file}')
                try:
                    os.remove(index_bif)
                except Exception as e:
                    reason = f'Cannot delete existing BIF for {media_file}: {type(e).__name__}: {str(e)}'
                    logger.error(f'Error {type(e).__name__} deleting index file {media_file}: {str(e)}')
                    skip_reasons.append(reason)
                    continue
            else:
                # BIF already exists and we're not regenerating - SKIP this part
                # This ensures only missing BIF files are processed when an item has multiple parts
                # (e.g., if 1080p BIF exists, only generate 4K BIF)
                logger.debug(f'BIF already exists, skipping generation: {index_bif}')
                processed_any = True
                continue

        # BIF doesn't exist or was deleted for regeneration - generate it
        logger.debug(f'Generating thumbnails for {media_file} -> {index_bif}')

        # Ensure directories exist
        if not _ensure_directories(indexes_path, tmp_path, media_file):
            skip_reasons.append(f'Failed to create output directories for {media_file}')
            continue

        # Wrap progress callback to include bundle_hash and input file size
        part_progress_callback = None
        if progress_callback:
            try:
                file_size_bytes = os.path.getsize(media_file)
            except OSError:
                file_size_bytes = 0

            def part_progress_callback(*args, **kwargs):
                kwargs['bundle_hash'] = bundle_hash
                kwargs['input_file_size'] = file_size_bytes
                return progress_callback(*args, **kwargs)

        # Generate images and create BIF file
        try:
            _generate_and_save_bif(media_file, tmp_path, index_bif, gpu, gpu_device_path,
                                  config, part_progress_callback)
            # Mark that we successfully processed this media part
            processed_any = True
        except CodecNotSupportedError as e:
            # Codec error for this specific part - log and continue to next part
            # Don't stop processing other parts just because one has an unsupported codec
            logger.warning(f'Codec not supported for {media_file}: {str(e)}')
            logger.warning(f'Continuing to process remaining parts of item {item_key}')
            processing_error = e
            continue
        except RuntimeError as e:
            # RuntimeError from _generate_and_save_bif means generation failed
            # Store error and continue to next media part
            logger.error(f'Error processing {media_file}: {str(e)}')
            processing_error = e
            continue
        except Exception as e:
            logger.error(f'Error processing {media_file}: {type(e).__name__}: {str(e)}')
            processing_error = e
            continue
        finally:
            # Always clean up temp directory (may already be cleaned up by _generate_and_save_bif)
            _cleanup_temp_directory(tmp_path)

    # After processing all media parts, check results:
    # For multi-part items: allow partial success (some parts with BIF, some failed)
    # For single-part items: must succeed to avoid marking as completed when actually failed
    if not processed_any:
        # No parts were successfully processed (or skipped with existing BIF)
        # This means all parts failed or were skipped without existing BIFs
        if processing_error is not None:
            # Prepend skip reasons to provide full context
            if skip_reasons:
                detail = "; ".join(skip_reasons)
                raise type(processing_error)(f"{str(processing_error)} [also skipped: {detail}]")
            raise processing_error
        elif skip_reasons:
            detail = "; ".join(skip_reasons)
            raise RuntimeError(detail)
        else:
            raise RuntimeError(f"No media parts were successfully processed for item {item_key}. All parts were skipped.")
    # Note: If processed_any is True (at least one part has a BIF, either existing or newly created),
    # we allow the item to succeed even if other parts failed. The UI will show per-part status
    # based on BIF file existence. This allows multi-part items to have mixed success/failure states.
