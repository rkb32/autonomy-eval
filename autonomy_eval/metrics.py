"""Turn one log into a FlightSummary: who flew, on what firmware, and a flat set of comparable numbers.

Only what happens in flight is counted. Pre-flight messages (boot banners, calibration, pre-arm
checks) repeat a varying number of times depending on when recording started and on how fast the
operator or test harness tried to arm, so their counts are noise; only their presence is kept.

Continuous signals use the 95th percentile over the flight rather than the maximum, because a
single-sample peak is the noisiest statistic a signal has.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable

from .telemetry import Armed, Corrupt, Mode, Param, Reboot, Record, Sample, Text, VehicleType, is_dataflash, is_ulog, read

INFO, DEBUG = 6, 7  # MAV_SEVERITY levels; text with no severity is treated as INFO
GRACE_S = 1.0     # heartbeats are 1 Hz, so the armed flag can lag the arm message by up to a second
# ArduPilot names its pre-arm check failures; they are pre-flight by definition, whatever their timestamp.
DUPLICATE_WINDOW_S = 0.5  # the same text logged again within this window is the same event (see the event count)
PREFLIGHT_PREFIXES = ("PreArm:", "Arm:")
VERSION_RE = re.compile(r"^(Ardu\w+|Rover|Copter|Plane|Sub|Blimp) V(\S+)(?: \((\w+)\))?")

WORSE_IF_HIGHER = {
    "armed_time_s", "xtrack_max_m", "xtrack_mean_m", "xtrack_p95_m", "ekf_vel_var_p95",
    "ekf_pos_horiz_var_p95", "ekf_pos_vert_var_p95", "ekf_compass_var_p95", "vibe_p95",
    "clip_total", "gps_hdop_p95", "errors", "warnings", "reboots",
    "pos_err_mean_m", "pos_err_p95_m", "att_err_p95_deg",
    "step_overshoot_max_pct", "step_settle_max_s", "step_ss_err_max_m",
    "nees_pos_n", "nees_pos_e", "nees_pos_d", "nees_vel_n", "nees_vel_e", "nees_vel_d",
    "innov_vn_p95", "innov_ve_p95", "innov_vd_p95", "innov_pn_p95", "innov_pe_p95", "innov_pd_p95",
    "margin_unmeasurable",
}
WORSE_IF_LOWER = {"missions_completed", "waypoints_reached", "gps_sats_min", "batt_min_v",
                  "margin_pm_deg", "margin_gm_db"}


@dataclass
class FlightSummary:
    source: str
    vehicle: str | None = None
    firmware: str | None = None
    mav_type: int | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    events: dict[str, int] = field(default_factory=dict)       # in-flight messages, counted
    preflight: list[str] = field(default_factory=list)         # pre-flight messages, presence only
    severity: dict[str, int] = field(default_factory=dict)     # most severe level seen per message kind
    quality: dict[str, float] = field(default_factory=dict)    # about the recording, not the vehicle
    params: dict[str, float] = field(default_factory=dict)     # parameter values the vehicle flew with (.bin only)
    event_first: dict[str, float] = field(default_factory=dict)  # seconds into the flight when each in-flight message first appeared

    @property
    def label(self) -> str:
        # A title is set by the app when several runs share a firmware label, so each one can still be told apart.
        return getattr(self, "title", None) or self.firmware or Path(self.source).stem

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "FlightSummary":
        """Load a saved summary. Refuses unknown keys and wrong types instead of crashing later in compare()."""
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("summary JSON must be an object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"summary JSON has unknown fields: {', '.join(unknown)}")
        if "source" not in data:
            raise ValueError("summary JSON has no 'source' field")
        for name in ("metrics", "params", "quality"):
            value = data.get(name, {})
            if not isinstance(value, dict):
                raise ValueError(f"summary field '{name}' must be an object")
        for k, v in data.get("metrics", {}).items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"metric '{k}' must be a number, got {type(v).__name__}")
        return cls(**data)


def normalize_event(text: str) -> str:
    """'Reached waypoint #4' and 'Reached waypoint #7' are the same kind of event; 'EKF3' stays 'EKF3'."""
    text = re.sub(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{6,}\b", "<hex>", text)
    return re.sub(r"(?<![A-Za-z])-?\d+(?:\.\d+)?", "N", text).strip()


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def in_intervals(t: float, intervals: list[tuple[float, float]], grace: float = GRACE_S) -> bool:
    return any(start - grace <= t <= end + grace for start, end in intervals)


def summarize(path: str | Path) -> FlightSummary:
    s = summarize_records(read(path), str(path))
    if is_ulog(path):
        from .ulog import identity
        s.vehicle, s.firmware = identity(path)
        s.quality["format"] = "ulog"
    else:
        s.quality["format"] = "dataflash" if is_dataflash(path) else "tlog"
    if s.quality["format"] != "tlog":
        # "Mission Complete" is only in MAVLink telemetry text. DataFlash and ULog never carry it,
        # so reporting 0 there would look like a real value. Absent means not measured.
        s.metrics.pop("missions_completed", None)
    return s


def summarize_records(records: Iterable[Record], source: str) -> FlightSummary:
    s = FlightSummary(source=source)
    texts: list[Text] = []
    flights: list[tuple[float, float]] = []
    armed, armed_since, last_mode, mode_changes = False, 0.0, None, 0
    series: dict[str, list[float]] = {
        k: [] for k in ("xtrack", "pos_err", "att_err", "ekf_vel", "ekf_ph", "ekf_pv", "ekf_mag", "vibe", "hdop")}
    sats: list[float] = []
    batt: list[float] = []
    clip = corrupt = reboots = 0
    saw_armed = False      # a log with no arming records has no armed time, so the flight count means nothing
    end = 0.0

    for rec in records:
        t = rec.t
        end = max(end, t)
        if isinstance(rec, Text):
            m = VERSION_RE.match(rec.text)
            if m:
                s.vehicle, s.firmware = m.group(1), m.group(3) or s.firmware
            else:
                texts.append(rec)
        elif isinstance(rec, Corrupt):
            corrupt += 1
        elif isinstance(rec, Reboot):
            reboots += 1
            if armed:                          # a reboot ends the flight, whatever the last heartbeat said
                flights.append((armed_since, t))
                armed = False
        elif isinstance(rec, VehicleType):
            s.mav_type = rec.mav_type
        elif isinstance(rec, Param):
            s.params[rec.name] = rec.value            # the last value wins: that is what it ended up flying with
        elif isinstance(rec, Armed):
            saw_armed = True
            if rec.armed and not armed:
                armed_since = t
            elif armed and not rec.armed:
                flights.append((armed_since, t))
            armed = rec.armed
        elif isinstance(rec, Mode):
            if armed and last_mode is not None and rec.mode != last_mode:
                mode_changes += 1
            last_mode = rec.mode
        elif isinstance(rec, Sample) and armed:
            if rec.name == "clip":
                clip = max(clip, rec.value)
            elif rec.name == "sats":
                sats.append(rec.value)
            elif rec.name == "batt":
                batt.append(rec.value)
            else:
                series[rec.name].append(rec.value)
    if armed:
        flights.append((armed_since, end))

    events: Counter[str] = Counter()
    event_first: dict[str, float] = {}
    preflight: set[str] = set()
    errors = warnings = missions = waypoints = 0
    severity: dict[str, int] = {}
    last_counted: dict[str, float] = {}
    for x in texts:
        key = normalize_event(x.text)
        level = INFO if x.severity is None else x.severity
        severity[key] = min(severity.get(key, DEBUG), level)
        if x.text.startswith(PREFLIGHT_PREFIXES) or not in_intervals(x.t, flights):
            preflight.add(key)
            continue
        # 58 of 60 SITL flights log "Mission: 1 Takeoff" twice, 2.5 ms apart. That is one event. Counting both
        # made the exact-count check flag the two flights that logged it once.
        if key not in event_first:
            start = next(a for a, b in flights if a - GRACE_S <= x.t <= b + GRACE_S)
            event_first[key] = round(max(0.0, x.t - start), 1)
        # Every counter below sits behind the same duplicate check. Otherwise "Radio failsafe" logged twice
        # 2 ms apart counts once as an event and twice as a warning.
        # A repeat inside the window is the same event. If it is more severe than the level it was counted at,
        # move that one error/warning count to the worse level, so it is neither double-counted nor lost.
        prev = last_counted.get(x.text)
        if prev is None or abs(x.t - prev[0]) >= DUPLICATE_WINDOW_S:
            events[key] += 1
            last_counted[x.text] = (x.t, level)
            errors += level <= 3
            warnings += level == 4
            missions += x.text.startswith("Mission Complete")
            waypoints += x.text.startswith(("Reached waypoint", "Reached command"))     # Rover/Plane, Copter
        elif level < prev[1]:
            errors += (level <= 3) - (prev[1] <= 3)
            warnings += (level == 4) - (prev[1] == 4)
            last_counted[x.text] = (prev[0], level)

    xt, pe = series["xtrack"], series["pos_err"]
    raw = {
        "armed_time_s": sum(b - a for a, b in flights),
        "flights": len(flights),
        "reboots": reboots,
        "mode_changes": mode_changes,
        "missions_completed": missions,
        "waypoints_reached": waypoints,
        "errors": errors,
        "warnings": warnings,
        "xtrack_mean_m": sum(xt) / len(xt) if xt else None,
        "xtrack_p95_m": percentile(xt, 0.95),
        "xtrack_max_m": max(xt) if xt else None,
        "pos_err_mean_m": sum(pe) / len(pe) if pe else None,
        "pos_err_p95_m": percentile(pe, 0.95),
        "att_err_p95_deg": percentile(series["att_err"], 0.95),
        "ekf_vel_var_p95": percentile(series["ekf_vel"], 0.95),
        "ekf_pos_horiz_var_p95": percentile(series["ekf_ph"], 0.95),
        "ekf_pos_vert_var_p95": percentile(series["ekf_pv"], 0.95),
        "ekf_compass_var_p95": percentile(series["ekf_mag"], 0.95),
        "vibe_p95": percentile(series["vibe"], 0.95),
        "clip_total": clip,
        "gps_sats_min": min(sats) if sats else None,
        "gps_hdop_p95": percentile(series["hdop"], 0.95),
        "batt_min_v": min(batt) if batt else None,
    }
    s.metrics = {k: round(float(v), 4) for k, v in raw.items() if v is not None}
    s.events = dict(sorted(events.items()))
    s.event_first = dict(sorted(event_first.items()))
    s.preflight = sorted(preflight)
    s.severity = dict(sorted(severity.items()))
    s.quality = {"log_duration_s": round(end, 1), "corrupt_frames": corrupt}
    if not saw_armed:
        s.quality["no_armed_state"] = 1.0
    return s


# Metric name -> the sampled signal it summarizes, so the app can plot that metric through the flight.
METRIC_SERIES = {
    "xtrack_mean_m": "xtrack", "xtrack_p95_m": "xtrack", "xtrack_max_m": "xtrack",
    "pos_err_mean_m": "pos_err", "pos_err_p95_m": "pos_err", "att_err_p95_deg": "att_err",
    "vibe_p95": "vibe", "ekf_vel_var_p95": "ekf_vel", "ekf_pos_horiz_var_p95": "ekf_ph",
    "ekf_pos_vert_var_p95": "ekf_pv", "ekf_compass_var_p95": "ekf_mag",
    "gps_hdop_p95": "hdop", "gps_sats_min": "sats", "batt_min_v": "batt",
}


def timeline(path: str | Path) -> dict[str, dict[int, float]]:
    """Each signal in METRIC_SERIES, averaged per second since arming. In-flight samples only, as in summarize()."""
    records = list(read(path))
    flights: list[tuple[float, float]] = []
    armed, armed_since, end = False, 0.0, 0.0
    for rec in records:
        end = max(end, rec.t)
        if isinstance(rec, Reboot) and armed:
            flights.append((armed_since, rec.t))
            armed = False
        elif isinstance(rec, Armed):
            if rec.armed and not armed:
                armed_since = rec.t
            elif armed and not rec.armed:
                flights.append((armed_since, rec.t))
            armed = rec.armed
    if armed:
        flights.append((armed_since, end))

    wanted = set(METRIC_SERIES.values())
    sums: dict[str, dict[int, list[float]]] = {}
    for rec in records:
        if not isinstance(rec, Sample) or rec.name not in wanted:
            continue
        for start, _stop in flights:
            if start - GRACE_S <= rec.t <= _stop + GRACE_S:
                acc = sums.setdefault(rec.name, {}).setdefault(max(0, int(rec.t - start)), [0.0, 0])
                acc[0] += rec.value
                acc[1] += 1
                break
    return {name: {sec: total / n for sec, (total, n) in per.items()} for name, per in sums.items()}


def timeline_band(candidate: dict[int, float], baselines: list[dict[int, float]]) -> tuple[list[tuple[int, float]], list[tuple[int, float, float]]]:
    """The candidate's line, and the baseline min-max band at each second where two or more baselines have data."""
    line = sorted(candidate.items())
    band = []
    for sec in sorted({s for b in baselines for s in b}):
        vals = [b[sec] for b in baselines if sec in b]
        if len(vals) >= 2:
            band.append((sec, min(vals), max(vals)))
    return line, band


def load(path: str | Path) -> FlightSummary:
    """A raw .tlog or .bin log, or a summary saved earlier with `autonomy-eval summarize -o` (so CI need not re-parse history)."""
    p = Path(path)
    if p.suffix == ".json":
        return FlightSummary.from_json(p.read_text())
    return summarize(p)
