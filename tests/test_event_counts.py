"""A message logged twice at the same timestamp is one event, not two.

Copter DataFlash logs "Mission: 1 Takeoff" twice at the same time in 58 of 60 SITL flights. Counting both
copies made the exact-count check flag the other two flights, which logged it once.
"""
from autonomy_eval.metrics import summarize_records
from autonomy_eval.telemetry import Armed, Text

TAKEOFF = "Mission: N Takeoff"


def _flight(texts):
    return summarize_records([Armed(1.0, True), *texts, Armed(20.0, False)], "x.bin")


def test_same_message_at_same_time_counts_once():
    s = _flight([Text(10.0, 6, "Mission: 1 Takeoff"), Text(10.0, 6, "Mission: 1 Takeoff")])
    assert s.events[TAKEOFF] == 1


def test_single_copy_still_counts_once():
    s = _flight([Text(10.0, 6, "Mission: 1 Takeoff")])
    assert s.events[TAKEOFF] == 1


def test_copies_a_few_milliseconds_apart_count_once():
    # The real SITL logs have the two copies 2.5 ms apart (47.324396 s and 47.326895 s), not identical.
    # Times are inside the armed window (1 s to 20 s) so they count as in-flight events.
    s = _flight([Text(10.0, None, "Mission: 1 Takeoff"), Text(10.0025, None, "Mission: 1 Takeoff")])
    assert s.events[TAKEOFF] == 1


def test_same_message_at_different_times_counts_each_time():
    s = _flight([Text(10.0, 6, "Mission: 1 Takeoff"), Text(12.0, 6, "Mission: 1 Takeoff")])
    assert s.events[TAKEOFF] == 2


def test_duplicate_does_not_change_the_flight_count():
    s = _flight([Text(10.0, 6, "Mission: 1 Takeoff"), Text(10.0, 6, "Mission: 1 Takeoff")])
    assert s.metrics["flights"] == 1.0


def test_timestamp_going_backwards_is_a_new_event():
    # A time reset inside one log (e.g. a reboot) must not suppress a later repeat as a duplicate.
    s = _flight([Text(12.0, 6, "Mission: 1 Takeoff"), Text(10.0, 6, "Mission: 1 Takeoff")])
    assert s.events[TAKEOFF] == 2


def test_duplicate_failsafe_text_counts_one_warning():
    # Severity 4 is a warning. A line logged twice 2 ms apart is one event and one warning, not two warnings.
    s = _flight([Text(10.0, 4, "Radio failsafe"), Text(10.002, 4, "Radio failsafe")])
    assert s.events["Radio failsafe"] == 1
    assert s.metrics["warnings"] == 1.0


def test_duplicate_waypoint_text_counts_one_waypoint():
    s = _flight([Text(10.0, 6, "Reached command #2"), Text(10.002, 6, "Reached command #2")])
    assert s.metrics["waypoints_reached"] == 1.0


def test_repeat_at_worse_severity_counts_once_as_the_worse_level():
    # A warning logged again 2 ms later as an error is one event. It counts as one error, not one warning.
    s = _flight([Text(10.0, 4, "Radio failsafe"), Text(10.002, 3, "Radio failsafe")])
    assert s.events["Radio failsafe"] == 1
    assert s.metrics["errors"] == 1.0
    assert s.metrics["warnings"] == 0.0


def test_repeat_at_milder_severity_is_still_one_error():
    s = _flight([Text(10.0, 3, "Radio failsafe"), Text(10.002, 4, "Radio failsafe")])
    assert s.events["Radio failsafe"] == 1
    assert s.metrics["errors"] == 1.0
    assert s.metrics["warnings"] == 0.0
