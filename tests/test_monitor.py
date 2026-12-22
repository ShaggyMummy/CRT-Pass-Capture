from crtpass.monitor import RunMonitor, format_hms


def test_format_hms():
    assert format_hms(None) == "--:--"
    assert format_hms(75) == "01:15"
    assert format_hms(3661) == "1:01:01"


def test_progress_eta_and_pause():
    mon = RunMonitor()
    mon.start(now=100.0, total_frames=10, passes_per_frame=3)
    assert mon.total_passes == 30
    assert mon.eta(100.0) is None
    for i in range(6):
        mon.note_pass(100.0 + i, frame_index=i // 3, pass_index=i % 3, pass_name="RGB"[i % 3])
    assert mon.captures_done == 6
    assert abs(mon.progress() - 0.2) < 1e-9
    # 6 passes in 10 seconds -> 4 s/pass? elapsed at t=110 is 10s, 24 remaining -> 40s
    eta = mon.eta(110.0)
    assert eta is not None and abs(eta - 40.0) < 1e-6
    mon.pause(110.0)
    assert mon.paused and mon.status == "paused"
    # paused time must not advance elapsed / ETA
    assert abs(mon.elapsed(130.0) - 10.0) < 1e-6
    mon.resume(130.0)
    assert not mon.paused
    assert abs(mon.elapsed(140.0) - 20.0) < 1e-6
    mon.stop(141.0)
    assert mon.stopped and mon.status == "stopped"


def test_finish_when_all_passes_done():
    mon = RunMonitor()
    mon.start(0.0, total_frames=1, passes_per_frame=3)
    for i, name in enumerate("RGB"):
        mon.note_pass(1.0 + i, 0, i, name)
    assert mon.finished and mon.status == "done"
    assert mon.eta(5.0) == 0.0
    snap = mon.snapshot(5.0)
    assert snap["progress"] == 1.0 and snap["eta_hms"] == "00:00"
