from __future__ import annotations

import time

from task_manager import TaskManager, TaskSpec


def make_spec(task_id="t1", algo=0):
    return TaskSpec(task_id=task_id, stream_url="rtsp://x", algorithm_code=algo,
                    scenario_ids=[0], detect_areas=[], pol_points=[], do_push_stream=False,
                    push_stream_url="", is_hw_stream=False, common_param={}, callback_url="")


def blocking_runner(spec, stop_event, on_alarm, on_frame):
    while not stop_event.is_set():
        on_frame()
        time.sleep(0.01)


def test_add_and_query():
    tm = TaskManager(runner=blocking_runner, max_concurrency=4)
    ok, msg = tm.add(make_spec())
    assert ok, msg
    rows = tm.query()
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == "t1" and row["state"] == 1
    assert row["algorithmCode"] == [0]
    assert row["msg"] == "正在运行"
    assert row["liveMilliseconds"] >= 0
    tm.shutdown_all()


def test_duplicate_id_rejected():
    tm = TaskManager(runner=blocking_runner, max_concurrency=4)
    assert tm.add(make_spec())[0] is True
    ok, msg = tm.add(make_spec())
    assert ok is False and "id已存在" in msg
    tm.shutdown_all()


def test_concurrency_limit():
    tm = TaskManager(runner=blocking_runner, max_concurrency=1)
    assert tm.add(make_spec("a"))[0] is True
    ok, msg = tm.add(make_spec("b"))
    assert ok is False and "并发" in msg
    tm.shutdown_all()


def test_preflight_failure_leaves_no_task():
    tm = TaskManager(runner=blocking_runner, preflight=lambda spec: (False, "视频流打开失败"), max_concurrency=4)
    ok, msg = tm.add(make_spec())
    assert ok is False and msg == "视频流打开失败"
    assert tm.query() == [] and tm.active_count() == 0


def test_stop_removes_task_and_thread_exits():
    tm = TaskManager(runner=blocking_runner, max_concurrency=4)
    tm.add(make_spec())
    thread = tm._tasks["t1"].thread
    ok, _ = tm.stop("t1")
    assert ok is True
    assert not thread.is_alive()
    assert tm.query() == []


def test_stop_unknown_id():
    tm = TaskManager(runner=blocking_runner, max_concurrency=4)
    ok, msg = tm.stop("nope")
    assert ok is False and "nope" in msg


def test_alarm_handler_receives_alarms():
    received = []

    def alarm_runner(spec, stop_event, on_alarm, on_frame):
        on_alarm({"alarm": 1})
        stop_event.wait(1)

    tm = TaskManager(
        runner=alarm_runner,
        alarm_handler=lambda spec, alarm: received.append((spec.task_id, alarm)),
        max_concurrency=4,
    )
    tm.add(make_spec())
    time.sleep(0.05)
    assert received == [("t1", {"alarm": 1})]
    tm.shutdown_all()
