from harmony_rl_graph.adapters import HmDriver2Adapter


class _DriverStub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def stop_app(self, app_id: str) -> None:
        self.calls.append(("stop_app", app_id))

    def start_app(self, app_id: str) -> None:
        self.calls.append(("start_app", app_id))



def test_hmdriver2_reset_stops_then_starts_target_app() -> None:
    driver = _DriverStub()
    adapter = HmDriver2Adapter(driver=driver, target_app="com.baidu.baiduapp", settle_time=0.0)
    adapter.reset()
    assert driver.calls[:2] == [
        ("stop_app", "com.baidu.baiduapp"),
        ("start_app", "com.baidu.baiduapp"),
    ]
