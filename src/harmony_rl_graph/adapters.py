from __future__ import annotations

from abc import ABC, abstractmethod
import json
import time
from typing import Any

from .graph_types import ActionCandidate
from .runtime_context import extract_hierarchy_context


class BaseUiAdapter(ABC):
    @abstractmethod
    def capture_hierarchy(self) -> dict[str, Any] | list[Any]:
        raise NotImplementedError

    @abstractmethod
    def screen_size(self) -> tuple[int, int]:
        raise NotImplementedError

    @abstractmethod
    def execute_action(self, action: ActionCandidate) -> bool:
        raise NotImplementedError

    def current_app(self) -> str | None:
        return None

    def activate_app(self, app_id: str, ability_name: str | None = None) -> bool:
        return False

    def capture_screenshot(self, path: str, method: str = "snapshot_display") -> str | None:
        return None

    def reset(self) -> None:
        return None


class HmDriver2Adapter(BaseUiAdapter):
    def __init__(
        self,
        driver: Any,
        screen_size: tuple[int, int] | None = None,
        settle_time: float = 0.8,
        swipe_duration: float = 2000,
        text_input_value: str = "test",
        target_app: str | None = None,
        target_ability: str | None = None,
    ) -> None:
        self.driver = driver
        self._screen_size = screen_size
        self.settle_time = settle_time
        self.swipe_duration = swipe_duration
        self.text_input_value = text_input_value
        self.target_app = target_app
        self.target_ability = target_ability

    def capture_hierarchy(self) -> dict[str, Any] | list[Any]:
        hierarchy = self.driver.dump_hierarchy()
        if isinstance(hierarchy, (dict, list)):
            return hierarchy
        raise TypeError("driver.dump_hierarchy() must return dict or list")

    def screen_size(self) -> tuple[int, int]:
        if self._screen_size is not None:
            return self._screen_size
        for method_name in ("window_size", "display_size", "screen_size"):
            if hasattr(self.driver, method_name):
                parsed = self._parse_screen_size(getattr(self.driver, method_name)())
                if parsed is not None:
                    self._screen_size = parsed
                    return parsed
        if hasattr(self.driver, "device_info"):
            parsed = self._parse_screen_size(getattr(self.driver, "device_info"))
            if parsed is not None:
                self._screen_size = parsed
                return parsed
        self._screen_size = (1080, 2400)
        return self._screen_size

    def current_app(self) -> str | None:
        for attr_name in ("current_app", "current_bundle", "bundle_name", "package_name"):
            value = getattr(self.driver, attr_name, None)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if callable(value):
                result = value()
                if isinstance(result, str) and result.strip():
                    return result.strip()
        hierarchy = self.capture_hierarchy()
        context = extract_hierarchy_context(hierarchy)
        return context.bundle_name or None

    def activate_app(self, app_id: str, ability_name: str | None = None) -> bool:
        for method_name in ("start_app", "launch_app", "app_start"):
            if hasattr(self.driver, method_name):
                getattr(self.driver, method_name)(app_id)
                time.sleep(self.settle_time)
                return True
        if ability_name:
            for method_name in ("start_ability", "launch_ability"):
                if hasattr(self.driver, method_name):
                    getattr(self.driver, method_name)(app_id, ability_name)
                    time.sleep(self.settle_time)
                    return True
        return False

    def capture_screenshot(self, path: str, method: str = "snapshot_display") -> str | None:
        try:
            if hasattr(self.driver, "screenshot"):
                result = self.driver.screenshot(path, method=method)
                return path if result is None else result
            if hasattr(self.driver, method):
                result = getattr(self.driver, method)(path)
                return path if result is None else result
        except Exception:
            return None
        return None

    def execute_action(self, action: ActionCandidate) -> bool:
        success = False
        if action.action_type == "tap":
            success = self._click(action.center)
        elif action.action_type == "long_tap":
            success = self._long_click(action.center)
        elif action.action_type.startswith("scroll_"):
            success = self._swipe(action.bounds, action.action_type)
        elif action.action_type == "back":
            success = self._back()
        elif action.action_type == "input_text":
            success = self._input_text(action)
        if success:
            time.sleep(self.settle_time)
        return success

    def _click(self, point: tuple[float, float]) -> bool:
        x, y = (int(round(point[0])), int(round(point[1])))
        return self._try_methods(("click", "tap"), (x, y))

    def _long_click(self, point: tuple[float, float]) -> bool:
        x, y = (int(round(point[0])), int(round(point[1])))
        if self._try_methods(("long_click", "longClick", "long_press"), (x, y)):
            return True
        if hasattr(self.driver, "press"):
            self.driver.press(x, y, self.swipe_duration)
            return True
        return False

    def _swipe(self, bounds: tuple[float, float, float, float], direction: str) -> bool:
        x1, y1, x2, y2 = bounds
        cx = int(round((x1 + x2) / 2.0))
        cy = int(round((y1 + y2) / 2.0))
        dx = max(40, int(round((x2 - x1) * 0.35)))
        dy = max(40, int(round((y2 - y1) * 0.35)))
        if direction == "scroll_down":
            start, end = (cx, cy + dy), (cx, cy - dy)
        elif direction == "scroll_up":
            start, end = (cx, cy - dy), (cx, cy + dy)
        elif direction == "scroll_right":
            start, end = (cx - dx, cy), (cx + dx, cy)
        else:
            start, end = (cx + dx, cy), (cx - dx, cy)
        if hasattr(self.driver, "swipe"):
            self.driver.swipe(*start, *end, self.swipe_duration)
            return True
        return False

    def _back(self) -> bool:
        if self._try_methods(("back", "go_back"), tuple()):
            return True
        if hasattr(self.driver, "keyevent"):
            self.driver.keyevent("BACK")
            return True
        if hasattr(self.driver, "press_key"):
            self.driver.press_key("BACK")
            return True
        return False

    def _input_text(self, action: ActionCandidate) -> bool:
        clicked = self._click(action.center)
        text_value = action.metadata.get("text_value", self.text_input_value)
        for method_name in ("input_text", "set_text", "send_keys"):
            if hasattr(self.driver, method_name):
                getattr(self.driver, method_name)(text_value)
                return True
        return clicked

    def _try_methods(self, method_names: tuple[str, ...], args: tuple[Any, ...]) -> bool:
        for method_name in method_names:
            if hasattr(self.driver, method_name):
                getattr(self.driver, method_name)(*args)
                return True
        return False

    def _parse_screen_size(self, value: Any) -> tuple[int, int] | None:
        if value is None:
            return None
        if isinstance(value, dict):
            if {"width", "height"} <= value.keys():
                return (int(value["width"]), int(value["height"]))
            if {"displayWidth", "displayHeight"} <= value.keys():
                return (int(value["displayWidth"]), int(value["displayHeight"]))
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return (int(value[0]), int(value[1]))
        return None

    def reset(self) -> None:
        if self.target_app:
            self.activate_app(self.target_app, self.target_ability)


class MockUiAdapter(BaseUiAdapter):
    def __init__(
        self,
        states: dict[str, dict[str, Any]],
        transitions: dict[tuple[str, str], str],
        start_state: str,
        screen_size: tuple[int, int] = (1080, 2400),
        app_id: str = "mock.app",
        state_apps: dict[str, str] | None = None,
        state_pages: dict[str, str] | None = None,
    ) -> None:
        self.states = states
        self.transitions = transitions
        self.start_state = start_state
        self.current_state = start_state
        self.history: list[str] = []
        self._screen_size = screen_size
        self.app_id = app_id
        self.state_apps = state_apps or {}
        self.state_pages = state_pages or {}

    def capture_hierarchy(self) -> dict[str, Any]:
        payload = json.loads(json.dumps(self.states[self.current_state]))
        payload["bundleName"] = self.state_apps.get(self.current_state, self.app_id)
        if self.current_state in self.state_pages:
            payload["pagePath"] = self.state_pages[self.current_state]
        return payload

    def capture_screenshot(self, path: str, method: str = "snapshot_display") -> str | None:
        return None

    def screen_size(self) -> tuple[int, int]:
        return self._screen_size

    def current_app(self) -> str | None:
        return self.state_apps.get(self.current_state, self.app_id)

    def activate_app(self, app_id: str, ability_name: str | None = None) -> bool:
        current_allowed = {self.app_id, *self.state_apps.values()}
        if app_id not in current_allowed:
            return False
        self.reset()
        return True

    def execute_action(self, action: ActionCandidate) -> bool:
        if action.action_type == "back":
            if self.history:
                self.current_state = self.history.pop()
                return True
            return False
        action_key = action.metadata.get("action_key", action.signature)
        next_state = self.transitions.get((self.current_state, action_key))
        if next_state is None:
            return False
        self.history.append(self.current_state)
        self.current_state = next_state
        return True

    def reset(self) -> None:
        self.current_state = self.start_state
        self.history.clear()


