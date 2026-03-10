from __future__ import annotations

import argparse
import logging
from typing import Any

from .adapters import HmDriver2Adapter, MockUiAdapter
from .config_utils import parse_args_with_json_config, save_args_to_json
from .explorer import ExplorerConfig, OnlineGraphExplorer
from .graph_encoder import PureGraphEncoder
from .graph_types import GraphEncodingConfig
from .logging_utils import configure_logging, get_logger, silence_logger_tree

logger = get_logger("harmony_rl_graph.demo")


def _node(
    class_name: str,
    bounds: tuple[int, int, int, int],
    *,
    resource_id: str = "",
    text: str = "",
    clickable: bool = False,
    long_clickable: bool = False,
    scrollable: bool = False,
    editable: bool = False,
    children: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "class": class_name,
        "bounds": list(bounds),
        "resourceId": resource_id,
        "text": text,
        "clickable": clickable,
        "longClickable": long_clickable,
        "scrollable": scrollable,
        "editable": editable,
        "enabled": True,
        "visible": True,
        "children": children or [],
    }


def build_mock_adapter() -> MockUiAdapter:
    home = _node(
        "Column",
        (0, 0, 1080, 2400),
        resource_id="root_home",
        children=[
            _node("SearchBar", (40, 80, 1040, 200), resource_id="home_search", text="Search headphones", clickable=True),
            _node("Button", (40, 240, 1040, 380), resource_id="promo_banner", text="Spring sale", clickable=True),
            _node(
                "List",
                (0, 420, 1080, 2140),
                resource_id="feed_list",
                scrollable=True,
                children=[
                    _node("Card", (40, 450, 1040, 760), resource_id="item_headphones", text="Noise Cancelling Headphones", clickable=True),
                    _node("Card", (40, 790, 1040, 1100), resource_id="item_watch", text="Smart Watch Pro", clickable=True),
                    _node("Card", (40, 1130, 1040, 1440), resource_id="item_mug", text="Ceramic Mug", clickable=True),
                ],
            ),
            _node(
                "TabBar",
                (0, 2200, 1080, 2400),
                children=[
                    _node("Tab", (80, 2230, 280, 2360), resource_id="home_tab", text="Home", clickable=True),
                    _node("Tab", (430, 2230, 650, 2360), resource_id="cart_tab", text="Cart", clickable=True),
                    _node("Tab", (780, 2230, 1000, 2360), resource_id="profile_tab", text="Profile", clickable=True),
                ],
            ),
        ],
    )
    home_scrolled = _node(
        "Column",
        (0, 0, 1080, 2400),
        resource_id="root_home_scrolled",
        children=[
            _node("SearchBar", (40, 80, 1040, 200), resource_id="home_search", text="Search headphones", clickable=True),
            _node(
                "List",
                (0, 420, 1080, 2140),
                resource_id="feed_list",
                scrollable=True,
                children=[
                    _node("Card", (40, 450, 1040, 760), resource_id="item_camera", text="Mirrorless Camera", clickable=True),
                    _node("Card", (40, 790, 1040, 1100), resource_id="item_keyboard", text="Mechanical Keyboard", clickable=True),
                    _node("Card", (40, 1130, 1040, 1440), resource_id="item_lamp", text="Desk Lamp", clickable=True),
                ],
            ),
        ],
    )
    search = _node(
        "Column",
        (0, 0, 1080, 2400),
        resource_id="root_search",
        children=[
            _node("Input", (40, 80, 1040, 200), resource_id="search_input", text="headphones", clickable=True, editable=True),
            _node(
                "List",
                (0, 240, 1080, 2140),
                resource_id="search_results",
                scrollable=True,
                children=[
                    _node("ResultRow", (40, 280, 1040, 520), resource_id="result_headphones", text="Noise Cancelling Headphones", clickable=True),
                    _node("ResultRow", (40, 550, 1040, 790), resource_id="result_charger", text="Fast Charger", clickable=True),
                ],
            ),
        ],
    )
    product = _node(
        "Column",
        (0, 0, 1080, 2400),
        resource_id="root_product",
        children=[
            _node("Button", (30, 60, 170, 170), resource_id="nav_back", text="Back", clickable=True),
            _node("Button", (120, 1720, 960, 1880), resource_id="add_to_cart", text="Add to Cart", clickable=True),
            _node("Tab", (720, 340, 980, 430), resource_id="reviews_tab", text="Reviews", clickable=True),
            _node(
                "List",
                (0, 470, 1080, 1600),
                resource_id="similar_list",
                scrollable=True,
                children=[
                    _node("Card", (50, 500, 1030, 780), resource_id="similar_case", text="Travel Case", clickable=True),
                    _node("Card", (50, 820, 1030, 1100), resource_id="similar_cable", text="Audio Cable", clickable=True),
                ],
            ),
        ],
    )
    reviews = _node(
        "Column",
        (0, 0, 1080, 2400),
        resource_id="root_reviews",
        children=[
            _node("Button", (30, 60, 170, 170), resource_id="nav_back", text="Back", clickable=True),
            _node(
                "List",
                (0, 260, 1080, 2140),
                resource_id="reviews_list",
                scrollable=True,
                children=[
                    _node("Review", (40, 300, 1040, 520), text="Great battery life"),
                    _node("Review", (40, 560, 1040, 780), text="Comfortable fit"),
                    _node("Review", (40, 820, 1040, 1040), text="ANC is strong"),
                ],
            ),
        ],
    )
    cart = _node(
        "Column",
        (0, 0, 1080, 2400),
        resource_id="root_cart",
        children=[
            _node("Button", (30, 60, 170, 170), resource_id="nav_back", text="Back", clickable=True),
            _node("Button", (120, 1840, 960, 1990), resource_id="checkout_btn", text="Checkout", clickable=True),
        ],
    )
    states = {"home": home, "home_scrolled": home_scrolled, "search": search, "product": product, "reviews": reviews, "cart": cart}
    transitions = {
        ("home", "tap:home_search"): "search",
        ("home", "tap:item_headphones"): "product",
        ("home", "tap:cart_tab"): "cart",
        ("home", "scroll_down:feed_list"): "home_scrolled",
        ("home_scrolled", "tap:home_search"): "search",
        ("home_scrolled", "tap:item_camera"): "product",
        ("home_scrolled", "scroll_up:feed_list"): "home",
        ("search", "tap:result_headphones"): "product",
        ("search", "scroll_down:search_results"): "search",
        ("product", "tap:nav_back"): "home",
        ("product", "tap:add_to_cart"): "cart",
        ("product", "tap:reviews_tab"): "reviews",
        ("product", "scroll_down:similar_list"): "product",
        ("reviews", "tap:nav_back"): "product",
        ("reviews", "scroll_down:reviews_list"): "reviews",
        ("cart", "tap:nav_back"): "product",
        ("cart", "tap:checkout_btn"): "cart",
    }
    return MockUiAdapter(states=states, transitions=transitions, start_state="home")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HarmonyOS graph exploration demo")
    parser.add_argument("--config", help="Load runtime config from JSON file")
    parser.add_argument("--save-config", help="Save resolved runtime config to JSON file")
    parser.add_argument("--mode", choices=("mock", "device"), default="mock")
    parser.add_argument("--bundle", help="Target HarmonyOS bundle name for device mode")
    parser.add_argument("--ability", help="Target ability name for device mode")
    parser.add_argument("--width", type=int, default=1216)
    parser.add_argument("--height", type=int, default=2688)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--enable-back", action="store_true", help="Always allow global back instead of conditional backtracking")
    parser.add_argument("--allow-share-actions", action="store_true", help="Do not filter likely share buttons or share panels")
    parser.add_argument("--log-level", default="INFO", help="Python logging level")
    return parser


def build_device_adapter(args: argparse.Namespace) -> HmDriver2Adapter:
    from hmdriver2.driver import Driver

    silence_logger_tree("hmdriver2")
    logging.getLogger("hmdriver2").disabled = False
    driver = Driver()
    shell_probe = getattr(driver, "shell", None)
    if callable(shell_probe):
        try:
            shell_probe()
        except Exception as exc:
            logger.debug("driver.shell probe failed: %s", exc)
    return HmDriver2Adapter(
        driver=driver,
        screen_size=(args.width, args.height),
        target_app=args.bundle,
        target_ability=args.ability,
    )


def main() -> None:
    args = parse_args_with_json_config(build_arg_parser())
    configure_logging(args.log_level)
    if args.save_config:
        saved_path = save_args_to_json(args, args.save_config)
        logger.info("saved demo config to %s", saved_path)
    if args.mode == "device" and not args.bundle:
        raise SystemExit("device mode requires --bundle")

    logger.info("demo start mode=%s bundle=%s ability=%s steps=%d", args.mode, args.bundle, args.ability, args.steps)
    encoder = PureGraphEncoder(
        GraphEncodingConfig(max_nodes=64, max_actions=16, include_back_action=True)
    )
    adapter = build_mock_adapter() if args.mode == "mock" else build_device_adapter(args)
    explorer = OnlineGraphExplorer(
        adapter,
        encoder,
        ExplorerConfig(max_steps=args.steps, seed=11, target_app=args.bundle, target_ability=args.ability, always_allow_back=args.enable_back, block_share_actions=not args.allow_share_actions),
    )
    records = explorer.run(max_steps=args.steps)
    for record in records:
        print(
            f"step={record.step:02d} action={record.action_key:<24} reward={record.reward:>5.2f} "
            f"changed={str(record.changed):<5} success={str(record.success):<5} q={record.q_value:>6.3f}"
        )
    if records:
        print("available_actions_last_step=", records[-1].metadata["available_actions"])
    print(explorer.summary(records))


if __name__ == "__main__":
    main()



