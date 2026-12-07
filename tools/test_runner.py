"""Smoke-test the DMSRunner abstraction."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner import DMSRunner  # noqa: E402


def main() -> int:
    runner = DMSRunner(
        source=str(ROOT / "data" / "demo_scenario.mp4"),
        realtime=False,
        loop=False,
        beep=False,
    )
    result = None
    for _ in range(40):
        result = runner.step()
        if result is None:
            break
    if result is not None:
        import json

        print(json.dumps(result.state, ensure_ascii=False, indent=2)[:1200])
    print("events", list(runner.events)[:3])
    print("history", list(runner.history)[-2:])
    runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
