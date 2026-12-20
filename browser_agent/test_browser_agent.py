"""
Verify Playwright Browser Agent (`browser_agent/test_browser_agent.py`):
  1. Launches real headless Chromium against `portal.html`
  2. Scrapes heading/invoice text and fills `#vendor-name` + `#amount`
  3. Pauses at `interrupt()` before clicking `#pay-btn`
  4. Reject (`no`) keeps Status: Pending; Approve (`yes`) clicks `#pay-btn` and submits!

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/browser_agent/test_browser_agent.py
"""

from pathlib import Path
from langgraph.types import Command
from playwright.sync_api import sync_playwright

from agent import build_browser_graph

PORTAL_URL = (Path(__file__).resolve().parent / "portal.html").as_uri()


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        graph = build_browser_graph(page)

        initial = {
            "url": PORTAL_URL,
            "vendor": "CloudHost India",
            "amount": "41300",
            "page_summary": "",
            "final_status": "",
        }

        # 1. Run until HITL interrupt, then REJECT ('no')
        cfg1 = {"configurable": {"thread_id": "browser-reject"}}
        out1 = graph.invoke(initial, config=cfg1)
        print("1. Scraped page:", out1["page_summary"])
        snap1 = graph.get_state(cfg1)
        assert snap1.interrupts, "Expected interrupt() before clicking #pay-btn!"
        print("2. Paused at HITL:", snap1.interrupts[0].value["prompt"])

        res_no = graph.invoke(Command(resume="no"), config=cfg1)
        print("3. After 'no':", res_no["final_status"])
        assert res_no["final_status"] == "Status: Pending"

        # 2. Run again and APPROVE ('yes')
        cfg2 = {"configurable": {"thread_id": "browser-approve"}}
        graph.invoke(initial, config=cfg2)
        res_yes = graph.invoke(Command(resume="yes"), config=cfg2)
        print("4. After 'yes':", res_yes["final_status"])
        assert "Payment submitted to CloudHost India for ₹41300" in res_yes["final_status"]

        browser.close()
        print("\n✅ ALL PLAYWRIGHT BROWSER AGENT + HITL CHECKS PASSED!")


if __name__ == "__main__":
    main()
