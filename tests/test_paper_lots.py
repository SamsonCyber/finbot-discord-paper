"""Paper trading multi-buy / full sell cash and lots."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import paper_trading as pt


@pytest.fixture
def paper_db(tmp_path, monkeypatch):
    db = tmp_path / "paper_test.db"
    pt.set_db_path(db)
    yield db
    # Reset to default path so other tests / imports are clean
    default = Path("data/paper_trading.db")
    pt.set_db_path(default)


def test_two_buys_then_full_sell_clears_lots_and_cash(paper_db):
    trader = pt.PaperTrader(user_id=42)
    start = trader.get_portfolio()
    assert start["cash"] == pytest.approx(100_000.0)

    r1 = trader.place_order("AAPL", "buy", qty=10, order_type="market", current_price=100.0)
    assert r1.get("status") == "filled", r1
    r2 = trader.place_order("AAPL", "buy", qty=5, order_type="market", current_price=110.0)
    assert r2.get("status") == "filled", r2

    mid = trader.get_portfolio()
    # Single merged open lot: 15 shares, avg price (10*100 + 5*110)/15 = 103.333...
    opens = [p for p in mid["positions"] if p["status"] == "open"]
    assert len(opens) == 1
    assert opens[0]["qty"] == pytest.approx(15.0)
    assert opens[0]["entry_price"] == pytest.approx((10 * 100 + 5 * 110) / 15)
    spent = 10 * 100 + 5 * 110
    assert mid["cash"] == pytest.approx(100_000.0 - spent)

    sell = trader.place_order("AAPL", "sell", qty=15, order_type="market", current_price=120.0)
    assert sell.get("status") == "filled", sell

    end = trader.get_portfolio()
    open_after = [p for p in end["positions"] if p["status"] == "open"]
    assert open_after == []
    # Cash: start - spent + 15*120
    expected_cash = 100_000.0 - spent + 15 * 120.0
    assert end["cash"] == pytest.approx(expected_cash)
    assert end["cash"] > 100_000.0  # profit on the round-trip


def test_sell_more_than_open_rejected(paper_db):
    trader = pt.PaperTrader(user_id=7)
    trader.place_order("MSFT", "buy", qty=2, order_type="market", current_price=50.0)
    bad = trader.place_order("MSFT", "sell", qty=5, order_type="market", current_price=50.0)
    assert "error" in bad


def test_buy_over_cash_rejected(paper_db):
    trader = pt.PaperTrader(user_id=8)
    bad = trader.place_order("TSLA", "buy", qty=1_000_000, order_type="market", current_price=500.0)
    assert "error" in bad
    assert "cash" in bad["error"].lower() or "Insufficient" in bad["error"]


def test_tiers_deep_research_owner_only():
    from src.agent.tiers import is_allowed

    assert is_allowed("deep_research", is_owner=True) is True
    assert is_allowed("deep_research", is_owner=False) is False


def test_pin_fail_closed_without_pin(tmp_path, monkeypatch):
    monkeypatch.delenv("FINBOT_DM_PIN", raising=False)
    monkeypatch.delenv("FINBOT_DM_ALLOW_NO_PIN", raising=False)
    monkeypatch.setenv("FINBOT_DM_PIN_REQUIRED", "0")
    from src.agent.security import SessionAuth

    pin_file = tmp_path / "no_pin.txt"
    unlock = tmp_path / "unlock.json"
    # pin_file missing → not configured
    auth = SessionAuth(
        enabled=True,
        owners={1},
        pin_file=pin_file,
        unlock_file=unlock,
    )
    # Friend not unlocked without PIN
    assert auth.is_unlocked(99999) is False
    # Owner always unlocked
    assert auth.is_unlocked(1) is True
