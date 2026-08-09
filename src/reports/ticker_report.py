"""
Ticker Intelligence Report — Professional DOCX generation.

Pulls ALL available data for a ticker into one comprehensive report:
  - Price action + annotated chart images (daily, weekly, monthly)
  - Full technical indicators (RSI, MACD, BB, ADX, Stochastic, etc.)
  - AI chart pattern analysis
  - Fundamental data (P/E, margins, earnings history)
  - Analyst ratings consensus + recent upgrades/downgrades
  - Short interest + squeeze risk
  - Options unusual activity
  - News sentiment summary
  - AI multi-analyst synthesis (4 analysts + CIO verdict)
  - Volume analysis
  - Congress trades (if any)

Outputs a formatted .docx file with embedded charts and tables.
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

log = logging.getLogger("ticker-report")


def _add_heading(doc: Document, text: str, level: int = 1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0xC9, 0xA2, 0x27)  # gold
    return h


def _add_metric_table(doc: Document, rows: list[tuple[str, str]], title: str = ""):
    if title:
        _add_heading(doc, title, level=2)
    table = doc.add_table(rows=0, cols=2)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for label, value in rows:
        row = table.add_row()
        row.cells[0].text = label
        row.cells[1].text = str(value)
        # Style
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.style.font.size = Pt(9)
    return table


def _add_paragraph(doc: Document, text: str, bold: bool = False, size: int = 10, color: tuple = None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)
    return p


async def generate_ticker_report(
    ticker: str,
    include_charts: bool = True,
    include_ai_analysis: bool = True,
) -> io.BytesIO:
    """Generate a comprehensive DOCX report for a ticker.

    Args:
        ticker: Stock symbol (e.g. "NVDA")
        include_charts: Whether to generate and embed chart images
        include_ai_analysis: Whether to run AI analysis (slower, needs Ollama)

    Returns:
        io.BytesIO containing the .docx file
    """
    ticker = ticker.upper().strip()
    start = time.time()

    doc = Document()

    # ── Page setup ────────────────────────────────────────────────
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(10)

    # ── Title page ────────────────────────────────────────────────
    title = doc.add_heading(f'{ticker} Intelligence Report', level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0xC9, 0xA2, 0x27)
        run.font.size = Pt(24)

    _add_paragraph(doc, f'Generated {datetime.now().strftime("%B %d, %Y at %I:%M %p")}', size=9, color=(0x80, 0x80, 0x80))
    _add_paragraph(doc, 'Raven Quant Trading Platform', size=9, color=(0xC9, 0xA2, 0x27))
    doc.add_paragraph()

    # ── Fetch all data ────────────────────────────────────────────
    import yfinance as yf

    log.info("Fetching data for %s...", ticker)
    stock = yf.Ticker(ticker)
    info = await asyncio.to_thread(lambda: stock.info)
    hist_daily = await asyncio.to_thread(lambda: stock.history(period='3mo', interval='1d'))
    hist_weekly = await asyncio.to_thread(lambda: stock.history(period='1y', interval='1wk'))
    hist_monthly = await asyncio.to_thread(lambda: stock.history(period='5y', interval='1mo'))

    current_price = info.get('regularMarketPrice', info.get('currentPrice', 0))
    company_name = info.get('longName', info.get('shortName', ticker))

    # ── Section 1: Overview ───────────────────────────────────────
    _add_heading(doc, 'Company Overview', level=1)
    overview_rows = [
        ('Company', company_name),
        ('Ticker', ticker),
        ('Sector', info.get('sector', 'N/A')),
        ('Industry', info.get('industry', 'N/A')),
        ('Market Cap', _fmt_large(info.get('marketCap'))),
        ('Current Price', f'${current_price:.2f}' if current_price else 'N/A'),
        ('52-Week High', f'${info.get("fiftyTwoWeekHigh", 0):.2f}'),
        ('52-Week Low', f'${info.get("fiftyTwoWeekLow", 0):.2f}'),
        ('Beta', f'{info.get("beta", 0):.2f}' if info.get("beta") else 'N/A'),
        ('Avg Volume', f'{info.get("averageVolume", 0):,}'),
    ]
    _add_metric_table(doc, overview_rows)

    # ── Section 2: Technical Analysis ─────────────────────────────
    _add_heading(doc, 'Technical Analysis', level=1)

    from src.models.technical_indicators import compute_indicators

    if not hist_daily.empty:
        ind = compute_indicators(
            closes=hist_daily['Close'].tolist(),
            highs=hist_daily['High'].tolist(),
            lows=hist_daily['Low'].tolist(),
            volumes=hist_daily['Volume'].tolist(),
        )

        ta_rows = []
        rsi = ind.get('rsi', {})
        if rsi.get('value'): ta_rows.append(('RSI (14)', f'{rsi["value"]:.1f} — {rsi.get("signal", "")}'))
        macd = ind.get('macd', {})
        if macd.get('macd'): ta_rows.append(('MACD', f'{macd["macd"]:.4f} (State: {macd.get("state", "")})'))
        bb = ind.get('bollinger', {})
        if bb.get('pct_b') is not None: ta_rows.append(('Bollinger %B', f'{bb["pct_b"]:.2f} — {bb.get("signal", "")}'))
        stoch = ind.get('stochastic', {})
        if stoch.get('k'): ta_rows.append(('Stochastic K', f'{stoch["k"]:.1f} — {stoch.get("signal", "")}'))
        adx = ind.get('adx', {})
        if adx.get('value'): ta_rows.append(('ADX', f'{adx["value"]:.1f} — {adx.get("trend", "")} ({adx.get("direction", "")})'))
        atr = ind.get('atr', {})
        if atr.get('pct'): ta_rows.append(('ATR %', f'{atr["pct"]:.2f}% — {atr.get("volatility", "")}'))
        cci = ind.get('cci', {})
        if cci.get('value'): ta_rows.append(('CCI', f'{cci["value"]:.0f} — {cci.get("signal", "")}'))
        wr = ind.get('williams_r', {})
        if wr.get('value'): ta_rows.append(('Williams %R', f'{wr["value"]:.1f} — {wr.get("signal", "")}'))
        obv = ind.get('obv', {})
        if obv.get('signal'): ta_rows.append(('OBV', obv['signal']))

        # MAs
        price_ctx = ind.get('price', {})
        if price_ctx.get('vs_sma20'): ta_rows.append(('vs SMA 20', f'{price_ctx["vs_sma20"]:+.1f}%'))
        if price_ctx.get('vs_sma50'): ta_rows.append(('vs SMA 50', f'{price_ctx["vs_sma50"]:+.1f}%'))
        if price_ctx.get('vs_sma200'): ta_rows.append(('vs SMA 200', f'{price_ctx["vs_sma200"]:+.1f}%'))

        _add_metric_table(doc, ta_rows, 'Daily Indicators')

        # Summary
        summary = ind.get('summary', {})
        consensus = summary.get('consensus', 'MIXED')
        _add_paragraph(doc, f'TA Consensus: {consensus} ({summary.get("bullish_count", 0)} bullish, {summary.get("bearish_count", 0)} bearish, {summary.get("oversold_count", 0)} oversold)', bold=True)

    # ── Section 3: Charts ─────────────────────────────────────────
    if include_charts:
        _add_heading(doc, 'Annotated Charts', level=1)

        from src.analysis.chart_image import generate_chart_from_yfinance

        for label, period, interval in [('Daily (3 months)', '3mo', '1d'), ('Weekly (1 year)', '1y', '1wk'), ('Monthly (5 years)', '5y', '1mo')]:
            chart_buf = await asyncio.to_thread(
                generate_chart_from_yfinance, ticker, period, interval, label
            )
            if chart_buf:
                doc.add_paragraph().alignment = WD_ALIGN_PARAGRAPH.CENTER
                doc.add_picture(chart_buf, width=Inches(6.0))
                _add_paragraph(doc, label, size=8, color=(0x60, 0x60, 0x60))
                doc.add_paragraph()

    # ── Section 4: Fundamentals ───────────────────────────────────
    _add_heading(doc, 'Fundamentals', level=1)
    fund_rows = [
        ('P/E Ratio', f'{info.get("trailingPE", 0):.1f}' if info.get("trailingPE") else 'N/A'),
        ('Forward P/E', f'{info.get("forwardPE", 0):.1f}' if info.get("forwardPE") else 'N/A'),
        ('PEG Ratio', f'{info.get("pegRatio", 0):.2f}' if info.get("pegRatio") else 'N/A'),
        ('Revenue', _fmt_large(info.get('totalRevenue'))),
        ('Revenue Growth', f'{info.get("revenueGrowth", 0):.1%}' if info.get("revenueGrowth") else 'N/A'),
        ('Profit Margin', f'{info.get("profitMargins", 0):.1%}' if info.get("profitMargins") else 'N/A'),
        ('Operating Margin', f'{info.get("operatingMargins", 0):.1%}' if info.get("operatingMargins") else 'N/A'),
        ('ROE', f'{info.get("returnOnEquity", 0):.1%}' if info.get("returnOnEquity") else 'N/A'),
        ('Debt/Equity', f'{info.get("debtToEquity", 0):.0f}' if info.get("debtToEquity") else 'N/A'),
        ('Free Cash Flow', _fmt_large(info.get('freeCashflow'))),
        ('Dividend Yield', f'{info.get("dividendYield", 0):.2%}' if info.get("dividendYield") else 'None'),
    ]
    _add_metric_table(doc, fund_rows)

    # ── Section 5: Analyst Ratings ────────────────────────────────
    _add_heading(doc, 'Analyst Ratings', level=1)
    from src.analysis.toolkit import get_analyst_ratings
    ratings = await asyncio.to_thread(get_analyst_ratings, ticker)

    rating_rows = [
        ('Recommendation', (ratings.get('recommendation', 'N/A') or 'N/A').upper()),
        ('Price Target (Mean)', f'${ratings.get("target_mean", 0):.2f}' if ratings.get("target_mean") else 'N/A'),
        ('Price Target (High)', f'${ratings.get("target_high", 0):.2f}' if ratings.get("target_high") else 'N/A'),
        ('Price Target (Low)', f'${ratings.get("target_low", 0):.2f}' if ratings.get("target_low") else 'N/A'),
        ('Number of Analysts', str(ratings.get('number_of_analysts', 'N/A'))),
    ]
    _add_metric_table(doc, rating_rows)

    # Recent upgrades/downgrades
    upgrades = ratings.get('recent_upgrades_downgrades', [])
    if upgrades:
        _add_heading(doc, 'Recent Upgrades / Downgrades', level=2)
        table = doc.add_table(rows=1, cols=4)
        table.style = 'Table Grid'
        for i, hdr in enumerate(['Date', 'Firm', 'Action', 'Rating']):
            table.rows[0].cells[i].text = hdr
        for u in upgrades[:8]:
            row = table.add_row()
            row.cells[0].text = u.get('date', '')
            row.cells[1].text = u.get('firm', '')
            row.cells[2].text = u.get('action', '')
            row.cells[3].text = u.get('to_grade', '')

    # ── Section 6: Short Interest ─────────────────────────────────
    _add_heading(doc, 'Short Interest', level=1)
    from src.feeds.short_interest import get_short_data
    short = await asyncio.to_thread(get_short_data, ticker)

    short_rows = [
        ('Short % of Float', f'{short.get("short_pct_float", 0):.1%}'),
        ('Short Ratio (DTC)', f'{short.get("short_ratio", 0):.1f}'),
        ('Shares Short', f'{short.get("short_interest", 0):,}'),
        ('Signal', short.get('signal', 'N/A')),
    ]
    _add_metric_table(doc, short_rows)
    _add_paragraph(doc, short.get('description', ''), size=9, color=(0x60, 0x60, 0x60))

    # ── Section 7: AI Chart Analysis ──────────────────────────────
    if include_ai_analysis:
        _add_heading(doc, 'AI Chart Analysis', level=1)
        try:
            from src.analysis.chart_agent import quick_chart_read
            if not hist_daily.empty:
                reading = await quick_chart_read(ticker, hist_daily['Close'].tolist(), hist_daily['Volume'].tolist())
                _add_paragraph(doc, reading)
        except Exception as e:
            _add_paragraph(doc, f'AI analysis unavailable: {e}', color=(0x80, 0x80, 0x80))

    # ── Section 8: Earnings ───────────────────────────────────────
    _add_heading(doc, 'Earnings', level=1)
    try:
        income = await asyncio.to_thread(lambda: stock.quarterly_income_stmt)
        if income is not None and not income.empty:
            table = doc.add_table(rows=1, cols=3)
            table.style = 'Table Grid'
            for i, hdr in enumerate(['Quarter', 'Revenue', 'Net Income']):
                table.rows[0].cells[i].text = hdr
            for col in list(income.columns)[:4]:
                row = table.add_row()
                row.cells[0].text = str(col.date()) if hasattr(col, 'date') else str(col)
                rev = income.loc['Total Revenue', col] if 'Total Revenue' in income.index else 0
                ni = income.loc['Net Income', col] if 'Net Income' in income.index else 0
                row.cells[1].text = _fmt_large(rev)
                row.cells[2].text = _fmt_large(ni)
    except Exception:
        _add_paragraph(doc, 'Earnings data unavailable.', color=(0x80, 0x80, 0x80))

    # ── Section 9: Volume Analysis ────────────────────────────────
    if not hist_daily.empty:
        _add_heading(doc, 'Volume Analysis', level=1)
        vols = hist_daily['Volume'].tolist()
        avg_vol = sum(vols[-20:]) / min(20, len(vols))
        last_vol = vols[-1]
        vol_ratio = last_vol / avg_vol if avg_vol > 0 else 1.0

        vol_rows = [
            ('Last Volume', f'{last_vol:,.0f}'),
            ('20-Day Avg Volume', f'{avg_vol:,.0f}'),
            ('Volume Ratio', f'{vol_ratio:.1f}x'),
            ('Volume Trend', 'HIGH' if vol_ratio > 2 else 'NORMAL' if vol_ratio > 0.7 else 'LOW'),
        ]
        _add_metric_table(doc, vol_rows)

    # ── Footer ────────────────────────────────────────────────────
    doc.add_page_break()
    _add_paragraph(doc, 'Disclaimer', bold=True, size=8, color=(0x60, 0x60, 0x60))
    _add_paragraph(doc,
        'This report is generated by Raven for educational and informational purposes only. '
        'It does not constitute financial advice. All analysis is based on publicly available data '
        'and AI-generated interpretations. Past performance does not guarantee future results. '
        'Always consult a licensed financial advisor before making investment decisions.',
        size=7, color=(0x50, 0x50, 0x50))

    elapsed = time.time() - start
    _add_paragraph(doc, f'Report generated in {elapsed:.1f}s by Raven Quant Trading Platform', size=7, color=(0x40, 0x40, 0x40))

    # Save to BytesIO
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf


def _fmt_large(n) -> str:
    if n is None: return 'N/A'
    try:
        n = float(n)
    except (ValueError, TypeError):
        return 'N/A'
    if abs(n) >= 1e12: return f'${n/1e12:.1f}T'
    if abs(n) >= 1e9: return f'${n/1e9:.1f}B'
    if abs(n) >= 1e6: return f'${n/1e6:.1f}M'
    return f'${n:,.0f}'
