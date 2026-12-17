"""
Send Automated Daily HHT Trading Alerts to Telegram and/or Email.

Zero external dependencies (Python standard library only). Reads the structured
summary written by `scripts/live_daily_signals.py` (`results/live/latest_summary.json`)
and dispatches clean mobile/desktop notifications for configured channels.

Environment Variables (typically provided via GitHub Repository Secrets):
  Telegram (optional):
    TELEGRAM_BOT_TOKEN   Bot token from @BotFather
    TELEGRAM_CHAT_ID     Your personal chat ID (or channel/group ID)

  Email (optional):
    EMAIL_USER           Sender email address (e.g. yourname@gmail.com)
    EMAIL_APP_PASSWORD   16-char Google App Password (or SMTP password)
    EMAIL_TO             Recipient(s), comma-separated (defaults to EMAIL_USER)
    SMTP_HOST            SMTP server host (default: smtp.gmail.com)
    SMTP_PORT            SMTP port (default: 465 for SSL; use 587 for STARTTLS)

Usage:
  python scripts/send_daily_alert.py --dry-run
  python scripts/send_daily_alert.py --require-channel
"""

from __future__ import annotations

import argparse
from email.message import EmailMessage
import html
import json
import os
from pathlib import Path
import smtplib
import ssl
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def _esc(val: object) -> str:
    return html.escape(str(val), quote=False)


def build_telegram_html(payload: dict) -> str:
    """Build a compact, mobile-friendly Telegram HTML alert under 3,800 characters."""
    capital = float(payload.get("capital_usd", 1000.0))
    gen_at = _esc(payload.get("generated_at", ""))
    has_trade = bool(payload.get("has_trade_today", False))
    badge = "🔔 <b>HHT Daily Signal — ACTION TODAY</b>" if has_trade else "✅ <b>HHT Daily Signal — NO TRADE (KEEP)</b>"

    lines = [
        badge,
        f"<i>Generated: {gen_at} | Capital: ${capital:,.0f} USD</i>",
        "",
        "<b>1. Market Scoreboard</b>",
    ]

    for m in payload.get("markets", []):
        name = _esc(m["name"])
        close_v = float(m["index_close"])
        day_r = float(m["idx_day_ret_pct"])
        ccy = _esc(m["ccy"])
        dt_s = _esc(m["latest_date"])
        status = _esc(m["status"])
        sbar = _esc(m["slice_bar"])
        sc = float(m["idx_score_h10"])
        lines.append(
            f"• <b>{name}</b> ({dt_s}): <code>{close_v:,.2f} {ccy} ({day_r:+.2f}%)</code>\n"
            f"  Status: <b>{status}</b> | Slices: <code>{sbar}</code> | Score: <code>{sc:+.3f}</code>"
        )

    gold_ov = payload.get("gold_overlay")
    if isinstance(gold_ov, dict):
        g_sma_status = "ABOVE" if gold_ov.get("above_sma200_now") else "BELOW"
        g_sma_pct = float(gold_ov.get("sma20_now", 0.0)) * 100.0
        g_vm_pct = float(gold_ov.get("vm15_now", 0.0)) * 100.0
        lines.append(
            f"• <b>Gold Sweep (GLD)</b> ({_esc(gold_ov.get('latest_date', ''))}): "
            f"<code>${float(gold_ov.get('close', 0.0)):,.2f} ({float(gold_ov.get('day_ret_pct', 0.0)):+.2f}%)</code>\n"
            f"  Vol: <code>{float(gold_ov.get('causal_vol_pct', 0.0)):.1f}%</code> | "
            f"VolMgr15%: <b><code>{g_vm_pct:.0f}%</code></b> | SMA-200 ({g_sma_status}): <code>{g_sma_pct:.0f}%</code>"
        )

    lines.extend(["", f"<b>2. ${capital:,.0f} ETF Portfolio Menu</b>"])
    for opt in payload.get("portfolio_options", []):
        nm = _esc(opt["name"])
        us_e = _esc(opt["us_etf"])
        jp_e = _esc(opt["jp_etf"])
        gold_e = _esc(opt.get("gold_etf", "—"))
        cash_e = _esc(opt["cash_etf"])
        exp = _esc(opt["exposure"])
        act = _esc(opt["action"])
        parts = [p for p in [us_e, jp_e, gold_e, cash_e] if p != "—"]
        alloc = " + ".join(parts)
        lines.append(
            f"• <b>{nm}</b>\n"
            f"  Mix ({exp}): <code>{alloc}</code>\n"
            f"  Today: <b>{act}</b>"
        )

    lines.extend(["", "<b>3. Wave Breakdown (Exit if Score &lt;= 0.00)</b>"])
    for m in payload.get("markets", []):
        name = _esc(m["name"])
        slp = float(m["idx_vel_10d"])
        cyc = float(m["idx_quad"])
        sc = float(m["idx_score_h10"])
        vol = float(m["causal_vol_pct"])
        lines.append(
            f"• {name}: Slope <code>{slp:+.2f}</code> + Cycle <code>{cyc:+.2f}</code> = "
            f"<b><code>{sc:+.3f}</code></b> (Vol <code>{vol:.1f}%</code>)"
        )

    msg = "\n".join(lines)
    if len(msg) > 3800:
        msg = msg[:3760].rsplit("\n", 1)[0] + "\n\n<i>(Truncated to Telegram limit)</i>"
    return msg


def build_email_subject_and_bodies(payload: dict) -> tuple[str, str, str]:
    """Return (subject, plain_text_body, styled_html_body) for email dispatch."""
    capital = float(payload.get("capital_usd", 1000.0))
    gen_at = str(payload.get("generated_at", ""))
    has_trade = bool(payload.get("has_trade_today", False))
    markets = payload.get("markets", [])
    options = payload.get("portfolio_options", [])
    gold_ov = payload.get("gold_overlay")

    latest_date = markets[0]["latest_date"] if markets else gen_at[:10]
    badge_txt = "ACTION TODAY" if has_trade else "NO TRADE / HOLD"

    subj_parts = [f"[HHT Signal] {latest_date}", badge_txt]
    for m in markets:
        short_nm = "S&P" if m["slug"] == "sp500" else ("Nikkei" if m["slug"] == "nikkei225" else m["slug"].upper())
        subj_parts.append(f"{short_nm} {float(m['unlev_h10_now_pct']):.0f}% ({float(m['idx_score_h10']):+.2f})")
    if isinstance(gold_ov, dict):
        subj_parts.append(f"GLD VolMgr {float(gold_ov.get('vm15_now', 0.0))*100:.0f}%")
    subject = " | ".join(subj_parts)

    # Plain-text fallback
    txt_lines = [
        f"DAILY HHT TRADING SHEET ({badge_txt})",
        f"Generated: {gen_at} | Account Size: ${capital:,.0f} USD",
        "",
        "1. MARKET SIGNAL SCOREBOARD",
    ]
    for m in markets:
        txt_lines.append(
            f"  - {m['name']} ({m['latest_date']}): {m['index_close']:,.2f} {m['ccy']} ({m['idx_day_ret_pct']:+.2f}%) | "
            f"{m['status']} | {m['slice_bar']} | Score {m['idx_score_h10']:+.3f} | {m['reading']}"
        )
    if isinstance(gold_ov, dict):
        g_sma_status = "ABOVE" if gold_ov.get("above_sma200_now") else "BELOW"
        txt_lines.append(
            f"  - Gold Sweep (GLD, {gold_ov.get('latest_date', '')}): ${float(gold_ov.get('close', 0.0)):,.2f} "
            f"({float(gold_ov.get('day_ret_pct', 0.0)):+.2f}%) | Vol {float(gold_ov.get('causal_vol_pct', 0.0)):.1f}% | "
            f"VolMgr15% Sweep {float(gold_ov.get('vm15_now', 0.0))*100:.1f}% | "
            f"SMA-200 ({g_sma_status}) {float(gold_ov.get('sma20_now', 0.0))*100:.0f}%"
        )
    txt_lines.extend(["", f"2. YOUR ${capital:,.0f} USD ETF PORTFOLIO MENU (Pick ONE Row)"])
    for opt in options:
        alloc = " | ".join(p for p in [opt["us_etf"], opt["jp_etf"], opt.get("gold_etf", "—"), opt["cash_etf"]] if p != "—")
        txt_lines.append(f"  - {opt['name']} ({opt['exposure']}): {alloc} -> {opt['action']}")
    txt_lines.extend(["", "3. WAVE BREAKDOWN (Exit if Score <= 0.00)"])
    for m in markets:
        txt_lines.append(
            f"  - {m['name']}: Slope {m['idx_vel_10d']:+.2f} + Cycle {m['idx_quad']:+.2f} = {m['idx_score_h10']:+.3f} | "
            f"Vol {m['causal_vol_pct']:.1f}% | [H=20] {m['unlev_h20_now_pct']:.0f}% ({m['unlev_h20_action']})"
        )
    text_body = "\n".join(txt_lines)

    # Styled HTML Email
    badge_bg = "#c53030" if has_trade else "#2f855a"
    th_style = "padding:8px 10px;border:1px solid #cbd5e0;background:#1a365d;color:#ffffff;text-align:left;font-size:13px;"
    td_style = "padding:8px 10px;border:1px solid #cbd5e0;font-size:13px;"

    mkt_rows_html = []
    for m in markets:
        mkt_rows_html.append(
            "<tr>"
            f"<td style='{td_style}'><b>{_esc(m['name'])}</b><br><span style='color:#718096;font-size:11px;'>{_esc(m['index_ticker'])} &middot; {_esc(m['latest_date'])}</span></td>"
            f"<td style='{td_style}'>{float(m['index_close']):,.2f} {_esc(m['ccy'])} ({float(m['idx_day_ret_pct']):+.2f}%)</td>"
            f"<td style='{td_style}'><b>{_esc(m['status'])}</b><br><code>{_esc(m['slice_bar'])}</code></td>"
            f"<td style='{td_style}'><b>{float(m['idx_score_h10']):+.3f}</b></td>"
            f"<td style='{td_style}'>{_esc(m['reading'])}</td>"
            "</tr>"
        )

    opt_rows_html = []
    for idx_o, opt in enumerate(options):
        row_bg = "#f7fafc" if idx_o % 2 == 0 else "#ffffff"
        opt_rows_html.append(
            f"<tr style='background:{row_bg};'>"
            f"<td style='{td_style}'><b>{_esc(opt['name'])}</b></td>"
            f"<td style='{td_style}'><code>{_esc(opt['us_etf'])}</code></td>"
            f"<td style='{td_style}'><code>{_esc(opt['jp_etf'])}</code></td>"
            f"<td style='{td_style}'><code>{_esc(opt.get('gold_etf', '—'))}</code></td>"
            f"<td style='{td_style}'><code>{_esc(opt['cash_etf'])}</code></td>"
            f"<td style='{td_style}'>{_esc(opt['exposure'])}</td>"
            f"<td style='{td_style}'><b>{_esc(opt['action'])}</b></td>"
            "</tr>"
        )

    gold_note_html = ""
    if isinstance(gold_ov, dict):
        g_sma_status = "ABOVE" if gold_ov.get("above_sma200_now") else "BELOW"
        gold_note_html = (
            f"<p style='font-size:12.5px;color:#2d3748;margin:8px 0 0;'>"
            f"<b>Gold Cash-Sweep Overlay (<code>GLD</code>, {_esc(gold_ov.get('latest_date', ''))}):</b> "
            f"<code>${float(gold_ov.get('close', 0.0)):,.2f} ({float(gold_ov.get('day_ret_pct', 0.0)):+.2f}%)</code> &middot; "
            f"Vol <code>{float(gold_ov.get('causal_vol_pct', 0.0)):.1f}%</code> &middot; "
            f"<b>VolMgr 15% Sweep: <code>{float(gold_ov.get('vm15_now', 0.0))*100:.1f}%</code></b> &middot; "
            f"SMA-200 ({g_sma_status}): <code>{float(gold_ov.get('sma20_now', 0.0))*100:.0f}%</code>"
            f"</p>"
        )

    wave_rows_html = []
    for m in markets:
        wave_rows_html.append(
            "<tr>"
            f"<td style='{td_style}'><b>{_esc(m['name'])}</b></td>"
            f"<td style='{td_style}'>{float(m['idx_vel_10d']):+.2f}</td>"
            f"<td style='{td_style}'>{float(m['idx_quad']):+.2f}</td>"
            f"<td style='{td_style}'><b>{float(m['idx_score_h10']):+.3f}</b></td>"
            f"<td style='{td_style}'>{float(m['causal_vol_pct']):.1f}%</td>"
            f"<td style='{td_style}'>{float(m['unlev_h20_now_pct']):.0f}% ({_esc(m['unlev_h20_action'])})</td>"
            "</tr>"
        )

    html_body = f"""<!DOCTYPE html>
<html>
<body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Arial,sans-serif;color:#1a202c;max-width:860px;margin:0 auto;padding:16px;">
  <div style="background:{badge_bg};color:#ffffff;padding:12px 16px;border-radius:6px;margin-bottom:16px;">
    <div style="font-size:18px;font-weight:700;">Daily HHT Trading Sheet &mdash; {_esc(badge_txt)}</div>
    <div style="font-size:13px;opacity:0.92;">Generated: {_esc(gen_at)} &nbsp;|&nbsp; Account Size: ${capital:,.0f} USD</div>
  </div>

  <h3 style="margin:14px 0 6px;color:#1a365d;">1. Market Signal Scoreboard</h3>
  <table style="border-collapse:collapse;width:100%;">
    <thead>
      <tr>
        <th style="{th_style}">Market</th>
        <th style="{th_style}">Latest Close</th>
        <th style="{th_style}">Status &amp; 10d Slices</th>
        <th style="{th_style}">Score (Exit &le; 0)</th>
        <th style="{th_style}">Reading</th>
      </tr>
    </thead>
    <tbody>{''.join(mkt_rows_html)}</tbody>
  </table>
  {gold_note_html}

  <h3 style="margin:18px 0 6px;color:#1a365d;">2. Your ${capital:,.0f} USD ETF Portfolio Menu <i>(Pick ONE Row)</i></h3>
  <table style="border-collapse:collapse;width:100%;">
    <thead>
      <tr>
        <th style="{th_style}">Portfolio Option</th>
        <th style="{th_style}">US ETF</th>
        <th style="{th_style}">Japan ETF</th>
        <th style="{th_style}">Gold ETF</th>
        <th style="{th_style}">T-Bills</th>
        <th style="{th_style}">Exposure</th>
        <th style="{th_style}">What to Trade Today</th>
      </tr>
    </thead>
    <tbody>{''.join(opt_rows_html)}</tbody>
  </table>

  <h3 style="margin:18px 0 6px;color:#1a365d;">3. Wave Math Breakdown</h3>
  <table style="border-collapse:collapse;width:100%;">
    <thead>
      <tr>
        <th style="{th_style}">Market</th>
        <th style="{th_style}">10d Trend Slope</th>
        <th style="{th_style}">Hilbert Cycle</th>
        <th style="{th_style}">Total Score</th>
        <th style="{th_style}">Volatility</th>
        <th style="{th_style}">Slower [H=20]</th>
      </tr>
    </thead>
    <tbody>{''.join(wave_rows_html)}</tbody>
  </table>

  <p style="font-size:12px;color:#4a5568;margin-top:16px;">
    Automated alert from HHT Multi-Day Signal Engine. <code>NO TRADE — Keep $X</code> means stay invested at $X;
    if Total Wave Score drops &le; 0.00, slices rotate 10%/day into <code>SGOV</code> US T-Bills.
  </p>
</body>
</html>"""
    return subject, text_body, html_body


def send_telegram(token: str, chat_id: str, html_text: str) -> None:
    """Send HTML notification via Telegram Bot API."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({
        "chat_id": chat_id,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            if not res.get("ok"):
                raise RuntimeError(f"Telegram API returned error: {res}")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Telegram HTTP {exc.code}: {err_body}") from exc


def send_email(
    smtp_host: str,
    smtp_port: int,
    user: str,
    app_password: str,
    to_addrs: str,
    subject: str,
    text_body: str,
    html_body: str,
    attachments: list[Path],
) -> None:
    """Send multi-part plain+HTML email with optional file attachments over SSL or STARTTLS."""
    recipients = [a.strip() for a in to_addrs.split(",") if a.strip()]
    if not recipients:
        raise ValueError("No valid email recipients provided in EMAIL_TO / EMAIL_USER")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = ", ".join(recipients)
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    for path in attachments:
        if path.exists() and path.is_file():
            ctype_sub = "csv" if path.suffix.lower() == ".csv" else "markdown"
            msg.add_attachment(
                path.read_bytes(),
                maintype="text",
                subtype=ctype_sub,
                filename=path.name,
            )

    ctx = ssl.create_default_context()
    if smtp_port == 465:
        with smtplib.SMTP_SSL(smtp_host, smtp_port, context=ctx, timeout=25) as srv:
            srv.login(user, app_password)
            srv.send_message(msg)
    else:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=25) as srv:
            srv.ehlo()
            srv.starttls(context=ctx)
            srv.ehlo()
            srv.login(user, app_password)
            srv.send_message(msg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch daily HHT trading alerts to Telegram and/or Email.")
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=ROOT / "results" / "live" / "latest_summary.json",
        help="Path to latest_summary.json produced by live_daily_signals.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print rendered Telegram & Email alerts without sending network requests.",
    )
    parser.add_argument(
        "--require-channel",
        action="store_true",
        help="Exit with non-zero status if neither Telegram nor Email credentials are configured.",
    )
    args = parser.parse_args()

    if not args.summary_json.exists():
        print(f"[Error] Summary JSON not found at {args.summary_json}. Run live_daily_signals.py first.", file=sys.stderr)
        sys.exit(1)

    payload = json.loads(args.summary_json.read_text(encoding="utf-8"))
    tg_html = build_telegram_html(payload)
    subject, text_body, html_body = build_email_subject_and_bodies(payload)

    if args.dry_run:
        print("=== DRY RUN: EMAIL SUBJECT ===")
        print(subject)
        print("\n=== DRY RUN: TELEGRAM HTML MESSAGE ===")
        print(tg_html)
        print("\n=== DRY RUN: PLAIN-TEXT EMAIL BODY ===")
        print(text_body)
        return

    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    email_user = os.environ.get("EMAIL_USER", "").strip()
    email_pass = os.environ.get("EMAIL_APP_PASSWORD", "").strip()
    email_to = os.environ.get("EMAIL_TO", "").strip() or email_user
    smtp_host = os.environ.get("SMTP_HOST", "").strip() or "smtp.gmail.com"
    smtp_port_raw = os.environ.get("SMTP_PORT", "").strip() or "465"
    smtp_port = int(smtp_port_raw)

    sent_channels = []

    if tg_token and tg_chat_id:
        send_telegram(tg_token, tg_chat_id, tg_html)
        sent_channels.append("Telegram")
        print(f"[OK] Sent Telegram alert to chat_id={tg_chat_id}.")
    elif tg_token or tg_chat_id:
        print("[Warn] Partial Telegram config detected; set BOTH TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.", file=sys.stderr)

    if email_user and email_pass:
        live_dir = args.summary_json.parent
        attachments = [live_dir / "latest_recommendations.md"]
        csv_att = live_dir / "latest_stock_signals.csv"
        if not payload.get("index_only", False) and csv_att.exists():
            attachments.append(csv_att)
        send_email(smtp_host, smtp_port, email_user, email_pass, email_to, subject, text_body, html_body, attachments)
        sent_channels.append(f"Email ({email_to})")
        print(f"[OK] Sent Email alert '{subject}' to {email_to} via {smtp_host}:{smtp_port}.")
    elif email_user or email_pass:
        print("[Warn] Partial Email config detected; set BOTH EMAIL_USER and EMAIL_APP_PASSWORD.", file=sys.stderr)

    if not sent_channels:
        msg = (
            "[Info] No alert channels configured. Set TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID and/or "
            "EMAIL_USER + EMAIL_APP_PASSWORD (see CLOUD_ALERTS_SETUP.md)."
        )
        print(msg, file=sys.stderr if args.require_channel else sys.stdout)
        if args.require_channel:
            sys.exit(1)


if __name__ == "__main__":
    main()
