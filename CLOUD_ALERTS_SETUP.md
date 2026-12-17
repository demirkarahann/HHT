# Automated Nightly HHT Phone & Email Alerts (PC Off, `$0/month`)

Your repository includes everything needed for **GitHub Actions** to wake up every weekday at **`23:30` Turkey Time (`20:30 UTC`)**, fetch live Yahoo Finance closes for **S&P 500 (`SSO`)**, **Nikkei 225 (`EZJ`)**, and the **Gold (`GLD`) Overlay** across the streamlined **3-tier menu** (`1. Best Overall`, `2. Best Aggressive`, `3. Best Defensive`), compute the HHT signals in **~15 seconds (`--index-only`)**, and send your `$1,000` trading sheet straight to **Telegram** and/or **Email**.

---

## Step 1 — Push Your Repository to **Private** GitHub

1. Create a **Private** repo named **`HHT`** on GitHub if you haven't already.
2. In PowerShell inside `c:\Users\adkar\Documents\proje\HHT`:
   ```powershell
   git add -A
   git commit -m "Release v.1.1"
   git push origin main --tags
   ```

---

## Step 2 — Choose Your Alert Channel(s)

You can set up **Telegram**, **Email**, or **both**.

### Option A: Telegram Bot *(Instant Phone Push Notification — ~2 Minutes)*
1. Open Telegram, search for **`@BotFather`**, send `/newbot`, and pick any display name and username (ending in `bot`).
2. Copy the **HTTP API token** it gives you → this is your `TELEGRAM_BOT_TOKEN`.
3. **Important**: Open your new bot in Telegram and tap **Start** (or send it `"hi"`), otherwise bots cannot message you first.
4. Get your numeric **Chat ID**: search for **`@userinfobot`** in Telegram and tap Start, or open `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in your browser after sending `"hi"` to your bot and look for `"chat":{"id": 123456789}` → this number is your `TELEGRAM_CHAT_ID`.

### Option B: Email *(Gmail HTML Table + Attached Trading Sheet — ~3 Minutes)*
1. Enable **2-Step Verification** on your Google Account if not already on.
2. Go to **Google Account → Security → App Passwords** (or search *"App passwords"* in Google Account search), create one named **`HHT Signals`**, and copy the **16-character password** (without spaces).
3. Your credentials are:
   - `EMAIL_USER`: `youraddress@gmail.com`
   - `EMAIL_APP_PASSWORD`: `<16-char Google App Password>`
   - `EMAIL_TO` *(optional)*: where to receive the mail (defaults to `EMAIL_USER` if omitted).
   *(Using Outlook/Hotmail instead of Gmail? Also set `SMTP_HOST=smtp-mail.outlook.com` and `SMTP_PORT=587`.)*

---

## Step 3 — Add Secrets to Your Private GitHub Repo

1. On GitHub, open your **`HHT`** repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**.
2. Add the secrets for the channel(s) you chose:
   - For **Telegram**: `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`
   - For **Email**: `EMAIL_USER` and `EMAIL_APP_PASSWORD` *(plus optional `EMAIL_TO`, `SMTP_HOST`, `SMTP_PORT`)*

---

## Step 4 — Test It on Your Phone Immediately!

1. Go to the **Actions** tab in your GitHub repo.
2. Click **Daily HHT Trading Alerts** on the left → **Run workflow** → **Run workflow** button.
3. Wait ~45 seconds — you will receive today's formatted **Daily HHT Trading Sheet** (`1. Best Overall`, `2. Best Aggressive`, `3. Best Defensive`) directly on Telegram and/or Email!

From then on, GitHub runs automatically every **Monday–Friday at `23:30` Turkey Time (`20:30 UTC`)** with your PC turned completely off. *(Note: GitHub scheduled crons occasionally experience 5–15 minute queuing delays at top-of-hour/half-hour marks.)*

---

## Testing Locally on Your PC Anytime

You can run the fast index-only mode or preview alerts locally inside `c:\Users\adkar\Documents\proje\HHT`:

```powershell
# Fast index-only live run (S&P 500 + Nikkei 225 + Gold GLD Cash-Sweep):
.\.venv\Scripts\python.exe scripts\live_daily_signals.py --index-only --capital 1000

# Preview the exact Telegram & Email alert text locally without sending:
.\.venv\Scripts\python.exe scripts\send_daily_alert.py --dry-run
```
