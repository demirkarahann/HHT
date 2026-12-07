# Automated Nightly HHT Phone & Email Alerts (PC Off, `$0/month`)

Your repository now includes everything needed for **GitHub Actions** to wake up every weekday at **`23:30` Turkey Time (`20:30 UTC`)**, fetch live Yahoo Finance closes for **S&P 500** and **Nikkei 225**, compute the HHT model in **~15 seconds (`--index-only`)**, and send the `$1,000` trading sheet straight to your **Telegram** and/or **Email**.

---

## Step 1 — Push Your Folder to a **Private** GitHub Repository

1. Go to [GitHub New Repository](https://github.com/new), name it **`HHT`**, select **Private**, and click **Create repository** (do not add a README/gitignore since they already exist).
2. Open **PowerShell** inside `c:\Users\adkar\Documents\proje\HHT` and run:
   ```powershell
   git init
   git add .
   git commit -m "Initial HHT live trading & cloud alerts setup"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/HHT.git
   git push -u origin main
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
3. Wait ~45 seconds — you will receive today's formatted **Daily HHT Trading Sheet** directly on Telegram and/or Email!

From then on, GitHub runs automatically every **Monday–Friday at `23:30` Turkey Time (`20:30 UTC`)** with your PC turned completely off. *(Note: GitHub scheduled crons occasionally experience 5–15 minute queuing delays at top-of-hour/half-hour marks.)*

---

## Testing Locally on Your PC Anytime

You can also run the fast index-only mode or preview alerts locally inside `c:\Users\adkar\Documents\proje\HHT`:

```powershell
# Fast index-only live run (for ETF trading):
.\.venv\Scripts\python.exe scripts\live_daily_signals.py --index-only --capital 1000

# Preview the exact Telegram & Email alert text locally without sending:
.\.venv\Scripts\python.exe scripts\send_daily_alert.py --dry-run
```
