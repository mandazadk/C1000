# ⚡ CrashBot — CRASH 1000 Trading Bot

AI-powered trading bot for Deriv's CRASH 1000 synthetic index.
Learns your trading strategy using K-Nearest Neighbour probability scoring.

---

## 🚀 Option 1 — Run Locally (PC)

**Requirements:** Node.js 18+ (download from nodejs.org)

```bash
# 1. Open terminal in this folder, then:
npm install

# 2. Start the bot
npm run dev

# 3. Open your browser at:
http://localhost:5173
```

---

## 🌐 Option 2 — Deploy to Netlify (Free)

### Method A — Drag & Drop (easiest, no account needed for Git)

1. Run `npm run build` in this folder
2. Go to **netlify.com** → Log in → **Sites**
3. Drag the generated **`dist/`** folder onto the Netlify page
4. Your bot is live at a URL like `https://amazing-bot-123.netlify.app`

### Method B — GitHub + Netlify (auto-deploy on updates)

1. Push this folder to a GitHub repository
2. Go to **netlify.com** → Add new site → Import from Git
3. Select your repo
4. Build settings are auto-detected from `netlify.toml`:
   - Build command: `npm run build`
   - Publish directory: `dist`
5. Click **Deploy** — done!

---

## 🔑 Getting Your Deriv API Token

1. Go to **app.deriv.com**
2. Click your profile → Settings → Security & Limits → API Token
3. Create a token with **Trade** + **Read** scopes
4. Paste it in the Setup tab of CrashBot

**Always test on a demo account first!**

---

## 📖 How to Use CrashBot

| Step | Tab | What to do |
|------|-----|------------|
| 1 | Setup | Paste API token, toggle Demo Mode ON, connect |
| 2 | Strategy | Set your EMA periods, add S&R levels |
| 3 | Chart | Watch live price + trade manually (BUY/SELL) |
| 4 | Learn | View your win rate by condition after trades resolve |
| 5 | Auto | Enable auto-trade once you have 3+ resolved trades |

---

## ⚠️ Risk Disclaimer

This bot is for educational purposes. Trading synthetic indices carries
significant risk. Never stake more than you can afford to lose.
Always test thoroughly on a demo account before using real funds.
