# Nasi Kandar Bistro: AI Food-Ordering Assistant on Telegram

> A Telegram assistant that takes a restaurant order from start to finish: menu, address check on a real map, delivery fee from real distance, payment, and an AI check of the payment receipt.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![Telegram](https://img.shields.io/badge/Telegram-Bot_API-26A5E4) ![Hugging Face](https://img.shields.io/badge/AI-Hugging_Face_ViLT-FFD21E) ![OpenStreetMap](https://img.shields.io/badge/maps-OpenStreetMap-7EBC6F) ![Railway](https://img.shields.io/badge/deployed_on-Railway-0B0D0E)

Built during my **AI research internship at Taylor's University** (September 2025 – January 2026), supervised by Prof. Dr. Noor Zaman Jhanjhi.

**🌐 Landing page:** [sabahkarim345.wixsite.com/clicklaunch](https://sabahkarim345.wixsite.com/clicklaunch) · **🤖 Bot:** [@Nasikanadarbot](https://t.me/Nasikanadarbot) *(the Railway server is currently off, so the bot will not reply; see [Run It Yourself](#run-it-yourself))*

<p align="center">
  <img src="images/landing_page.png" alt="Landing page I designed in Wix, with a Start Ordering on Telegram button" width="820">
</p>

## The Problem

Small restaurants in Malaysia take most delivery orders by chat, and staff answer the same questions by hand all day: what's on the menu, how much is delivery, did the payment go through. The aim was an **agent that handles the whole order by itself**, so staff only need to cook and deliver.

## In Action

<p align="center">
  <img src="images/chat_demo.png" alt="The bot in Telegram: menu, order and confirmation" width="430">
  <img src="images/architecture.png" alt="System architecture: Telegram, Python backend, AI module and map services" width="330">
</p>
<p align="center"><i>Left: the bot (@Nasikanadarbot) during the internship deployment; the customer's address is blurred. Right: system architecture.</i></p>

## What the Assistant Does

```mermaid
flowchart LR
    A[Customer says hi] --> B[Menu]
    B --> C[Pick dishes<br/>add more or continue]
    C --> D{Address}
    D -->|typed| E[Found on<br/>OpenStreetMap?]
    D -->|location pin| F[Reverse geocode]
    E -->|no| D
    E -->|yes| G[Distance and<br/>delivery fee]
    F --> G
    G --> H{Payment}
    H -->|cash| K[Order confirmed]
    H -->|QR| I[Customer sends<br/>receipt photo]
    I --> J{AI receipt check}
    J -->|receipt with total| K
    J -->|unclear photo| I
    J -->|model unavailable| L[Staff check] --> K
```

- **Ordering:** a numbered menu of 12 dishes; customers can keep adding items and see a running total.
- **Real address check:** typed addresses are looked up on **OpenStreetMap (Nominatim)**. If the exact address is not found, the bot retries without unit or block numbers, then with the building name. Customers can also share a **location pin**.
- **Fair delivery fee:** the distance from the restaurant is calculated with the **Haversine formula**: RM 2.00 base + RM 0.50 per km, up to 50 km.
- **AI receipt check:** for QR payments, the receipt photo goes to a **visual question-answering model** (ViLT, from Hugging Face) that answers "Is this a receipt?" and "How much is the total?". The order is confirmed only if both answers are confident. If the model is unavailable, the order is flagged for a staff check, so a payment is never confirmed silently.
- **Robust conversation:** each customer's step is tracked, so out-of-order messages, stickers or wrong numbers get a helpful reply instead of breaking the flow.

## How It Was Built

The assistant was first planned for **WhatsApp**, but WhatsApp Business API access through providers such as WATI and Twilio was restricted for this use, so I moved it to **Telegram**, whose Bot API is open. I built the backend in Python and tried several hosts (Heroku and Netlify) before deploying it on **Railway**, where it runs as a long-running worker. I also designed a landing page in **Wix** (above) whose *Start Ordering on Telegram* button opens the bot in one click, so non-technical customers need no setup.

## Tech Stack

| Part | Tools |
|---|---|
| Bot | Python, pyTelegramBotAPI |
| AI | Hugging Face Transformers: `dandelin/vilt-b32-finetuned-vqa` |
| Maps | OpenStreetMap Nominatim (geocoding and reverse geocoding), Haversine distance |
| Hosting | Railway (`Procfile` worker) |

## Run It Yourself

1. Create a bot with [@BotFather](https://t.me/BotFather) on Telegram and copy its token.
2. Install and configure:
   ```bash
   git clone https://github.com/Sabah5552/Telegram-customer-service-bot.git
   cd Telegram-customer-service-bot
   pip install -r requirements.txt
   cp .env.example .env      # then paste your token into .env
   ```
3. Start it:
   ```bash
   python bot.py
   ```
   The first run downloads the ViLT model (about 0.5 GB). Then message your bot **hi** on Telegram.

**Deploy on Railway:** connect this repository, add `TELEGRAM_TOKEN` as a variable, and Railway starts the worker from the `Procfile`.

## Limitations

- **Demo restaurant:** the menu, the QR code (`images/qr_code.jpg`, marked as not a real payment code) and the rider update are for demonstration.
- **Receipt check is a first filter, not fraud detection:** ViLT is a general vision model, so a convincing fake receipt could pass. A production version would confirm payments with the bank's or payment provider's API.
- **Orders are kept in memory**, so they reset when the bot restarts. A real deployment would store them in a database and notify the kitchen.
- Nominatim is a free shared service with a usage limit of about one request per second, which suits a demo but not heavy traffic.

## Project Structure

```
├── bot.py              # The assistant: conversation flow, maps, fees, AI receipt check
├── images/            # Demo payment QR, landing page, chat screenshot, architecture
├── requirements.txt
├── Procfile            # Railway worker
└── .env.example        # Template for your bot token
```

## Author

**Sabah Azrin Karim**
[LinkedIn](https://www.linkedin.com/in/sabah-azrin-karim-387bb4215) · [GitHub](https://github.com/Sabah5552)
