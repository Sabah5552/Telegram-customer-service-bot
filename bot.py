"""
Nasi Kandar Bistro: AI food-ordering assistant on Telegram.

A customer can order from the menu, give a delivery address (typed or as a
location pin), see the delivery fee worked out from real distance, and pay by
cash on delivery or QR. A QR payment receipt is checked by a local
visual-question-answering model before the order is confirmed.

Built during an AI research internship at Taylor's University (2025-2026).
"""

import os
import random
import time
import traceback
from math import atan2, cos, radians, sin, sqrt

import requests
import telebot
from dotenv import load_dotenv
from telebot import types
from transformers import pipeline

# --- CONFIGURATION -----------------------------------------------------------
load_dotenv()
TOKEN = os.getenv("TELEGRAM_TOKEN")
if not TOKEN:
    raise SystemExit("TELEGRAM_TOKEN is missing. Copy .env.example to .env and add your bot token.")

bot = telebot.TeleBot(TOKEN)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QR_IMAGE_PATH = os.path.join(BASE_DIR, "images", "qr_code.jpg")

# Restaurant location (Kuala Lumpur city centre) and delivery pricing
RESTAURANT_LAT, RESTAURANT_LON = 3.1390, 101.6869
BASE_DELIVERY_FEE = 2.00      # RM
FEE_PER_KM = 0.50             # RM per km
MAX_DELIVERY_KM = 50

NOMINATIM_HEADERS = {"User-Agent": "NasiKandarBistroBot/1.0 (student project)"}

# --- AI MODEL: receipt check --------------------------------------------------
print("Loading the receipt-checking model (first run downloads it)...")
try:
    receipt_model = pipeline("visual-question-answering", model="dandelin/vilt-b32-finetuned-vqa")
    print("Receipt model ready.")
except Exception as e:  # the bot still works; receipts go to a manual check
    print(f"Could not load the receipt model: {e}")
    receipt_model = None

# --- MENU ---------------------------------------------------------------------
MENU_ITEMS = {
    "1": ("Nasi Kandar Ayam Goreng", 12.00),
    "2": ("Nasi Kandar Daging Hitam", 15.00),
    "3": ("Nasi Kandar Sotong Besar", 20.00),
    "4": ("Nasi Kandar Ikan Bawal", 18.00),
    "5": ("Teh Tarik Ikat Tepi", 3.50),
    "6": ("Nasi Kandar Kambing", 16.00),
    "7": ("Mee Goreng Mamak", 8.00),
    "8": ("Roti Canai with Curry", 6.00),
    "9": ("Nasi Lemak Special", 10.00),
    "10": ("ABC Juice", 4.50),
    "11": ("Kopi O", 2.50),
    "12": ("Satay Ayam (10 sticks)", 14.00),
}

# Conversation state per chat (kept in memory; resets when the bot restarts)
user_data = {}


# --- HELPERS --------------------------------------------------------------------
def md(text):
    """Escape text from users or maps so it cannot break Telegram Markdown."""
    for ch in ("\\", "_", "*", "`", "["):
        text = text.replace(ch, "\\" + ch)
    return text


def get_step(chat_id):
    return user_data.setdefault(chat_id, {"step": "start"})["step"]


def distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points (Haversine formula)."""
    r = 6371.0
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return r * 2 * atan2(sqrt(a), sqrt(1 - a))


def delivery_fee(km):
    return round(BASE_DELIVERY_FEE + km * FEE_PER_KM, 2)


def menu_text(title):
    lines = [title, "", "Reply with the *number* of a dish:", ""]
    lines += [f"*{k}.* {name} - RM {price:.2f}" for k, (name, price) in MENU_ITEMS.items()]
    return "\n".join(lines)


def order_lines(chat_id):
    items = user_data[chat_id]["order_items"]
    return "\n".join(f"• {name}: RM {price:.2f}" for name, price in items)


def geocode(address_text):
    """Find a typed address in Malaysia with OpenStreetMap, trying looser searches if needed."""
    import re
    url = "https://nominatim.openstreetmap.org/search"
    attempts = [address_text]
    cleaned = re.sub(r"(?i)\b(?:block|blok|unit|level|lot|suite)\s*[\w-]+|\bno\.?\s*\d[\w-]*", "", address_text)
    cleaned = " ".join(re.sub(r"[^\w\s,]", "", cleaned).split())
    attempts.append(cleaned)
    words = address_text.split()
    if len(words) > 2:
        attempts.append(" ".join(words[:3]) + " Malaysia")

    for query in dict.fromkeys(attempts):  # unique, in order
        if not query:
            continue
        try:
            params = {"q": query, "countrycodes": "my", "format": "json", "limit": 1}
            results = requests.get(url, params=params, headers=NOMINATIM_HEADERS, timeout=10).json()
        except Exception as e:
            print(f"Geocoding failed for '{query}': {e}")
            continue
        if results:
            r = results[0]
            return {"name": r["display_name"], "lat": float(r["lat"]), "lon": float(r["lon"])}
    return None


def reverse_geocode(lat, lon):
    try:
        params = {"lat": lat, "lon": lon, "format": "json"}
        r = requests.get("https://nominatim.openstreetmap.org/reverse",
                         params=params, headers=NOMINATIM_HEADERS, timeout=10).json()
        return r.get("display_name") or f"GPS {lat:.5f}, {lon:.5f}"
    except Exception:
        return f"GPS {lat:.5f}, {lon:.5f}"


def check_receipt(image_bytes):
    """
    Ask the vision model two questions about the photo.
    Returns True (looks like a receipt with a total), False (does not),
    or None (model unavailable or failed, so a person must check).
    """
    if receipt_model is None:
        return None
    tmp_path = os.path.join(BASE_DIR, "tmp_receipt.jpg")
    try:
        with open(tmp_path, "wb") as f:
            f.write(image_bytes)

        def top(result):
            r = result[0] if isinstance(result, list) and result else result
            return (r.get("answer", "").lower(), r.get("score", 0.0)) if isinstance(r, dict) else ("", 0.0)

        is_receipt, s1 = top(receipt_model(image=tmp_path, question="Is this a receipt?"))
        total, s2 = top(receipt_model(image=tmp_path, question="How much is the total?"))
        print(f"Receipt check: is_receipt={is_receipt} ({s1:.2f}), total={total} ({s2:.2f})")
        return ("yes" in is_receipt and s1 > 0.5) and (total != "" and s2 > 0.5)
    except Exception:
        traceback.print_exc()
        return None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def offer_payment(chat_id, address, km):
    """Save the address and fee, show the order summary and ask how to pay."""
    fee = delivery_fee(km)
    data = user_data[chat_id]
    data.update(address=address, distance_km=km, delivery_charge=fee, step="choosing_payment")
    total = data["total_food_price"] + fee

    markup = types.ReplyKeyboardMarkup(one_time_keyboard=True, resize_keyboard=True)
    markup.add("💵 Cash on Delivery", "📲 QR Pay")
    bot.send_message(
        chat_id,
        f"✅ *Address found*\n{md(address)}\n\n"
        f"📏 Distance: {km:.1f} km\n"
        f"🛵 Delivery fee: RM {fee:.2f}\n\n"
        f"💰 *ORDER SUMMARY*\n{order_lines(chat_id)}\n"
        f"🚚 Delivery: RM {fee:.2f}\n"
        f"💵 *TOTAL: RM {total:.2f}*\n\n"
        f"How would you like to pay?",
        parse_mode="Markdown", reply_markup=markup,
    )


# =============================================================================
#                                  HANDLERS
# =============================================================================

# 1. Start, menu and greetings
@bot.message_handler(commands=["start", "menu", "order"])
@bot.message_handler(func=lambda m: (m.text or "").strip().lower() in {"hi", "hello", "hey"})
def show_menu(message):
    chat_id = message.chat.id
    user_data[chat_id] = {"step": "selecting_food", "order_items": [], "total_food_price": 0.0}
    bot.send_message(
        chat_id,
        menu_text("👋 Welcome to *Nasi Kandar Bistro*!\n\n🍛 *MENU* 🍛"),
        parse_mode="Markdown", reply_markup=types.ReplyKeyboardRemove(),
    )


# 2. Choose a dish
@bot.message_handler(func=lambda m: get_step(m.chat.id) == "selecting_food")
def handle_food_selection(message):
    chat_id = message.chat.id
    choice = (message.text or "").strip()
    if choice not in MENU_ITEMS:
        bot.reply_to(message, f"❌ Please reply with a dish number from 1 to {len(MENU_ITEMS)}.")
        return

    name, price = MENU_ITEMS[choice]
    data = user_data[chat_id]
    data["order_items"].append((name, price))
    data["total_food_price"] += price
    data["step"] = "confirming_more_items"

    markup = types.ReplyKeyboardMarkup(one_time_keyboard=True, resize_keyboard=True)
    markup.add("✅ Yes, add more items", "🚚 No, proceed to delivery")
    bot.send_message(
        chat_id,
        f"✅ Added: *{name}*\n\n🛒 *YOUR ORDER*\n{order_lines(chat_id)}\n\n"
        f"💰 *Food total: RM {data['total_food_price']:.2f}*\n\nWould you like to add more?",
        parse_mode="Markdown", reply_markup=markup,
    )


# 2b. Add more or go to delivery
@bot.message_handler(func=lambda m: get_step(m.chat.id) == "confirming_more_items")
def handle_more_items(message):
    chat_id = message.chat.id
    if message.text == "✅ Yes, add more items":
        user_data[chat_id]["step"] = "selecting_food"
        bot.send_message(chat_id, menu_text("🍛 *ADD MORE ITEMS* 🍛"),
                         parse_mode="Markdown", reply_markup=types.ReplyKeyboardRemove())
    elif message.text == "🚚 No, proceed to delivery":
        user_data[chat_id]["step"] = "providing_address"
        bot.send_message(
            chat_id,
            "📍 *Delivery address*\n\n"
            "• Type your full address (e.g. *123 Jalan Bukit Bintang, Kuala Lumpur*), or\n"
            "• Tap 📎 → *Location* to share a pin.",
            parse_mode="Markdown", reply_markup=types.ReplyKeyboardRemove(),
        )
    else:
        bot.reply_to(message, "Please use the buttons below.")


# 3a. Typed address: checked on the map, fee from real distance
@bot.message_handler(func=lambda m: get_step(m.chat.id) == "providing_address")
def handle_address(message):
    chat_id = message.chat.id
    text = (message.text or "").strip()
    if len(text) < 5 or not any(c.isalpha() for c in text):
        bot.reply_to(message, "❌ That doesn't look like an address. Please include the street and city.")
        return

    bot.send_message(chat_id, "🔎 Checking the map...")
    place = geocode(text)
    if not place:
        bot.reply_to(message, "❌ *Address not found* in Malaysia. Please add the city or postcode, "
                              "e.g. _Menara Maybank, Kuala Lumpur_.", parse_mode="Markdown")
        return

    km = distance_km(RESTAURANT_LAT, RESTAURANT_LON, place["lat"], place["lon"])
    if km > MAX_DELIVERY_KM:
        bot.reply_to(message, f"❌ That address is {km:.0f} km away. We deliver up to {MAX_DELIVERY_KM} km.")
        return
    offer_payment(chat_id, place["name"], km)


# 3b. Shared location pin
@bot.message_handler(content_types=["location"], func=lambda m: get_step(m.chat.id) == "providing_address")
def handle_location_pin(message):
    chat_id = message.chat.id
    lat, lon = message.location.latitude, message.location.longitude
    km = distance_km(RESTAURANT_LAT, RESTAURANT_LON, lat, lon)
    if km > MAX_DELIVERY_KM:
        bot.send_message(chat_id, f"❌ Your location is {km:.0f} km away. We deliver up to {MAX_DELIVERY_KM} km.")
        return
    offer_payment(chat_id, reverse_geocode(lat, lon), km)


# 4. Payment method
@bot.message_handler(func=lambda m: get_step(m.chat.id) == "choosing_payment")
def handle_payment_choice(message):
    chat_id = message.chat.id
    if message.text == "💵 Cash on Delivery":
        complete_order(chat_id, "Cash on Delivery")
    elif message.text == "📲 QR Pay":
        data = user_data[chat_id]
        data["step"] = "uploading_proof"
        total = data["total_food_price"] + data["delivery_charge"]
        caption = (f"📲 *Scan to pay RM {total:.2f}*\n\n"
                   f"Then send a *photo of your receipt* here.\n_Demo QR: not a real payment code._")
        try:
            with open(QR_IMAGE_PATH, "rb") as qr:
                bot.send_photo(chat_id, qr, caption=caption, parse_mode="Markdown",
                               reply_markup=types.ReplyKeyboardRemove())
        except Exception as e:
            print(f"Could not send QR image: {e}")
            bot.send_message(chat_id, f"Please pay RM {total:.2f} and send a photo of your receipt.",
                             reply_markup=types.ReplyKeyboardRemove())
    else:
        bot.reply_to(message, "Please choose one of the buttons below.")


# 5. Receipt photo: AI check
@bot.message_handler(content_types=["photo"], func=lambda m: get_step(m.chat.id) == "uploading_proof")
def handle_receipt(message):
    chat_id = message.chat.id
    bot.reply_to(message, "🤖 Checking your receipt...")
    try:
        file_info = bot.get_file(message.photo[-1].file_id)
        result = check_receipt(bot.download_file(file_info.file_path))
    except Exception:
        traceback.print_exc()
        result = None

    if result is True:
        bot.send_message(chat_id, "✅ Receipt verified.")
        complete_order(chat_id, "QR payment (receipt verified)")
    elif result is False:
        bot.send_message(chat_id, "⚠️ I couldn't find a receipt total in that photo. Please send a clearer photo.")
    else:
        bot.send_message(chat_id, "🧾 Receipt received. Our staff will confirm the payment.")
        complete_order(chat_id, "QR payment (manual check)")


# 6. Confirmation and simulated rider update
def complete_order(chat_id, payment_method):
    data = user_data[chat_id]
    fee = data.get("delivery_charge", 0.0)
    total = data["total_food_price"] + fee
    bot.send_message(
        chat_id,
        f"🧾 *ORDER CONFIRMED*\n▬▬▬▬▬▬▬▬▬▬▬▬\n{order_lines(chat_id)}\n"
        f"📍 *Address:* {md(data['address'])}\n"
        f"🚚 *Delivery:* RM {fee:.2f}\n"
        f"💳 *Payment:* {payment_method}\n▬▬▬▬▬▬▬▬▬▬▬▬\n"
        f"💰 *TOTAL: RM {total:.2f}*\n\n👨‍🍳 _The kitchen is preparing your food..._",
        parse_mode="Markdown", reply_markup=types.ReplyKeyboardRemove(),
    )
    time.sleep(2)
    eta = max(15, round(data.get("distance_km", 5) * 3 + random.randint(5, 10)))
    bot.send_message(
        chat_id,
        f"🛵 *Rider on the way* (demo)\nEstimated arrival: about {eta} minutes.\n\n"
        f"🙏 Thank you for ordering from Nasi Kandar Bistro! Type *hi* to order again.",
        parse_mode="Markdown",
    )
    user_data[chat_id] = {"step": "start"}


# Anything else
@bot.message_handler(func=lambda m: True, content_types=["text", "photo", "sticker", "voice", "document"])
def fallback(message):
    step = get_step(message.chat.id)
    if step == "start":
        bot.reply_to(message, "Hello! Type *hi* or /menu to start an order.", parse_mode="Markdown")
    elif step == "uploading_proof":
        bot.reply_to(message, "Please send your receipt as a *photo*.", parse_mode="Markdown")
    elif step == "providing_address":
        bot.reply_to(message, "Please type your address or share a location pin.")


if __name__ == "__main__":
    print("Nasi Kandar Bistro bot is running.")
    bot.infinity_polling()
