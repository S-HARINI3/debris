# alerts/notify.py
import json
import requests

def notify_console(message):
    print("ALERT:", message)

def notify_webhook(webhook_url, payload):
    try:
        r = requests.post(webhook_url, json=payload, timeout=5)
        print("Webhook status:", r.status_code)
    except Exception as e:
        print("Webhook error:", e)

if __name__ == "__main__":
    payload = {"type":"collision_alert","sat_id":"demo_sat","time":"2025-11-19T10:00:00Z","risk":"HIGH"}
    notify_console(payload)
    # Example: notify_webhook("https://example.com/webhook", payload)
