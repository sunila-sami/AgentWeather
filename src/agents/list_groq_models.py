import os

import requests
from dotenv import load_dotenv

load_dotenv()
r = requests.get("https://api.groq.com/openai/v1/models",
                 headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
                 timeout=30)
print("HTTP", r.status_code)
if r.ok:
    for m in r.json()["data"]:
        print(m["id"])
else:
    print(r.text[:300])