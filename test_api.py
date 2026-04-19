import requests
import pandas as pd

url = "https://api.openaq.org/v2/measurements"
params = {
    "city": "Mumbai",
    "parameter": "pm25",
    "limit": 10,
    "order_by": "datetime",
    "sort": "desc"
}
response = requests.get(url, params=params)
if response.status_code == 200:
    print(response.json())
else:
    print("Failed with status:", response.status_code, response.text)
