import requests

# 1. Start a session
session_test = requests.Session()

# The server expects auth, but we don't have a valid google cookie.
# Wait, let's just make a dummy request to see what it says.
res = requests.post("http://localhost:8000/api/upload", files={"file": ("test.mp4", b"dummy mp4 data", "video/mp4")})
print(f"Status Code: {res.status_code}")
print(f"Response: {res.text}")
