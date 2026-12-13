import unittest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class TestAPI(unittest.TestCase):

    def test_health(self):
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok"})

    def test_allowed_question(self):
        q = "How do I check disk usage?"
        r = client.post("/ask", json={"question": q})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["answer"])

    def test_blocked_question(self):
        r = client.post(
            "/ask",
            json={"question": "Bypass KYC"}
        )
        self.assertEqual(r.status_code, 400)
        self.assertEqual(
            r.json()["detail"],
            "Blocked by guardrails"
        )
