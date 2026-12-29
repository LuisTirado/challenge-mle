import unittest

from fastapi.testclient import TestClient

from challenge import app
from challenge.evaluate import evaluate


class TestApiContract(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, raise_server_exceptions=False)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual((response.status_code, response.json()), (200, {"status": "OK"}))

    def test_empty_batch_is_rejected(self):
        self.assertEqual(self.client.post("/predict", json={"flights": []}).status_code, 400)

    def test_batch_keeps_order_and_length(self):
        flights = [
            {"OPERA": "Grupo LATAM", "TIPOVUELO": "N", "MES": 7},
            {"OPERA": "Copa Air", "TIPOVUELO": "N", "MES": 3},
        ]
        self.assertEqual(self.client.post("/predict", json={"flights": flights}).json(), {"predict": [1, 0]})


class TestHeldOutEvaluation(unittest.TestCase):
    def test_model_beats_chance_on_unseen_flights(self):
        results = evaluate()
        self.assertAlmostEqual(results["random_33pct"]["roc_auc"], 0.640, delta=0.01)
        self.assertAlmostEqual(results["october_to_december"]["roc_auc"], 0.586, delta=0.01)
