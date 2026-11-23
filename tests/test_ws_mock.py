"""End-to-end WebSocket smoke test; does not download or execute models."""
import os
import unittest

os.environ['MOCK_MODE'] = '1'
os.environ['GEN_INTERVAL_SECONDS'] = '0.02'

from fastapi.testclient import TestClient
from app.server import app


class WebSocketMockTest(unittest.TestCase):
    def test_text_to_mock_image(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/').status_code, 200)
            with client.websocket_connect('/ws') as ws:
                self.assertEqual(ws.receive_json()['type'], 'ready')
                ws.send_json({'type': 'text', 'value': '画一只猫'})
                ws.send_json({'type': 'text', 'value': '坐在雪地上'})
                seen = []
                for _ in range(8):
                    event = ws.receive_json()
                    seen.append(event['type'])
                    if event['type'] == 'image':
                        self.assertIn('snowy', event['prompt'])
                        self.assertGreater(len(event['png_base64']), 100)
                        break
                else:
                    self.fail('No image event; seen: ' + str(seen))


if __name__ == '__main__':
    unittest.main()
