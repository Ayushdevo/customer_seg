from contextlib import contextmanager
import http.client
from http.server import HTTPServer
import json
import threading

import pytest

from test_vercel_api import endpoint


@contextmanager
def serving():
    class QuietHandler(endpoint.handler):
        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), QuietHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("content_type", [None, "text/plain", "application/x-www-form-urlencoded"])
def test_http_rejects_non_json_without_running_prediction(monkeypatch, content_type):
    def must_not_predict(payload):
        raise AssertionError("Unsupported media types must not run prediction")

    monkeypatch.setattr(endpoint, "predict", must_not_predict)
    headers = {} if content_type is None else {"Content-Type": content_type}
    with serving() as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        connection.request("POST", "/api/predict", b"{}", headers)
        response = connection.getresponse()
        assert response.status == 415
        assert json.loads(response.read())["error"] == "Content-Type must be application/json"
        connection.close()


@pytest.mark.parametrize("content_type", ["application/json", "application/json; charset=utf-8", "Application/JSON"])
def test_http_accepts_json_media_type_and_charset(monkeypatch, content_type):
    monkeypatch.setattr(endpoint, "predict", lambda payload: {"cluster": 0})
    with serving() as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        connection.request("POST", "/api/predict", b"{}", {"Content-Type": content_type})
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Cache-Control") == "no-store"
        assert json.loads(response.read()) == {"cluster": 0}
        connection.close()


def test_http_unknown_paths_do_not_report_health_or_run_prediction(monkeypatch):
    monkeypatch.setattr(endpoint, "predict", lambda payload: (_ for _ in ()).throw(AssertionError("unexpected prediction")))
    with serving() as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        for method in ("GET", "POST"):
            connection.request(method, "/not-the-prediction-endpoint", b"{}" if method == "POST" else None,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            assert response.status == 404
            assert json.loads(response.read())["error"] == "Endpoint not found"
        connection.request("GET", "/api/predict?check=1")
        response = connection.getresponse()
        assert response.status == 200
        response.read()
        connection.close()


@pytest.mark.parametrize("constant", ["Infinity", "-Infinity", "NaN"])
def test_nonstandard_json_constants_rejected_even_in_extra_fields(constant):
    with serving() as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        body = '{"recency":1,"frequency":2,"monetary":3,"extra":' + constant + '}'
        connection.request("POST", "/api/predict", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 400
        assert "Invalid JSON constant" in json.loads(response.read())["error"]
        connection.close()


@pytest.mark.parametrize("error_type", [ValueError, TypeError, OverflowError])
def test_invalid_model_output_is_a_service_failure(monkeypatch, error_type):
    monkeypatch.setattr(endpoint, "models", lambda: (None, None))

    def broken(*args, **kwargs):
        raise error_type("internal model detail")

    monkeypatch.setattr(endpoint, "predict_customer_cluster", broken)
    with serving() as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        connection.request("POST", "/api/predict", '{"recency":1,"frequency":2,"monetary":3}',
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 503
        assert "internal model detail" not in response.read().decode()
        connection.close()


@pytest.mark.parametrize("number", ["1e999", "-1e999"])
def test_json_overflow_rejected_before_inference(monkeypatch, number):
    def must_not_predict(_):
        pytest.fail("Nonfinite values must not reach inference")

    monkeypatch.setattr(endpoint, "predict", must_not_predict)
    with serving() as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        body = '{"recency":1,"frequency":2,"monetary":3,"extra":' + number + '}'
        connection.request("POST", "/api/predict", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 400
        assert "finite floating-point range" in json.loads(response.read())["error"]
        connection.close()


@pytest.mark.parametrize(("length", "status", "error"), [
    (None, 411, "Content-Length is required"),
    ("-1", 400, "Invalid Content-Length"),
    ("0", 400, "JSON request body is empty"),
    ("8193", 413, "Request must contain at most 8 KB of JSON"),
])
def test_http_reports_request_length_problems_separately(length, status, error):
    with serving() as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        connection.putrequest("POST", "/api/predict")
        connection.putheader("Content-Type", "application/json")
        if length is not None:
            connection.putheader("Content-Length", length)
        connection.endheaders()
        response = connection.getresponse()
        assert response.status == status
        assert json.loads(response.read())["error"] == error
        connection.close()
