import csv
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from churnops.cli import main
from churnops.data import FEATURES
from churnops.serving import make_handler


def test_cli_train_score_drift_end_to_end(tmp_path, capsys, sample_row):
    model_path = tmp_path / "model.pkl"
    assert main(["train", "--out", str(model_path), "--n", "2000"]) == 0
    train_out = json.loads(capsys.readouterr().out)
    assert model_path.exists()
    assert train_out["served_model"] == "logistic_regression"
    assert train_out["metrics"]["logistic_regression"]["roc_auc"] > 0.6

    rows_path = tmp_path / "rows.json"
    rows_path.write_text(json.dumps({"rows": [sample_row, sample_row]}))
    assert main(["score", "--model", str(model_path),
                 "--input", str(rows_path)]) == 0
    scored = json.loads(capsys.readouterr().out)
    assert len(scored["predictions"]) == 2
    assert scored["predictions"][0] == scored["predictions"][1]
    assert 0.0 <= scored["predictions"][0]["churn_probability"] <= 1.0

    assert main(["drift"]) == 0
    drift_out = json.loads(capsys.readouterr().out)
    assert drift_out["alert"] is False

    assert main(["drift", "--shifted"]) == 2  # alert exit code
    drift_out = json.loads(capsys.readouterr().out)
    assert drift_out["alert"] is True


def test_cli_score_csv_input(tmp_path, capsys, sample_row):
    model_path = tmp_path / "model.pkl"
    assert main(["train", "--out", str(model_path), "--n", "1500"]) == 0
    capsys.readouterr()
    csv_path = tmp_path / "rows.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FEATURES)
        writer.writeheader()
        writer.writerow(sample_row)
    assert main(["score", "--model", str(model_path),
                 "--input", str(csv_path)]) == 0
    scored = json.loads(capsys.readouterr().out)
    assert len(scored["predictions"]) == 1


def test_cli_score_invalid_row_returns_1(tmp_path, capsys, sample_row):
    model_path = tmp_path / "model.pkl"
    assert main(["train", "--out", str(model_path), "--n", "1500"]) == 0
    capsys.readouterr()
    bad = dict(sample_row, tenure_months=-3)
    rows_path = tmp_path / "bad.json"
    rows_path.write_text(json.dumps([bad]))
    assert main(["score", "--model", str(model_path),
                 "--input", str(rows_path)]) == 1
    assert "error" in capsys.readouterr().err


def test_cli_missing_model_returns_1(tmp_path, capsys, sample_row):
    rows_path = tmp_path / "rows.json"
    rows_path.write_text(json.dumps([sample_row]))
    assert main(["score", "--model", str(tmp_path / "nope.pkl"),
                 "--input", str(rows_path)]) == 1


def test_cli_drift_requires_both_files():
    with pytest.raises(SystemExit):
        main(["drift", "--reference", "only.json"])


@pytest.fixture()
def http_server(scorer):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(scorer))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _post(url, payload):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_http_health_and_predict(http_server, sample_row):
    with urllib.request.urlopen(http_server + "/health", timeout=5) as resp:
        assert json.loads(resp.read())["status"] == "ok"
    status, body = _post(http_server + "/predict", {"rows": [sample_row]})
    assert status == 200
    assert 0.0 <= body["predictions"][0]["churn_probability"] <= 1.0


def test_http_invalid_input_400(http_server, sample_row):
    bad = dict(sample_row)
    del bad["monthly_charges"]
    status, body = _post(http_server + "/predict", {"rows": [bad]})
    assert status == 400 and "error" in body
    status, body = _post(http_server + "/predict", {"nope": []})
    assert status == 400
    status, _ = _post(http_server + "/unknown", {"rows": [sample_row]})
    assert status == 404
