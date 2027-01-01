"""Offline tests for the prospective evaluation protocol (src/validation/prospective.py)."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.validation import prospective as P  # noqa: E402


def _protocol(**over):
    p = P.example_protocol()
    p["study_id"] = "TEST-prospective-001"
    p["bootstrap"].update(resamples=300, min_units=20, min_clusters=5)
    p["target"].update(name="Synthetic test target", label_definition="Synthetic labels for unit tests")
    p["label_source"].update(name="Synthetic test labels", license="CC0 test fixture")
    for k, v in over.items():
        p[k] = v
    return p


def _frozen(tmp_path, protocol=None):
    p = protocol or _protocol()
    path = tmp_path / "frozen_protocol.json"
    env = P.freeze_protocol(p, path)
    return path, env, p


def _units(per_cluster):
    """per_cluster: list of (cluster_name, tp, fp, fn, tn)."""
    units, n = [], 0
    for cname, tp, fp, fn, tn in per_cluster:
        for _ in range(tp): units.append({"unit_id": f"u{n}", "cluster": cname, "label": 1, "prediction": 1}); n += 1
        for _ in range(fp): units.append({"unit_id": f"u{n}", "cluster": cname, "label": 0, "prediction": 1}); n += 1
        for _ in range(fn): units.append({"unit_id": f"u{n}", "cluster": cname, "label": 1, "prediction": 0}); n += 1
        for _ in range(tn): units.append({"unit_id": f"u{n}", "cluster": cname, "label": 0, "prediction": 0}); n += 1
    return units


def _obs(env, units, **over):
    o = {"study_id": env["protocol"]["study_id"], "protocol_sha256": env["protocol_sha256"],
         "collected_after_freeze": True, "units": units, "deviations": []}
    o.update(over)
    return o


def test_template_protocol_is_valid_and_canonical_hash_is_stable(tmp_path):
    p = P.example_protocol()
    assert P.validate_protocol(p) == {"valid": True, "errors": []}
    assert P.protocol_sha256(p) == P.protocol_sha256(copy.deepcopy(p))
    changed = copy.deepcopy(p); changed["primary_metric"] = "recall"
    assert P.protocol_sha256(changed) != P.protocol_sha256(p)

    path, env, _ = _frozen(tmp_path, _protocol())
    loaded = P.load_frozen_protocol(path)
    assert loaded["frozen"] is True and loaded["protocol_sha256"] == env["protocol_sha256"]
    assert P.verify_frozen_protocol(path)["valid"] is True
    with pytest.raises(FileExistsError):
        P.freeze_protocol(env["protocol"], path)       # write-once


def test_invalid_protocol_fields_are_rejected(tmp_path):
    p = _protocol(); p["primary_metric"] = "accuracy"
    assert not P.validate_protocol(p)["valid"]
    p = _protocol(); p["frozen_before_label_access"] = False
    assert not P.validate_protocol(p)["valid"]
    p = _protocol(); p["label_source"]["independent_of_detector"] = False
    assert not P.validate_protocol(p)["valid"]
    p = _protocol(); p["target"]["bbox_wgs84"] = [85.0, 28.0, 84.0, 27.0]
    assert not P.validate_protocol(p)["valid"]
    p = _protocol(); p["decision_rule"]["minimum_effect"] = -0.1
    assert not P.validate_protocol(p)["valid"]
    p = _protocol(); p["unexpected"] = 1
    assert not P.validate_protocol(p)["valid"]
    with pytest.raises(P.ProspectiveError):
        P.freeze_protocol({"protocol_version": "1.0"}, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def test_tampered_frozen_protocol_fails_closed(tmp_path):
    path, env, _ = _frozen(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["protocol"]["primary_metric"] = "recall"       # edit without updating hash
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(P.ProspectiveError, match="SHA-256"):
        P.load_frozen_protocol(path)
    assert P.verify_frozen_protocol(path)["valid"] is False
    res = P.evaluate_prospective(path, _obs(env, _units([("a", 1, 0, 0, 0)])))
    assert res["status"] == "invalid" and res["verdict"] == "invalid"


def test_evaluate_supported_uses_pre_specified_cluster_bootstrap(tmp_path):
    path, env, _ = _frozen(tmp_path)
    units = _units([(f"c{i}", 8, 1, 1, 10) for i in range(8)])      # IoU 0.8 in every cluster
    res = P.evaluate_prospective(path, _obs(env, units))
    assert res["status"] == "evaluated" and res["verdict"] == "supported"
    assert res["primary_metric"] == "iou" and res["estimate"] == pytest.approx(0.8)
    assert res["ci_lower"] == pytest.approx(0.8) and res["ci_upper"] == pytest.approx(0.8)
    assert res["counts"] == {"tp": 64, "fp": 8, "fn": 8, "tn": 80}
    assert res["n_units"] == 160 and res["n_clusters"] == 8
    assert res["protocol_sha256"] == env["protocol_sha256"]


def test_evaluate_not_supported_and_inconclusive(tmp_path):
    path, env, _ = _frozen(tmp_path)
    low = _units([(f"c{i}", 1, 10, 10, 10) for i in range(8)])     # IoU ~0.048
    res = P.evaluate_prospective(path, _obs(env, low))
    assert res["status"] == "evaluated" and res["verdict"] == "not_supported"

    # Heterogeneous clusters: very good and very poor -> CI spans threshold 0.15
    p = _protocol()
    p["decision_rule"].update(chance_baseline=0.10, minimum_effect=0.05)  # threshold 0.15
    path2, env2, _ = _frozen(tmp_path / "mix", p)
    good = ("g", 8, 1, 1, 10)
    poor = ("p", 1, 12, 12, 10)
    mixed = _units([(f"good{i}", *good[1:]) for i in range(4)] + [(f"poor{i}", *poor[1:]) for i in range(4)])
    res2 = P.evaluate_prospective(path2, _obs(env2, mixed))
    assert res2["status"] == "evaluated" and res2["verdict"] == "inconclusive"
    assert res2["ci_lower"] < res2["threshold"] < res2["ci_upper"]


def test_fail_closed_observations(tmp_path):
    path, env, _ = _frozen(tmp_path)
    good = _units([(f"c{i}", 8, 1, 1, 10) for i in range(8)])
    cases = [
        _obs(env, good, protocol_sha256="0" * 64),
        _obs(env, good, study_id="other-study"),
        _obs(env, good, collected_after_freeze=False),
        _obs(env, good, deviations=["changed threshold after seeing labels"]),
        _obs(env, good[:10]),
        _obs(env, good + [good[0]]),
        _obs(env, [{**good[0], "label": True}] + good[1:]),
        _obs(env, good, extra="not allowed"),
    ]
    for obs in cases:
        res = P.evaluate_prospective(path, obs)
        assert res["status"] == "invalid" and res["verdict"] == "invalid", res

    # Undefined primary metric (no positive labels) fails closed instead of scoring 0.
    no_pos = [{"unit_id": f"n{i}", "cluster": f"c{i % 8}", "label": 0, "prediction": 0} for i in range(30)]
    res = P.evaluate_prospective(path, _obs(env, no_pos))
    assert res["status"] == "invalid" and "undefined" in " ".join(res["reasons"])

    # Raw (unfrozen) protocol dict is not accepted as a frozen envelope.
    res = P.evaluate_prospective(_protocol(), _obs(env, good))
    assert res["status"] == "invalid"


def test_cli_freeze_verify_evaluate(tmp_path, capsys):
    p = _protocol()
    ppath = tmp_path / "protocol.json"
    ppath.write_text(json.dumps(p), encoding="utf-8")
    fpath = tmp_path / "frozen.json"
    assert P.main(["freeze", "--protocol", str(ppath), "--out", str(fpath)]) == 0
    assert P.load_frozen_protocol(fpath)["protocol_sha256"] == P.protocol_sha256(p)
    assert P.main(["verify", "--frozen", str(fpath)]) == 0

    env = P.load_frozen_protocol(fpath)
    units = _units([(f"c{i}", 8, 1, 1, 10) for i in range(8)])
    opath = tmp_path / "obs.json"
    opath.write_text(json.dumps(_obs(env, units)), encoding="utf-8")
    out = tmp_path / "result.json"
    assert P.main(["evaluate", "--frozen", str(fpath), "--observations", str(opath), "--out", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["verdict"] == "supported"

    bad = _obs(env, units, protocol_sha256="f" * 64)
    opath.write_text(json.dumps(bad), encoding="utf-8")
    assert P.main(["evaluate", "--frozen", str(fpath), "--observations", str(opath)]) == 1
    capsys.readouterr()
