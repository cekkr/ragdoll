from __future__ import annotations

import json

from ragdoll import doctor, paths


def by_name(checks):
    return {c.name: c for c in checks}


def test_every_check_runs_and_says_how_to_fix(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    checks = doctor.run_checks()
    assert [c.name for c in checks][:3] == ["python", "runs", "git"]
    assert all(c.status in (doctor.OK, doctor.MISSING, doctor.ERROR) for c in checks)
    assert all(c.fix for c in checks if c.status != doctor.OK)
    found = by_name(checks)
    assert found["python"].status == doctor.OK
    assert found["runs"].status == doctor.OK and (tmp_path / "runs").is_dir()
    assert found["releases"].status == doctor.OK and "agentic-1k-v3" in found["releases"].detail


def test_reference_gguf_states(monkeypatch, tmp_path):
    gguf = tmp_path / "model.gguf"
    monkeypatch.setenv(paths.REFERENCE_GGUF_ENV, str(gguf))
    assert doctor.check_reference_gguf().status == doctor.MISSING
    gguf.write_bytes(doctor.LFS_POINTER + b"\noid sha256:abc\nsize 5\n")
    pointer = doctor.check_reference_gguf()
    assert pointer.status == doctor.ERROR and "LFS pointer" in pointer.detail
    gguf.write_bytes(b"GGUF" + bytes(100))
    assert doctor.check_reference_gguf().status == doctor.OK


def test_base_model_states(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.REFERENCE_MODEL_DIR_ENV, str(tmp_path))
    assert doctor.check_base_model().status == doctor.MISSING
    (tmp_path / "config.json").write_text("{}")
    shards = ["a.safetensors", "b.safetensors"]
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w1": shards[0], "w2": shards[1]}})
    )
    for shard in shards:
        (tmp_path / shard).write_bytes(doctor.LFS_POINTER)
    only_metadata = doctor.check_base_model()
    assert only_metadata.status == doctor.MISSING and "not downloaded" in only_metadata.detail
    (tmp_path / shards[0]).write_bytes(bytes(64))
    assert doctor.check_base_model().status == doctor.ERROR  # half downloaded
    (tmp_path / shards[1]).write_bytes(bytes(64))
    assert doctor.check_base_model().status == doctor.OK


def test_unwritable_runs_dir_is_an_error(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(blocker / "runs"))
    assert doctor.check_runs().status == doctor.ERROR


def test_cli(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(doctor, "CHECKS", (lambda: doctor.Check("a", doctor.OK, "fine", "x"),))
    assert doctor.main([]) == 0
    assert capsys.readouterr().out.startswith("a  ok")
    monkeypatch.setattr(
        doctor,
        "CHECKS",
        (
            lambda: doctor.Check("a", doctor.MISSING, "absent", "x", "get it"),
            lambda: doctor.Check("b", doctor.ERROR, "broken", "y", "repair it"),
        ),
    )
    assert doctor.main(["--json"]) == 1
    rows = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in rows] == ["missing", "error"]
    assert rows[1]["fix"] == "repair it"
