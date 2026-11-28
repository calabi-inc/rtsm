"""The hand-checked reference: class overrides, ignored props, groups scored as one object."""
import json

import pytest
import synth_ledger as S

from rtsm.evaluation import gt_scorer as G
from rtsm.evaluation.metrics import MetricParams
from rtsm.evaluation.report import build_parser as report_parser
from rtsm.evaluation.report import write_report
from rtsm.evaluation.runner import build_parser as eval_parser

SEC = 1_000_000_000
T0 = 1_700_000_000 * SEC


def _box(center, extents):
    return {"center": list(center), "extents": list(extents), "q_xyzw": [0.0, 0.0, 0.0, 1.0]}


# a desk built from two adjacent pieces, a sheet of paper on it (the name table calls it a table), a chair
OBJECTS = [
    {"id": 0, "prim": "/Root/DeskA", "class": "table", "bbox3d_world": _box((0.0, 0.0, 0.5), (1.0, 1.0, 1.0))},
    {"id": 1, "prim": "/Root/DeskB", "class": "table", "bbox3d_world": _box((1.0, 0.0, 0.5), (1.0, 1.0, 1.0))},
    {"id": 2, "prim": "/Root/PaperTablet", "class": "table", "bbox3d_world": _box((0.2, 0.0, 1.01), (0.2, 0.3, 0.02))},
    {"id": 3, "prim": "/Root/Chair", "class": "chair", "bbox3d_world": _box((3.0, 0.0, 0.5), (0.5, 0.5, 1.0))},
]
STAMPS = [T0 + i * SEC for i in range(4)]


def _line(gid, pixels, bbox2d):
    return {"id": gid, "pixels": pixels, "bbox2d": bbox2d, "occlusion": None, "bbox3d_world": None}


def _write_sidecar(root):
    d = root / "gt"
    d.mkdir()
    (d / "objects.json").write_text(json.dumps(OBJECTS))
    lines = [{"frame": i, "ts_ns": ts, "T_wc_true": {"t": [0, -3, 1.4], "q_xyzw": [0, 0, 0, 1]}, "T_wc_published": {"t": [0, -3, 1.4], "q_xyzw": [0, 0, 0, 1]},
              "stamp_offset_s": 0.0, "objects": [_line(0, 600, [100, 200, 200, 300]), _line(1, 600, [200, 200, 300, 300]),
                                                 _line(2, 1500, [120, 190, 160, 200]), _line(3, 5000, [400, 150, 500, 400])]}
             for i, ts in enumerate(STAMPS)]
    (d / "gt.jsonl").write_text("\n".join(json.dumps(l) for l in lines) + "\n")
    (d / "meta.json").write_text(json.dumps({"schema": 1, "scene": "synthetic"}))
    return d


def _write_reference(root, body=None):
    p = root / "ref.yaml"
    p.write_text(body or """
schema: 1
scene: synthetic
objects:
  /Root/Chair: {class: chair, status: confirmed}
  /Root/PaperTablet: {status: ignore}
  /Root/NotInThisScene: {class: lamp}
groups:
  desk_1: {class: desk, status: corrected, members: [/Root/DeskA, /Root/DeskB]}
""", encoding="utf-8")
    return p


def _rows_and_summary():
    rows = []
    for i, ts in enumerate(STAMPS):
        rows.append({"kind": "frame", "t_sensor_ns": ts, "frame_seq": i})
        for oid, p in (("X1", (0.0, 0.0, 0.5)), ("X2", (1.0, 0.0, 0.5)), ("P", (0.2, 0.0, 1.01))):
            rows.append({"kind": "obs", "t_sensor_ns": ts, "frame_seq": i, "object_id": oid, "outcome": "created" if i == 0 else "matched", "p_world": list(p)})
    mem = [{"id": "X1", "xyz_world": [0.0, 0.0, 0.5], "label_primary": "desk", "confirmed": True, "hits": 4},
           {"id": "X2", "xyz_world": [1.0, 0.0, 0.5], "label_primary": "table", "confirmed": True, "hits": 4},
           {"id": "P", "xyz_world": [0.2, 0.0, 1.01], "label_primary": "book", "confirmed": True, "hits": 4}]
    return rows, {"memory": {"objects": mem}}


def test_without_a_reference_the_pieces_are_separate(tmp_path):
    sc = G.load_sidecar(_write_sidecar(tmp_path))
    rows, summary = _rows_and_summary()
    out = G.score_run(rows, summary, sc)
    s = out["summary"]
    by = {m["id"]: m for m in out["rtsm_objects"]}
    assert by["X1"]["gt_id"] == 0 and by["X2"]["gt_id"] == 1 and by["P"]["gt_id"] == 2          # the paper is the smallest box around P
    assert s["objects"]["precision"] == 1.0 and s["objects"]["n_on_ignored"] == 0
    assert s["truth"]["n_observable"] == 2 and s["truth"]["n_recalled"] == 1                     # paper + chair; each desk piece is under 1000 px
    assert s["labels_verified"] == {"n_pairs": 0, "exact": 0, "synonym": 0, "exact_frac": None, "agree_frac": None}
    # three true objects carry an RTSM object; only the first desk piece has an agreeing label (desk for table; book for the paper is not one)
    assert s["labels_by_truth"] == {"n": 3, "named": 2, "named_frac": pytest.approx(2 / 3), "n_verified": 0, "named_verified": 0, "named_verified_frac": None}
    assert s["reference"]["n_groups"] == 0 and out["reference"] is None


def test_reference_groups_ignores_and_overrides(tmp_path):
    sc = G.apply_reference(G.load_sidecar(_write_sidecar(tmp_path)), G.load_reference(_write_reference(tmp_path)))
    assert sorted(sc.objects) == [0, 3] and sorted(sc.ignored) == [2]
    desk = sc.objects[0]
    assert desk.cls == "desk" and desk.status == "corrected" and desk.members == ["/Root/DeskA", "/Root/DeskB"] and len(desk.boxes) == 2
    assert desk.volume == pytest.approx(2.0) and sc.objects[3].status == "confirmed"
    assert G.box_distance((1.4, 0.0, 0.5), desk) == 0.0 and G.box_distance((1.6, 0.0, 0.5), desk) == pytest.approx(0.1)   # the second piece's box counts
    line = sc.frames[STAMPS[0]]
    assert sorted(line) == [0, 3] and line[0]["pixels"] == 1200 and line[0]["bbox2d"] == [100, 200, 300, 300]
    assert sc.reference["n_groups"] == 1 and sc.reference["n_grouped_members"] == 2 and sc.reference["n_ignored"] == 1
    assert sc.reference["n_confirmed"] == 1 and sc.reference["n_corrected"] == 1 and sc.reference["unknown_prims"] == ["/Root/NotInThisScene"]

    rows, summary = _rows_and_summary()
    out = G.score_run(rows, summary, sc)
    s = out["summary"]
    by = {m["id"]: m for m in out["rtsm_objects"]}
    assert by["X1"]["gt_id"] == 0 and by["X2"]["gt_id"] == 0 and by["X1"]["gt_status"] == "corrected"
    assert by["P"]["on_ignored"] is True and by["P"]["gt_id"] is None                          # on the excluded paper, not on the desk under it
    # the paper leaves the denominators; the desk is one object carrying two RTSM objects
    assert s["objects"]["n"] == 3 and s["objects"]["n_on_ignored"] == 1 and s["objects"]["precision"] == 1.0 and s["objects"]["n_phantom"] == 0
    assert s["truth"]["n_observable"] == 2 and s["truth"]["n_recalled"] == 1 and s["truth"]["recall"] == 0.5     # desk (1200 px summed) + chair
    assert s["truth"]["n_duplicated"] == 1 and s["truth"]["duplicates_extra"] == 1
    # desk vs "desk" exact, desk vs "table" a synonym (read both ways); both on a hand-checked object
    assert s["labels"]["n_pairs"] == 2 and s["labels"]["exact"] == 1 and s["labels"]["synonym"] == 1
    assert s["labels_verified"] == {"n_pairs": 2, "exact": 1, "synonym": 1, "exact_frac": 0.5, "agree_frac": 1.0}
    assert s["labels_by_truth"] == {"n": 1, "named": 1, "named_frac": 1.0, "n_verified": 1, "named_verified": 1, "named_verified_frac": 1.0}
    assert s["reference"] == {"n_confirmed": 1, "n_corrected": 1, "n_ignored": 1, "n_groups": 1, "n_grouped_members": 2, "n_unknown_prims": 1}
    truth = {t["gt_id"]: t for t in out["truth_objects"]}
    assert truth[0]["members"] == ["/Root/DeskA", "/Root/DeskB"] and truth[0]["class"] == "desk" and truth[0]["n_rtsm_objects"] == 2


def test_synonyms_read_both_ways_and_bed_is_not_a_sofa():
    assert G.label_agreement("desk", "table", G.DEFAULT_SYNONYMS) == "synonym"
    assert G.label_agreement("table", "desk", G.DEFAULT_SYNONYMS) == "synonym"
    assert G.label_agreement("desk", "reception desks", G.DEFAULT_SYNONYMS) == "synonym"
    assert G.label_agreement("couch", "sofa", G.DEFAULT_SYNONYMS) == "synonym"                  # only the reverse entry exists
    assert G.label_agreement("sofa", "bed", G.DEFAULT_SYNONYMS) == "none"
    assert G.label_agreement("bin", "box", G.DEFAULT_SYNONYMS) == "none"
    # classes a hand-checked reference introduced: a signpost named an information desk is not a desk
    assert G.label_agreement("information desk", "sign", G.DEFAULT_SYNONYMS) == "synonym"
    assert G.label_agreement("information desk", "desk", G.DEFAULT_SYNONYMS) == "none"
    assert G.label_agreement("clipboard", "papers", G.DEFAULT_SYNONYMS) == "synonym"
    assert G.label_agreement("fire cabinet", "cabinet", G.DEFAULT_SYNONYMS) == "synonym"


@pytest.mark.parametrize("body, needle", [
    ("schema: 2\n", "schema 2"),
    ("objects:\n  /Root/Chair: {status: maybe}\n", "status"),
    ("groups:\n  a: {members: [/Root/DeskA]}\n  b: {members: [/Root/DeskA]}\n", "both"),
    ("objects:\n  /Root/DeskA: {class: desk}\ngroups:\n  a: {members: [/Root/DeskA, /Root/DeskB]}\n", "on its own"),
    ("groups:\n  a: {class: desk}\n", "members"),
])
def test_reference_is_validated(tmp_path, body, needle):
    with pytest.raises(ValueError, match=needle):
        G.load_reference(_write_reference(tmp_path, body))


def test_report_with_reference(tmp_path):
    out = tmp_path / "eval"
    (out / "run_1").mkdir(parents=True)
    rows, summary = _rows_and_summary()
    ledger = S.meta_row() + S.pose_rows(4, hz=1, t0_ns=T0) + [S.dequeue_line(ts, frame_seq=i) for i, ts in enumerate(STAMPS)]
    ledger += [S.obs_line(r["t_sensor_ns"], r["object_id"], r["outcome"], r["p_world"], frame_seq=r["frame_seq"]) for r in rows if r["kind"] == "obs"]
    (out / "run_1" / "events.jsonl").write_text("\n".join(json.dumps(r) for r in ledger) + "\n", encoding="utf-8")
    (out / "run_1" / "summary.json").write_text(json.dumps(S.summary_for(summary["memory"]["objects"], run_index=1)), encoding="utf-8")
    gt, ref = _write_sidecar(tmp_path), _write_reference(tmp_path)
    (out / "resolved.json").write_text(json.dumps({"input": "x.bag", "gt_dir": str(gt), "gt_reference": str(ref)}), encoding="utf-8")
    metrics_path, report_path = write_report(out, params=MetricParams())                        # both paths come from resolved.json
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    sc = m["aggregate"]["scalars"]
    assert sc["gt.reference.n_groups"]["value"] == 1 and sc["gt.objects.n_on_ignored"]["value"] == 1 and sc["gt.labels_verified.agree_frac"]["value"] == 1.0
    assert m["runs"][0]["gt"]["reference"]["path"] == str(ref)
    doc = report_path.read_text(encoding="utf-8")
    assert "label agreement on hand-checked objects only" in doc and "1 groups merging 2 prims" in doc
    # an explicit file wins; without one the report is the plain sidecar's
    (out / "resolved.json").write_text(json.dumps({"input": "x.bag", "gt_dir": str(gt)}), encoding="utf-8")
    write_report(out, params=MetricParams())
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["runs"][0]["gt"]["reference"] is None


def test_flags_parse():
    assert eval_parser().parse_args(["x.bag", "--gt", "d", "--gt-reference", "r.yaml"]).gt_reference == "r.yaml"
    assert report_parser().parse_args(["out", "--gt-reference", "r.yaml"]).gt_reference == "r.yaml"
