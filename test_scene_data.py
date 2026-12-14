"""Run with python -m unittest test_scene_data from the release root."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from proposition_model.scene_data import (
    split_scenes, frame_key, validate_splits, resolve_split_paths,
    build_mixed_train_records, train_rules,
)


def row(scene, frame):
    return dict(sample_id=f"{scene}_{frame}_2", images=[f"CAM{i}/{frame}.jpg" for i in range(6)],
                ego_speed=21.5, target_prop_ids=[1], question_template="avoid_collision")


class SceneTests(unittest.TestCase):
    def test_groups(self):
        rows = [row(str(i), f"f{i}{j}") for i in range(12) for j in range(2)]
        parts = split_scenes(rows, "7:1:2", 42)
        validate_splits(parts)
        self.assertEqual(sum(map(len, parts.values())), len(rows))
        for group in parts.values():
            self.assertEqual(len(group), 2 * len({frame_key(x["sample_id"])[0] for x in group}))
        with self.assertRaises(ValueError):
            frame_key("unresolved")
        with self.assertRaises(ValueError):
            split_scenes(rows[:4], "7:1:2", 42)

    def test_image_and_scene_conflicts(self):
        parts = dict(train=[row("a","f")], val=[row("b","g")], test=[row("c","h")])
        parts["val"][0]["images"][2] = "/root/CAM2/f.jpg"
        with self.assertRaisesRegex(ValueError, "image"):
            validate_splits(parts)
        parts["val"] = [row("a","g")]
        with self.assertRaisesRegex(ValueError, "scene"):
            validate_splits(parts)

    def test_explicit_and_cached(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.json"
            path.write_text(json.dumps(dict(samples=[row(x,x) for x in "abcd"])))
            args = SimpleNamespace(train_data=str(path), val_data="", test_data="",
                                   split_ratio="7:1:2", split_seed=42, split_output_dir=tmp)
            paths = resolve_split_paths(args)
            self.assertEqual(paths, resolve_split_paths(args))
            bad = Path(paths[1])
            bad.write_text(json.dumps(dict(samples=json.loads(Path(paths[0]).read_bytes())["samples"])))
            with self.assertRaisesRegex(ValueError, "cache"):
                resolve_split_paths(args)
            args.train_data, args.val_data, args.test_data = paths
            with self.assertRaises(ValueError):
                resolve_split_paths(args)

    def test_qa_join(self):
        train = row("a","f")
        held = row("b","g")
        raw = [dict(idx="a_f_2", question="Best way to avoid a collision?", answer="stop",
                    image=train["images"])]
        for sid, views in [("a_f_5", train["images"]), ("b_g_5", held["images"]),
                           ("a_f_6", held["images"]), ("a_g_7", train["images"])]:
            raw.append(dict(idx=sid, question="Weather?", answer="Rain", image=views))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.json"
            path.write_text(json.dumps(raw))
            mixed = build_mixed_train_records(path, [train])
            self.assertEqual([x["sample_id"] for x in mixed], ["a_f_2","a_f_5"])
            self.assertEqual(mixed[0]["ego_speed"],21.5)
            self.assertEqual(len(build_mixed_train_records(path,[train],False)),1)

    def test_rule_support(self):
        rules = [dict(source_samples=["a","b"], support=2),dict(source_samples=["b"],support=1)]
        self.assertEqual(train_rules(rules,{"a"}),[dict(source_samples=["a"],support=1)])
        self.assertEqual(rules[0]["support"],2)


if __name__ == "__main__":
    unittest.main()
