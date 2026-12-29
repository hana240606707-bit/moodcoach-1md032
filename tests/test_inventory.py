"""S4.2 — invariant tests for the split / manifest files (run in CI when data files are present)."""
import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits.csv"
MANIFEST = ROOT / "data" / "manifest_3class.csv"
INV = ROOT / "results" / "inventory.json"
CLASSES = {"happy", "neutral", "angry"}


@unittest.skipUnless(SPLITS.exists() and MANIFEST.exists(), "data files not present")
class TestInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sp = pd.read_csv(SPLITS)
        cls.mf = pd.read_csv(MANIFEST)

    def test_splits_shape_and_counts(self):
        self.assertEqual(len(self.sp), 866)
        self.assertEqual(list(self.sp.columns), ["path", "label", "split"])
        self.assertEqual(self.sp["split"].value_counts().to_dict(), {"train": 606, "val": 130, "test": 130})
        self.assertEqual(self.sp["label"].value_counts().to_dict(), {"neutral": 348, "happy": 340, "angry": 178})
        self.assertEqual(set(self.sp["label"]), CLASSES)
        self.assertEqual(self.sp["path"].nunique(), 866)

    def test_manifest_usable_subset(self):
        self.assertEqual(len(self.mf), 866)
        self.assertEqual(int(self.mf["face_found"].astype(bool).sum()), 861)
        u = self.mf[self.mf["face_found"].astype(bool)]
        ct = pd.crosstab(u["label"], u["split"])
        self.assertEqual(int(ct.loc[:, "train"].sum()), 603)
        self.assertEqual(int(ct.loc[:, "val"].sum()), 129)
        self.assertEqual(int(ct.loc[:, "test"].sum()), 129)
        self.assertEqual(u["label"].value_counts().to_dict(), {"neutral": 347, "happy": 337, "angry": 177})

    def test_manifest_matches_splits(self):
        m = self.sp.merge(self.mf[["path", "label", "split"]], on="path", suffixes=("", "_mf"))
        self.assertEqual(len(m), 866)
        self.assertTrue((m["label"] == m["label_mf"]).all())
        self.assertTrue((m["split"] == m["split_mf"]).all())

    @unittest.skipUnless(INV.exists(), "inventory.json not present")
    def test_inventory_json_consistent(self):
        d = json.loads(INV.read_text(encoding="utf-8"))
        self.assertEqual(d["n_selected_3class"], 866)
        self.assertEqual(d["counts_per_split"], {"train": 606, "val": 130, "test": 130})
        self.assertEqual(d["md5_duplicates_3class"]["n_dup_groups"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
