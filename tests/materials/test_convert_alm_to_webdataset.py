import csv
import json
import tarfile
import zipfile
from pathlib import Path
from unittest import SkipTest, TestCase
from unittest.mock import patch

try:
    import ijson  # noqa: F401
    import openpyxl
    import pyarrow as pa
    import pyarrow.parquet as pq
except ModuleNotFoundError as exc:
    raise SkipTest(f"ALM conversion dependency not installed: {exc.name}") from exc

from applications.material_science import convert_alm_to_webdataset as convert


def read_split(bucket, split):
    manifest = json.loads((bucket / "manifest.json").read_text())
    samples = []
    for shard in manifest["splits"][split]["shards"]:
        with tarfile.open(bucket / split / shard["name"]) as tar:
            samples.extend(json.load(tar.extractfile(member)) for member in tar)
    return manifest, samples


class ConversionTest(TestCase):
    def setUp(self):
        from tempfile import TemporaryDirectory

        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "data"
        self.out = Path(self.tmp.name) / "out"

    def parquet(self, rel, rows):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)

    def test_generation_preserves_input_and_held_out_rows(self):
        self.parquet("ALM-Bench/alm_bench/app.parquet", [
            {"row_id": "a", "atoms_struct": {"elements": ["H"]}},
            {"row_id": "b", "atoms_struct": {"elements": ["He"]}},
        ])
        self.parquet("ALM-Bench/alm_bench/eval/app.parquet", [
            {"row_id": "held-out", "atoms_struct": {"elements": ["Li"]}},
        ])
        with patch.object(convert, "GENERATION", {"app": "alm_bench/app.parquet"}):
            convert.convert_generation(self.root, self.out, 1)
        bucket = self.out / "generation" / "app"
        manifest, train = read_split(bucket, "train")
        _, held_out = read_split(bucket, "eval")
        self.assertEqual(len(manifest["splits"]["train"]["shards"]), 2)
        self.assertEqual(train[1]["record"]["atoms_struct"]["elements"], ["He"])
        self.assertEqual(held_out[0]["record"]["row_id"], "held-out")
        self.assertTrue(manifest["complete"])
        self.assertFalse(manifest["training_ready"])
        with self.assertRaises(FileExistsError):
            with patch.object(convert, "GENERATION", {"app": "alm_bench/app.parquet"}):
                convert.convert_generation(self.root, self.out, 1)

    def test_structure_sources_require_all_splits_and_leave_narratives_unsplit(self):
        path = self.root / "LLM4Mat-Bench/data/mp/train.csv"
        path.parent.mkdir(parents=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["description", "cif_structure"])
            writer.writeheader()
            writer.writerow({"description": "one", "cif_structure": "cell"})
        self.parquet("GPT-Narratives-for-Materials/mp_gpt_narratives.parquet", [
            {"atoms": {"elements": ["H"]}, "gpt_text": "text"},
        ])
        with patch.object(convert, "LLM4MAT", ("mp",)), patch.object(convert, "NARRATIVES", ("mp",)):
            with self.assertRaisesRegex(FileNotFoundError, "mp/validation.csv"):
                convert.convert_structure_sources(self.root, self.out, 10)
            self.assertFalse(self.out.exists())
            for split in ("validation", "test"):
                (path.parent / f"{split}.csv").write_text("description,cif_structure\n")
            convert.convert_structure_sources(self.root, self.out, 10)
        for name in ("describe", "property_apps"):
            manifest, train = read_split(self.out / "understanding" / name, "train")
            _, unspecified = read_split(self.out / "understanding" / name, "unspecified")
            self.assertEqual(manifest["missing_inputs"], [])
            self.assertTrue(manifest["complete"])
            self.assertEqual(train[0]["record"]["cif_structure"], "cell")
            self.assertEqual(unspecified[0]["record"]["atoms"]["elements"], ["H"])

    def test_main_checks_all_family_inputs_before_converting(self):
        for family in ("generation", "understanding"):
            with self.subTest(family=family), \
                    patch("sys.argv", ["convert", "--data-root", str(self.root),
                                       "--output", str(self.out), "--family", family]), \
                    patch.object(convert, "convert_generation") as generation, \
                    patch.object(convert, "convert_structure_sources") as structure:
                with self.assertRaisesRegex(FileNotFoundError, "Missing required inputs"):
                    convert.main()
                generation.assert_not_called()
                structure.assert_not_called()
                self.assertFalse(self.out.exists())

    def test_incomplete_option_is_rejected(self):
        with patch("sys.argv", ["convert", "--data-root", str(self.root),
                                "--output", str(self.out), "--family", "understanding",
                                "--allow-incomplete"]):
            with self.assertRaises(SystemExit) as exc:
                convert.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.out.exists())

    def test_preflight_accepts_complete_inputs_and_camel_alternatives(self):
        paths = [
            "ALM-Bench/alm_bench/app.parquet",
            "ALM-Bench/alm_bench/eval/app.parquet",
            "LLM4Mat-Bench/data/mp/train.csv",
            "LLM4Mat-Bench/data/mp/validation.csv",
            "LLM4Mat-Bench/data/mp/test.csv",
            "GPT-Narratives-for-Materials/mp_gpt_narratives.parquet",
            "jarvis/arXivdataset.json",
            "MaScQA/mascqa-eval.json",
            "MaScQA/scoresheets/all_questions.xlsx",
            "camel-ai/chemistry.zip",
            "camel-ai/physics/example.json",
        ]
        for rel in paths:
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with patch.object(convert, "GENERATION", {"app": "alm_bench/app.parquet"}), \
                patch.object(convert, "LLM4MAT", ("mp",)), \
                patch.object(convert, "NARRATIVES", ("mp",)):
            convert.validate_inputs(self.root, "generation")
            convert.validate_inputs(self.root, "understanding")
            (self.root / paths[1]).unlink()
            with self.assertRaisesRegex(FileNotFoundError, "eval/app.parquet"):
                convert.validate_inputs(self.root, "generation")
            (self.root / paths[-1]).unlink()
            with self.assertRaisesRegex(FileNotFoundError, "camel-ai/physics"):
                convert.validate_inputs(self.root, "understanding")

    def test_mascqa_uses_topic_stratified_split_and_answers(self):
        root = self.root / "MaScQA"
        root.mkdir(parents=True)
        (root / "mascqa-eval.json").write_text(json.dumps({
            "topic": {"qids": [f"q{i}" for i in range(10)],
                      "questions": [f"question {i}" for i in range(10)]}
        }))
        book = openpyxl.Workbook()
        sheet = book.active
        sheet.append(["Question Info", "Correct Answer", "Question Type", "TOPIC"])
        for i in range(10):
            sheet.append([f"q{i}", "A", "MCQ", "topic"])
        (root / "scoresheets").mkdir()
        book.save(root / "scoresheets/all_questions.xlsx")
        convert.convert_mascqa(self.root, self.out, 10)
        bucket = self.out / "understanding/mascqa"
        manifest, train = read_split(bucket, "train")
        _, val = read_split(bucket, "validation")
        self.assertEqual((len(train), len(val)), (8, 2))
        self.assertFalse({x["record"]["id"] for x in train} & {x["record"]["id"] for x in val})
        self.assertEqual(val[0]["record"]["answer"], "A")
        self.assertEqual(manifest["additional_inputs"], ["MaScQA/scoresheets/all_questions.xlsx"])

    def test_arxiv_split_and_streaming(self):
        path = self.root / "jarvis/arXivdataset.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps([{"id": str(i), "title": "title", "abstract": "abstract"}
                                    for i in range(501)]))
        convert.convert_arxiv(self.root, self.out, 1000)
        bucket = self.out / "understanding/arxiv"
        _, train = read_split(bucket, "train")
        _, val = read_split(bucket, "validation")
        self.assertEqual((len(train), len(val)), (1, 500))
        self.assertNotEqual(train[0]["record"]["id"], val[0]["record"]["id"])

    def test_camel_keeps_same_named_files_from_both_sources(self):
        for name in ("chemistry", "physics"):
            path = self.root / "camel-ai" / name / "example.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"message_1": name, "message_2": "answer"}))
        convert.convert_camel(self.root, self.out, 10)
        _, rows = read_split(self.out / "understanding/camel", "validation")
        self.assertEqual({row["record"]["message_1"] for row in rows},
                         {"chemistry", "physics"})
        self.assertEqual(len({row["source"] for row in rows}), 2)

    def test_camel_reads_archives_without_extracting(self):
        root = self.root / "camel-ai"
        root.mkdir(parents=True)
        for name in ("chemistry", "physics"):
            with zipfile.ZipFile(root / f"{name}.zip", "w") as archive:
                archive.writestr("same.json", json.dumps({"message_1": name}))
        convert.convert_camel(self.root, self.out, 10)
        _, rows = read_split(self.out / "understanding/camel", "validation")
        self.assertEqual({row["record"]["message_1"] for row in rows}, {"chemistry", "physics"})
        self.assertEqual({row["source"] for row in rows},
                         {"camel-ai/chemistry.zip!same.json", "camel-ai/physics.zip!same.json"})
