"""Structured catalog regression tests; no GPU, models or external data."""
import json
import unittest

from pokerag.tools.structured_catalog import StructuredCatalog, extract_species


def row(name, dex, lines, lead="", doc_id=None):
    return {
        "doc_id": doc_id or f"fixture:{dex}",
        "title": name + " (Pok\u00e9mon)",
        "revid": 123,
        "infobox_json": json.dumps({"0": [f"{name} | #{dex:04d}", *lines]}),
        "sections_json": json.dumps({"0": [{"kind": "lead", "heading_path": [],
                                             "char_start": 0, "char_end": len(lead)}]}),
        "text": lead,
    }


class StructuredCatalogTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            row("Pichu", 172, ["Electric | Unknown", "Egg Group No Eggs Discovered"],
                "Pichu is an Electric-type Pokemon."),
            row("Pikachu", 25, ["Electric | Unknown",
                "Egg Groups Field and Fairy or No Eggs Discovered Cosplay / Cap"],
                "Pikachu is an Electric-type Pokemon."),
            row("Zapdos", 145, ["Fighting | Flying", "Electric | Flying"],
                "Zapdos is a dual-type Electric / Flying Legendary Pokemon.\n"
                "In Galar, Zapdos has a dual-type Fighting / Flying regional form, Galarian Zapdos."),
            row("Geodude", 74, ["Rock | Ground", "Egg Group Mineral", "1 ft | 0.4 m",
                "0 ft | 0 m", "44 lbs | 20.0 kg"], "Geodude is a dual-type Rock / Ground Pokemon."),
            row("Golbat", 42, ["Poison | Flying", "Egg Group Flying"],
                "Golbat is a dual-type Poison / Flying Pokemon."),
            row("Ralts", 280, ["Psychic | Fairy", "Egg Groups Human-Like Gen VIII+ and Amorphous"],
                "Ralts is a dual-type Psychic / Fairy Pokemon."),
            row("Nidoran\u2640", 29, ["Poison | Unknown"], "Nidoran\u2640 is a Poison-type Pokemon."),
            row("Nidoran\u2642", 32, ["Poison | Unknown"], "Nidoran\u2642 is a Poison-type Pokemon."),
        ]
        self.catalog = StructuredCatalog.from_rows(self.rows, "fixture")

    def test_species_resolution_not_rank(self):
        self.assertEqual(self.catalog.lookup("Pikachu", "generation").value, 1)
        self.assertEqual(self.catalog.lookup("Pichu", "generation").value, 2)
        with self.assertRaisesRegex(ValueError, "unknown_entity"):
            self.catalog.resolve("Pika")
        with self.assertRaisesRegex(ValueError, "unknown_entity"):
            self.catalog.resolve("Nidoran")
        self.assertNotEqual(self.catalog.resolve("Nidoran\u2640")[0].doc_id,
                            self.catalog.resolve("Nidoran\u2642")[0].doc_id)

    def test_regional_type_binding_not_row_order(self):
        self.assertEqual(self.catalog.lookup("Zapdos", "types").value, ("Electric", "Flying"))
        self.assertEqual(self.catalog.lookup("Zapdos", "types", form="Galarian").value,
                         ("Fighting", "Flying"))
        with self.assertRaisesRegex(ValueError, "unknown_form"):
            self.catalog.lookup("Zapdos", "types", form="Alolan")
        self.assertIsNone(self.catalog.lookup("Zapdos", "egg_groups", form="Galarian"))

    def test_egg_group_qualifiers(self):
        self.assertEqual(self.catalog.lookup("Geodude", "egg_groups").value, ("Mineral",))
        self.assertEqual(self.catalog.lookup("Golbat", "egg_groups").value, ("Flying",))
        self.assertEqual(self.catalog.lookup("Pikachu", "egg_groups").value, ("Field", "Fairy"))
        self.assertEqual(self.catalog.lookup("Pikachu", "egg_groups", form="cap").value,
                         ("No Eggs Discovered",))
        self.assertIsNone(self.catalog.lookup("Ralts", "egg_groups"))
        self.assertIsNone(self.catalog.lookup("Ralts", "egg_groups", game_generation=7))
        self.assertEqual(self.catalog.lookup("Ralts", "egg_groups", game_generation=8).value,
                         ("Human-Like", "Amorphous"))
        with self.assertRaisesRegex(ValueError, "invalid_game_generation"):
            self.catalog.lookup("Ralts", "egg_groups", game_generation=True)

    def test_provenance_matches_source(self):
        by_id = {r["doc_id"]: r for r in self.rows}
        for species in self.catalog.records():
            for fact in species.facts:
                src = fact.source
                original = by_id[src.doc_id]
                self.assertEqual(src.revid, original["revid"])
                self.assertEqual(src.snapshot, "fixture")
                if src.infobox_row is not None:
                    self.assertEqual(src.quote, json.loads(original["infobox_json"])["0"][src.infobox_row])
                else:
                    self.assertEqual(src.quote, original["text"][src.char_start:src.char_end])

    def test_missing_conflicting_and_ambiguous_values(self):
        fixture = row("Example", 1, ["Fire | Unknown", "Water | Unknown",
                      "1 ft | 0.3 m", "2 ft | 0.6 m", "0 lbs | 0 kg"],
                      "Example is a Fire-type Pokemon.\nExample is a Water-type Pokemon.")
        c = StructuredCatalog.from_rows([fixture], "fixture")
        for field in ("types", "height_m", "weight_kg", "egg_groups"):
            self.assertIsNone(c.lookup("Example", field))
        with self.assertRaisesRegex(ValueError, "ambiguous_entity"):
            StructuredCatalog.from_rows([fixture, {**fixture, "doc_id": "other"}],
                                        "fixture").resolve("Example")
        with self.assertRaisesRegex(ValueError, "Duplicate doc_id"):
            StructuredCatalog.from_rows([fixture, fixture], "fixture")

    def test_type_requires_matching_infobox_and_lead(self):
        fixture = row("Example", 1, ["Fire | Unknown"], "Example is a Water-type Pokemon.")
        self.assertFalse(any(f.field == "types" for f in extract_species(fixture, "fixture").facts))
        fixture = row("Example", 1, ["Fire | Unknown"], "- Redirect note.\nExample is a Fire-type Pokemon.")
        self.assertEqual(StructuredCatalog.from_rows([fixture], "fixture").lookup("Example", "types").value,
                         ("Fire",))

    def test_dimensions_and_historical_scope(self):
        self.assertEqual(self.catalog.lookup("Geodude", "height_m").value, 0.4)
        self.assertIsNone(self.catalog.lookup("Geodude", "types", game_generation=1))
        self.assertEqual(self.catalog.lookup("Pikachu", "generation", game_generation=3).value, 1)


if __name__ == "__main__":
    unittest.main()
