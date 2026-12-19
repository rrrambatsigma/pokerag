import unittest
from pokerag.tools.base import ToolError
from pokerag.tools.domain import pokemon_lookup, compare_attribute
from pokerag.tools.structured_catalog import StructuredCatalog
from test_structured_catalog import row


class DomainToolsTests(unittest.TestCase):
    def setUp(self):
        self.c = StructuredCatalog.from_rows([
            row("Geodude", 74, ["Rock | Ground", "Egg Group Mineral"], "Geodude is a dual-type Rock / Ground Pokemon."),
            row("Golbat", 42, ["Poison | Flying", "Egg Group Flying"], "Golbat is a dual-type Poison / Flying Pokemon."),
            row("Onix", 95, ["Rock | Ground", "Egg Group Mineral"], "Onix is a dual-type Rock / Ground Pokemon."),
            row("Pikachu", 25, ["Electric | Unknown", "Egg Groups Field and Fairy or No Eggs Discovered Cosplay / Cap"], "Pikachu is an Electric-type Pokemon."),
            row("Pichu", 172, ["Electric | Unknown", "Egg Group No Eggs Discovered"], "Pichu is an Electric-type Pokemon."),
            row("Zapdos", 145, ["Electric | Flying", "Fighting | Flying"], "Zapdos is a dual-type Electric / Flying Pokemon.\nIn Galar, Zapdos has a dual-type Fighting / Flying regional form, Galarian Zapdos."),
            row("Ralts", 280, ["Psychic | Fairy", "Egg Groups Human-Like Gen VIII+ and Amorphous"], "Ralts is a dual-type Psychic / Fairy Pokemon."),
        ], "fixture")

    def compare(self, names, field, op, value=None, **kwargs):
        return compare_attribute(self.c, entities=[{"entity": n} if isinstance(n, str) else n for n in names],
                                 attribute=field, operator=op, value=value, **kwargs)

    def test_lookup(self):
        p = pokemon_lookup(self.c, entity="Pikachu", fields=["generation", "egg_groups"])
        self.assertEqual(p["facts"]["generation"]["value"], 1)
        self.assertEqual(p["facts"]["egg_groups"]["value"], ["Field", "Fairy"])
        self.assertEqual(p["facts"]["generation"]["source"]["doc_id"], p["doc_id"])
        self.assertEqual(p["status"], "known")

    def test_form_not_species_generation(self):
        p = pokemon_lookup(self.c, entity="Zapdos", form="Galarian", fields=["types", "generation"])
        self.assertEqual(p["facts"]["types"]["value"], ["Fighting", "Flying"])
        self.assertIsNone(p["facts"]["generation"]["value"])
        self.assertEqual(p["status"], "partial")

    def test_membership(self):
        self.assertFalse(self.compare(["Geodude", "Golbat"], "egg_groups", "all_contains", "mineral")["result"])
        self.assertTrue(self.compare(["Geodude", "Onix"], "egg_groups", "all_contains", "Mineral")["result"])

    def test_shared_and_equality(self):
        self.assertEqual(self.compare(["Geodude", "Onix"], "types", "shared")["shared_values"], ["Ground", "Rock"])
        self.assertTrue(self.compare(["Pikachu", "Pichu"], "types", "equal")["result"])
        self.assertFalse(self.compare(["Pikachu", "Pichu"], "generation", "equal")["result"])

    def test_numeric(self):
        self.assertTrue(self.compare(["Pichu", "Pikachu"], "generation", "gt")["result"])
        self.assertFalse(self.compare(["Pichu"], "generation", "equal", 1)["result"])
        self.assertTrue(self.compare(["Pichu"], "generation", "equal", 2)["result"])

    def test_unknown_not_false(self):
        self.assertIsNone(self.compare(["Ralts", "Geodude"], "egg_groups", "all_contains", "Mineral")["result"])
        self.assertFalse(self.compare(["Ralts", "Golbat"], "egg_groups", "all_contains", "Mineral")["result"])
        self.assertTrue(self.compare(["Ralts"], "egg_groups", "all_contains", "Human-Like", game_generation=8)["result"])

    def test_invalid_requests(self):
        for kwargs in ({"entity": "Pika", "fields": ["dex"]},
                       {"entity": "Zapdos", "fields": ["types"], "form": "Alolan"},
                       {"entity": "Pikachu", "fields": ["weight_kg"]},
                       {"entity": "Pikachu", "fields": ["dex", "dex"]}):
            with self.assertRaises(ToolError):
                pokemon_lookup(self.c, **kwargs)
        for args in ((["Pichu"], "generation", "equal", True),
                     (["Pichu", "Pichu"], "types", "shared", None),
                     (["Pichu"], "types", "gt", "Electric"),
                     (["Pichu"], "types", "all_contains", "invalid"),
                     (["Pichu"], "generation", "eval", 1)):
            with self.assertRaises(ToolError):
                self.compare(*args)


if __name__ == "__main__":
    unittest.main()
