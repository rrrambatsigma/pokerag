import unittest
from test_structured_catalog import row
from pokerag.tools.structured_catalog import StructuredCatalog
from pokerag.tools.evolution import EvolutionCatalog
from pokerag.tools.base import ToolError


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        leads = {
            "Bulbasaur": (1, "It evolves into Ivysaur starting at level 16, which evolves into Venusaur starting at level 32."),
            "Ivysaur": (2, "It evolves from Bulbasaur starting at level 16 and evolves into Venusaur starting at level 32."),
            "Venusaur": (3, ""),
            "Onix": (95, "It evolves into Steelix when traded while holding a Metal Coat."),
            "Steelix": (208, ""),
            "Cyndaquil": (155, "It evolves into Quilava starting at level 14.\nIn Hisui, it evolves into Quilava starting at level 17."),
            "Quilava": (156, ""),
            "Wurmple": (265, "It evolves into either Silcoon or Cascoon starting at level 7 depending on its personality value."),
            "Silcoon": (266, ""),
            "Cascoon": (268, ""),
            "Pikachu": (25, "It evolves into Raichu when exposed to a Thunder Stone.\nIn Alola, Pikachu evolves into Alolan Raichu when exposed to a Thunder Stone."),
            "Raichu": (26, ""),
            "Ditto": (132, "It is not known to evolve into or from any other Pokemon."),
        }
        self.rows = [row(name, dex, [], lead) for name, (dex, lead) in leads.items()]
        self.c = EvolutionCatalog.from_rows(StructuredCatalog.from_rows(self.rows, "fixture"), self.rows)

    def test_direction_and_dedup(self):
        result = self.c.lookup(entity="Ivysaur", direction="incoming")
        self.assertEqual(len(result["relations"]), 1)
        self.assertEqual(result["relations"][0]["from_entity"], "Bulbasaur")
        self.assertEqual(result["relations"][0]["level"], 16)
        self.assertEqual(self.c.lookup(entity="Ivysaur")["relations"][0]["to_entity"], "Venusaur")

    def test_regional_scope(self):
        self.assertEqual(self.c.lookup(entity="Cyndaquil")["relations"][0]["level"], 14)
        self.assertEqual(self.c.lookup(entity="Cyndaquil", region="Hisui")["relations"][0]["level"], 17)
        self.assertEqual(self.c.lookup(entity="Pikachu", region="Alola")["relations"][0]["to_entity"], "Alolan Raichu")

    def test_item_and_unknown(self):
        self.assertEqual(self.c.lookup(entity="Onix")["relations"][0]["condition"], "when traded while holding a Metal Coat")
        for name in ("Wurmple", "Ditto"):
            result = self.c.lookup(entity=name)
            self.assertEqual(result["status"], "unknown")
            self.assertFalse(result["exhaustive"])

    def test_provenance(self):
        by_id = {r["doc_id"]: r for r in self.rows}
        for edge in self.c.edges:
            s = edge.source
            self.assertEqual(s.quote, by_id[s.doc_id]["text"][s.char_start:s.char_end])

    def test_validation(self):
        for kwargs in ({"entity": "Pika"}, {"entity": "Onix", "direction": "both"}, {"entity": "Onix", "region": "Unknown"}):
            with self.assertRaises(ToolError):
                self.c.lookup(**kwargs)


if __name__ == "__main__":
    unittest.main()
