"""Small identity/quoting regression tests for direct bond exclusions."""

import gzip
from pathlib import Path
import sys
import tempfile
import unittest

import gemmi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from physics_tree_bonds import bonded_pairs


CIF = """data_test
loop_
_entity.id
_entity.type
1 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 polyribonucleotide
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
A P "O5'"
A "O5'" "C5'"
A "C5'" "O3'"
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 P P . A A 1 1 ? 0 0 0 1 10 1 A A P 1
ATOM 2 O "O5'" . A A 1 1 ? 1 0 0 1 10 1 A A "O5'" 1
ATOM 3 C "C5'" . A A 1 1 ? 2 0 0 1 10 1 A A "C5'" 1
ATOM 4 O "O3'" . A A 1 1 ? 3 0 0 1 10 1 A A "O3'" 1
ATOM 5 P P . A A 1 2 ? 4 0 0 1 10 2 A A P 1
ATOM 6 O "O5'" . A A 1 2 ? 5 0 0 1 10 2 A A "O5'" 1
"""


class BondTests(unittest.TestCase):
    def test_quoted_templates_and_polymer_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.cif.gz"
            with gzip.open(path, "wt") as f:
                f.write(CIF)
            structure = gemmi.read_structure(str(path))
            xyz = np.array([(a.pos.x, a.pos.y, a.pos.z)
                            for c in structure[0] for r in c for a in r],
                           dtype="<f4") * np.float32(0.1)
            pairs, meta = bonded_pairs(path, xyz)
            np.testing.assert_array_equal(pairs, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
            self.assertEqual(pairs.dtype, np.dtype("<u4"))
            self.assertEqual(meta["polymer_links"], 1)
            self.assertEqual(meta["covered_sites"], 6)
            with self.assertRaisesRegex(ValueError, "Coordinates do not match"):
                bonded_pairs(path, xyz[::-1])

    def test_rejects_alternate_conformation_and_duplicate_bond(self):
        cases = (
            (CIF.replace('ATOM 2 O "O5\'" .', 'ATOM 2 O "O5\'" A'), "Alternate conformations"),
            (CIF.replace('A P "O5\'"', 'A P "O5\'"\nA "O5\'" P'), "Duplicate or self"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.cif.gz"
            for cif, error in cases:
                with self.subTest(error=error):
                    with gzip.open(path, "wt") as f:
                        f.write(cif)
                    with self.assertRaisesRegex(ValueError, error):
                        bonded_pairs(path, np.zeros((6, 3), dtype="<f4"))


if __name__ == "__main__":
    unittest.main()
