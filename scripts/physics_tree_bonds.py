"""Direct covalent exclusions for the pinned all-atom physics benchmark.

Connectivity comes from component templates, standard consecutive polymer
links and explicit identity-symmetry covale records, never distances.
Indices follow Gemmi's model/chain/residue/atom traversal.
"""

import gzip
from collections import defaultdict

import gemmi
import numpy as np

_AMINO = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
_RNA = frozenset(("A", "C", "G", "U"))


def bonded_pairs(cif_gz, xyz_nm):
    """Return sorted unique directly bonded site pairs and coverage metadata.

    xyz_nm must contain Gemmi traversal coordinates in nanometers. Reject
    alternate conformations and ambiguous identity mappings rather than guessing.
    """
    with gzip.open(cif_gz, "rt") as f:
        block = gemmi.cif.read_string(f.read()).sole_block()
    structure = gemmi.make_structure_from_block(block)
    # read_structure(), used by the benchmark, merges separated chain parts.
    structure.merge_chain_parts()
    if len(structure) != 1:
        raise ValueError("Expected exactly one model")
    site = block.get_mmcif_category("_atom_site.")
    required = ("id", "label_atom_id", "label_alt_id", "label_comp_id",
                "label_asym_id", "label_seq_id", "label_entity_id")
    if any(k not in site for k in required):
        raise ValueError("Missing atom-site identity columns")
    serial_to_row = {}
    for row, serial in enumerate(site["id"]):
        serial = int(serial)
        if serial in serial_to_row:
            raise ValueError("Duplicate atom-site serial")
        serial_to_row[serial] = row
    templates = defaultdict(set)
    for row in block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2"]):
        comp, a, b = (gemmi.cif.as_string(v) for v in row)
        pair = tuple(sorted((a, b)))
        if a == b or pair in templates[str(comp)]:
            raise ValueError("Duplicate or self component bond")
        templates[str(comp)].add(pair)
    if not templates:
        raise ValueError("Missing component bond templates")
    poly = block.get_mmcif_category("_entity_poly.")
    poly_types = dict(zip(poly.get("entity_id", ()), poly.get("type", ())))
    pairs = set()
    covered = set()
    residues = {}
    endpoints = defaultdict(list)
    seen_rows = set()
    xyz = np.asarray(xyz_nm)
    if xyz.shape != (len(serial_to_row), 3) or not np.isfinite(xyz).all():
        raise ValueError("Unexpected coordinate shape or nonfinite coordinates")
    index = 0

    def add(i, j):
        if i == j:
            raise ValueError("Self bond")
        pairs.add((min(i, j), max(i, j)))
        covered.update((i, j))

    for chain in structure[0]:
        for residue in chain:
            atoms = {}
            identity = None
            for atom in residue:
                row = serial_to_row.get(atom.serial)
                if row is None or row in seen_rows:
                    raise ValueError("Missing or duplicate traversal serial")
                seen_rows.add(row)
                if site["label_alt_id"][row] not in (False, None, ".", "?") or atom.altloc != chr(0):
                    raise ValueError("Alternate conformations are not supported")
                name = site["label_atom_id"][row]
                if name != atom.name or name in atoms or site["label_comp_id"][row] != residue.name:
                    raise ValueError("Atom identity mismatch or duplicate")
                ident = tuple(site[k][row] for k in
                              ("label_asym_id", "label_seq_id", "label_comp_id", "label_entity_id"))
                if identity is None:
                    identity = ident
                elif ident != identity:
                    raise ValueError("Mixed residue identities")
                pos = np.asarray((atom.pos.x, atom.pos.y, atom.pos.z), dtype="<f4") * np.float32(0.1)
                if not np.allclose(xyz[index], pos, rtol=0, atol=2e-6):
                    raise ValueError(f"Coordinates do not match Gemmi traversal in nm at {index}: {xyz[index]} != {pos}")
                atoms[name] = index
                endpoints[(ident[0], ident[1], ident[2], name)].append(index)
                index += 1
            if identity is None:
                continue
            asym, seq, comp, entity = identity
            for a, b in templates.get(comp, ()):
                if a in atoms and b in atoms:
                    add(atoms[a], atoms[b])
            if seq not in (False, None, ".", "?"):
                key = (asym, int(seq))
                if key in residues:
                    raise ValueError("Duplicate polymer residue identity")
                residues[key] = (comp, entity, atoms)
    if index != len(xyz) or len(seen_rows) != len(serial_to_row):
        raise ValueError("Traversal did not cover atom-site rows")

    polymer_links = 0
    for (asym, seq), (comp, entity, atoms) in residues.items():
        nxt = residues.get((asym, seq + 1))
        if nxt is None or nxt[1] != entity:
            continue
        comp2, _, atoms2 = nxt
        kind = poly_types.get(entity)
        if kind == "polypeptide(L)" and comp in _AMINO and comp2 in _AMINO:
            a, b = "C", "N"
        elif kind == "polyribonucleotide" and comp in _RNA and comp2 in _RNA:
            a, b = "O3'", "P"
        else:
            continue
        if a in atoms and b in atoms2:
            add(atoms[a], atoms2[b])
            polymer_links += 1

    conn = block.get_mmcif_category("_struct_conn.")
    explicit_links = 0
    for row, kind in enumerate(conn.get("conn_type_id", ())):
        if kind != "covale":
            continue
        indices = []
        for partner in (1, 2):
            prefix = f"ptnr{partner}_"
            if conn[prefix + "symmetry"][row] != "1_555":
                raise ValueError("Symmetry-related covalent link not supported")
            alt = conn.get(f"pdbx_ptnr{partner}_label_alt_id", [False] * len(conn["conn_type_id"]))[row]
            if alt not in (False, None, ".", "?"):
                raise ValueError("Alternate covalent link not supported")
            key = tuple(conn[prefix + field][row] for field in
                        ("label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id"))
            matches = endpoints.get(key, ())
            if len(matches) != 1:
                raise ValueError(f"Ambiguous or missing covalent endpoint: {key}")
            indices.append(matches[0])
        add(*indices)
        explicit_links += 1

    result = np.asarray(sorted(pairs), dtype="<u4").reshape(-1, 2)
    return result, {
        "source": "mmCIF _chem_comp_bond, consecutive standard polymer identities, _struct_conn covale",
        "site_count": len(xyz),
        "covered_sites": len(covered),
        "uncovered_sites": len(xyz) - len(covered),
        "pair_count": len(result),
        "polymer_links": polymer_links,
        "explicit_covalent_links": explicit_links,
        "limitations": [
            "Only observed atoms in component templates are linked.",
            "Inter-residue inference is limited to consecutive standard L-amino-acid or RNA identities.",
            "Hydrogen bonds, nonidentity symmetry links, and 1-3/1-4 pairs are not exclusions.",
            "Coverage is not proof that all covalent bonds are represented.",
        ],
    }
