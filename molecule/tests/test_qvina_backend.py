from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

SRC_ROOT = Path(__file__).parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from evaluation.backends.qvina import _openbabel_cli, ligand_mol_to_pdbqt  # noqa: E402


class OpenBabelBackendTest(unittest.TestCase):
    def test_bundled_openbabel_converts_ligand_after_venv_move(self) -> None:
        executable, env = _openbabel_cli()
        self.assertTrue(Path(executable).is_file())
        self.assertIn("BABEL_LIBDIR", env)

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=7), 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "ligand.pdbqt"
            ligand_mol_to_pdbqt(mol, output_path)
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
