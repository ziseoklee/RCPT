from unittest.mock import Mock

import torch
from rdkit import Chem

import postprocessing.molecule_builder as molecule_builder
from postprocessing.molecule_builder import MoleculeBuilder


def test_build_batch_records_reconstruction_exception_as_invalid(monkeypatch):
    good_molecule = Chem.Mol()
    build = Mock(side_effect=[AttributeError("Open Babel returned None"), good_molecule])
    process = Mock(return_value=None)
    monkeypatch.setattr(molecule_builder, "build_molecule", build)
    monkeypatch.setattr(molecule_builder, "process_molecule", process)

    # Three coordinate channels and two atom-type logits.
    particles = torch.zeros((2, 1, 5))
    particles[..., 3] = 1.0
    result = MoleculeBuilder.build_batch(particles, dataset_info={})

    assert result == [None, None]
    assert len(result) == particles.shape[0]
    assert build.call_count == 2
    process.assert_called_once()


def test_build_batch_preserves_successful_molecule(monkeypatch):
    good_molecule = Chem.Mol()
    monkeypatch.setattr(
        molecule_builder,
        "build_molecule",
        Mock(return_value=good_molecule),
    )
    monkeypatch.setattr(
        molecule_builder,
        "process_molecule",
        Mock(return_value=good_molecule),
    )

    particles = torch.zeros((1, 1, 5))
    particles[..., 3] = 1.0
    result = MoleculeBuilder.build_batch(particles, dataset_info={})

    assert result == [good_molecule]
