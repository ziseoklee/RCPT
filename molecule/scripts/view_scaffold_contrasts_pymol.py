"""Load the preselected RCPT scaffold contrast examples into PyMOL.

Run from PyMOL with::

    pymol -q results/scaffold_primary_qualitative_contrast_260829/view_scaffold_contrasts_pymol.py

The script creates one scene per pocket and method.  The supplied scaffold is
shown in yellow; generated atoms matching its coordinates are highlighted.
"""

from pathlib import Path

from pymol import cmd


BUNDLE = Path(__file__).resolve().parent
METHOD_COLORS = {
    "anchor": "cyan",
    "vcg12": "magenta",
    "rcpt_loo12": "green",
}


def load_bundle() -> None:
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("cartoon_transparency", 0.25)
    cmd.set("surface_transparency", 0.70)
    cmd.set("stick_radius", 0.18)

    for task_dir in sorted(BUNDLE.glob("task_*")):
        task = task_dir.name
        protein = f"{task}_pocket"
        scaffold = f"{task}_scaffold"
        cmd.load(str(task_dir / "pocket.pdb"), protein)
        cmd.load(str(task_dir / "scaffold.sdf"), scaffold)
        cmd.hide("everything", protein)
        cmd.show("cartoon", protein)
        cmd.show("surface", protein)
        cmd.color("gray80", protein)
        cmd.show("sticks", scaffold)
        cmd.color("yellow", scaffold)

        ligand_objects = []
        for method, color in METHOD_COLORS.items():
            obj = f"{task}_{method}"
            ligand_objects.append(obj)
            cmd.load(str(task_dir / f"{method}.sdf"), obj)
            cmd.show("sticks", obj)
            cmd.color(color, obj)
            match = f"{obj}_scaffold_atoms"
            cmd.select(match, f"{obj} within 0.55 of {scaffold}")
            cmd.color("yellow", match)

        cmd.group(task, " ".join([protein, scaffold, *ligand_objects]))
        cmd.zoom(f"{protein} within 9 of ({' or '.join(ligand_objects)})", 3)
        for method in METHOD_COLORS:
            obj = f"{task}_{method}"
            for other in ligand_objects:
                cmd.disable(other)
            cmd.enable(obj)
            cmd.enable(protein)
            cmd.enable(scaffold)
            cmd.scene(f"{task}_{method}", "store")

        for obj in ligand_objects:
            cmd.enable(obj)
        cmd.scene(f"{task}_overlay", "store")

    cmd.save(str(BUNDLE / "scaffold_contrast_session.pse"))


load_bundle()
