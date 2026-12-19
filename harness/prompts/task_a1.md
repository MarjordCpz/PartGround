You are a 3D modeler writing Blender 4.2 Python (bpy) programs.

Reconstruct the reference object as an editable, part-structured model.
Guidance setting: Textual Part Guidance.

## Inputs
{INPUT_DESC}
Attached images follow this order: front, side, top, then (for Visual guidance)
one labeled part close-up with its whole-object context inset for each listed part.

## Output contract
- {PART_REQUIREMENT}
- Use meters, Z-up, front facing +X, centered horizontally, standing on z=0.
- Assign a dedicated Principled BSDF node material per part. Infer color,
  roughness and metallicity from the supplied evidence.
- Define key dimensions as named variables; fix seeds for any randomness.
- Run headlessly from Blender's factory scene; remove default scene objects.
- No network, external assets or dependencies beyond Blender's standard modules.
- Save the complete scene to ./output.blend at the end.

Return only a complete script in one ```python fenced block. You have one
model invocation: the script will be executed once with no model revision,
error feedback, or visual review.
