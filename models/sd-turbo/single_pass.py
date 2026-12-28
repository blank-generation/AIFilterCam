"""Makes a copy of the SD-Turbo denoiser that does half the work per pass.

The Core ML plugin always sends the denoiser a pair of inputs, one without the
prompt and one with it, for classifier-free guidance. SD-Turbo doesn't use
guidance, so the first half is wasted. This edits the compiled model's program
text to take only the half with the prompt, run it, and return the result for
both. The weights are unchanged and shared with the original through a link.

setup_coreml.sh runs this. Usage: single_pass.py <Unet.mlmodelc> <new Unet.mlmodelc>
"""
import os
import re
import shutil
import sys
from pathlib import Path

INPUTS = {
    "encoder_hidden_states": "2, 1024, 1, 77",
    "sample": "2, 4, 48, 80",
    "timestep": "2",
}
OUTPUT = "noise_pred"


def constant(kind, name, value):
    return (f'            tensor<{kind}> {name} = const()[name = tensor<string, []>("{name}"), '
            f'val = tensor<{kind}>({value})];')


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"Unexpected model program: found {text.count(old)} of {old[:80]!r}")
    return text.replace(old, new)


def convert(program):
    start = program.index("func main<ios16>(")
    body_start = program.index("{\n", start) + 2
    body_end = program.index(f"        }} -> ({OUTPUT});")
    header, body, footer = program[:body_start], program[body_start:body_end], program[body_end:]
    for name, shape in INPUTS.items():
        if f"tensor<fp16, [{shape}]> {name}" not in header:
            raise SystemExit(f"Unexpected model input: {name}")

    # Shapes given to reshape, and the ends of slices, name the batch size too.
    shapes = set(re.findall(r"reshape\(shape = (\w+)", body))
    shapes |= set(re.findall(r"slice_by_index\(begin = \w+, end = (\w+)", body))
    changed = 0
    for name in shapes:
        pattern = rf"(> {name} = const\(\)\[.*?val = tensor<int32, \[\d+\]>\(\[)2, "
        body, count = re.subn(pattern, r"\g<1>1, ", body)
        changed += count
    if changed != len(shapes):
        raise SystemExit(f"Changed {changed} of {len(shapes)} shapes")
    body = re.sub(r"(tensor<fp(?:16|32), \[)2, ", r"\g<1>1, ", body)

    prologue = []
    for name, shape in INPUTS.items():
        body, count = re.subn(rf"(?<== ){name}(?=[,)])", f"prompt_{name}", body)
        if count == 0:
            raise SystemExit(f"Unused model input: {name}")
        dimensions = shape.split(", ")
        rank = len(dimensions)
        begin = ", ".join(["1"] + ["0"] * (rank - 1))
        single = ", ".join(["1"] + dimensions[1:])
        prologue += [
            constant(f"int32, [{rank}]", f"{name}_begin", f"[{begin}]"),
            constant(f"int32, [{rank}]", f"{name}_end", f"[{shape}]"),
            f"            tensor<fp16, [{single}]> prompt_{name} = slice_by_index(begin = {name}_begin, "
            f"end = {name}_end, x = {name})[name = tensor<string, []>(\"prompt_{name}\")];",
        ]

    body = replace_once(body, f"> {OUTPUT} = ", "> prompt_noise = ")
    epilogue = [
        constant("int32, []", "pair_axis", "0"),
        constant("bool, []", "pair_interleave", "false"),
        f"            tensor<fp32, [{INPUTS['sample']}]> {OUTPUT} = concat(axis = pair_axis, "
        f"interleave = pair_interleave, values = (prompt_noise, prompt_noise))"
        f"[name = tensor<string, []>(\"{OUTPUT}_pair\")];",
    ]
    return header + "\n".join(prologue) + "\n" + body + "\n".join(epilogue) + "\n" + footer


def main():
    source, target = (Path(argument) for argument in sys.argv[1:])
    program = convert((source / "model.mil").read_text())
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("weights", "model.mil"))
    (target / "model.mil").write_text(program)
    (target / "weights").mkdir()
    weights = Path(os.path.relpath(source / "weights" / "weight.bin", target / "weights"))
    (target / "weights" / "weight.bin").symlink_to(weights)


if __name__ == "__main__":
    main()
