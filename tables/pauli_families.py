"""Input Pauli families and symmetry modes for the table searches."""
import itertools

MODES = ("unconstrained", "cyclic_basis", "cyclic_projector", "pi_basis", "pi_projector")


def pauli_words(n, family):
    singles = {"E1":"XZ", "E2":"XY", "E3":"XY", "E4":"XZ"}.get(family, "XYZ")
    words = []
    def add(positions, letters):
        word = ["I"] * n
        for site, letter in zip(positions, letters, strict=True):
            word[site] = letter
        words.append("".join(word))
    for site in range(n):
        for letter in singles:
            add([site], letter)
    pairs = {"E2": ("ZZ",), "E3": ("ZZ",), "E4": ("XX","ZZ","XZ","ZX"),
             "mixed": ("XX","ZZ","XZ","ZX")}.get(family, ())
    for sites in itertools.combinations(range(n), 2):
        for pair in pairs:
            add(sites, pair)
    if family == "E3":
        add(range(3), "ZZZ")
    if family.startswith("r"):
        for weight in range(2, int(family[1:]) + 1):
            for sites in itertools.combinations(range(n), weight):
                add(sites, "Z" * weight)
    if len(set(words)) != len(words):
        raise ValueError("Repeated Pauli coordinate")
    return tuple(words)
