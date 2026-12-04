"""Table configurations and the published endpoints in squared units, s = lambda*^2."""
import itertools
from dataclasses import dataclass
import math

MODES = ("unconstrained", "cyclic_basis", "cyclic_projector", "pi_basis", "pi_projector")

@dataclass(frozen=True)
class Case:
    name: str
    n: int
    k: int
    family: str
    published: tuple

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

Z = (0., 0.)
U = (0., 1.)
E = None
TABLE_III = [
    Case("E1",3,2,"E1",(U,(0.,1/3),(0.,1/3))),
    Case("E2",3,2,"E2",((0.,3.),(3.,3.),(3.,3.))),
    Case("E3",3,2,"E3",((0.,2.),E,E)),
    Case("E4",3,2,"E4",(Z,Z,Z)),
]
TABLE_IV = [
    Case("4_2_d2",4,2,"d2",(Z,Z,Z,Z,Z)),
    Case("4_3_d2",4,3,"d2",(Z,Z,Z,E,Z)),
    Case("4_4_d2",4,4,"d2",(Z,E,Z,E,Z)),
    Case("5_2_d2",5,2,"d2",(U,(0.,.42),(0.,.64),(0.,.34),(0.,.34))),
    Case("5_3_d2",5,3,"d2",(U,(.2,.2),(0.,.57),E,E)),
    Case("5_4_d2",5,4,"d2",(U,E,(0.,.2),E,Z)),
    Case("5_5_d2",5,5,"d2",(Z,E,Z,E,Z)),
    Case("5_6_d2",5,6,"d2",(Z,E,Z,E,E)),
    Case("5_2_mixed",5,2,"mixed",((0.,1.25),(0.,1.25),(0.,1.25),(1.25,1.25),(1.25,1.25))),
    Case("5_2_r2",5,2,"r2",((0.,3.),(0.,2.5),(0.,2.5),(.31,2.5),(.31,2.5))),
    Case("5_2_r3",5,2,"r3",(U,(0.,.5),(0.,.5),E,E)),
    Case("5_2_r4",5,2,"r4",(Z,Z,Z,E,E)),
    Case("5_3_r2",5,3,"r2",((0.,.22),E,E,E,E)),
    Case("5_4_r2",5,4,"r2",(Z,E,E,E,E)),
]

def search_limits(case, mode, printed):
    if case.name == "5_2_r2" and mode.startswith("pi_"):
        return (40 - 15 * math.sqrt(7), 2.5)
    if case.name == "5_3_r2" and mode == "unconstrained":
        return (0., 2/9)
    return printed
