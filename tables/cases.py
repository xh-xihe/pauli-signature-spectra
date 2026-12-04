"""Table configurations and the published endpoints in squared units, s = lambda*^2."""
from dataclasses import dataclass
import math

from pauli_families import MODES, pauli_words

@dataclass(frozen=True)
class Case:
    name: str
    n: int
    k: int
    family: str
    published: tuple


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
