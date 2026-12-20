"""
Research tools, part 4a: A SMALL, TESTED UNIT PARSER for measured data -- Streamlit-free. The app's older parser (modules/units_checker.py) is built for dimensional CHECKING of equations and does not know the prefixed and everyday units that appear in instrument files (ms, kPa, MHz, mV, µA, eV, bar, atm, kWh, °C). This one knows them, converts to SI, and carries the dimension as an exponent vector over the same seven SI base
dimensions that modules/dimensional_analysis.py uses, so the two can be compared (the tests do: for every unit both parsers know, the dimension vectors must agree and the SI factors must too).
GRAMMAR: factors joined by '*', '·', a space (multiplication) or '/' (division of the NEXT factor only, so 'kg/m*s' is (kg/m)·s, the mathematical convention; use parentheses -- 'kg/(m*s)' -- for a product in the denominator); a factor is a unit with an optional exponent ('^2', '**2', '^-1', '²', '⁻¹'); parentheses group. A unit is a name from the table or an SI PREFIX followed by one (ms, kPa, µA, GHz); an exact table match
wins over a prefix reading, so 'min' is minutes and not milli-inches, 'cd' candela. Temperatures °C and °F have an OFFSET and are accepted only on their own (not in a product such as °C/m, where the offset is meaningless -- use K); a temperature DIFFERENCE is written 'delta_degC' (= K).
Nothing is guessed: an unknown token is an error that names it.
"""
import math
import re
from dataclasses import dataclass

DIMS = ("length", "mass", "time", "current", "temperature", "amount", "luminous")


class UnitError(ValueError):
    """A unit string that cannot be read; the message names the problem token."""


def _v(**kw: int) -> tuple[int, ...]:
    return tuple(kw.get(n, 0) for n in DIMS)


def _mul(a: tuple[float, ...], b: tuple[float, ...], sign: int = 1) -> tuple[float, ...]:
    return tuple(x + sign * y for x, y in zip(a, b))


# name -> (SI factor, dimension vector). The SI base of mass is the KILOGRAM, so 'g' has factor 1e-3.
_BASE: dict[str, tuple[float, tuple[int, ...]]] = {
    "m": (1.0, _v(length=1)), "g": (1e-3, _v(mass=1)), "s": (1.0, _v(time=1)), "A": (1.0, _v(current=1)), "K": (1.0, _v(temperature=1)), "mol": (1.0, _v(amount=1)), "cd": (1.0, _v(luminous=1)),
    "rad": (1.0, _v()), "sr": (1.0, _v()), "Hz": (1.0, _v(time=-1)), "N": (1.0, _v(length=1, mass=1, time=-2)), "Pa": (1.0, _v(length=-1, mass=1, time=-2)), "J": (1.0, _v(length=2, mass=1, time=-2)),
    "W": (1.0, _v(length=2, mass=1, time=-3)), "C": (1.0, _v(current=1, time=1)), "V": (1.0, _v(length=2, mass=1, time=-3, current=-1)), "F": (1.0, _v(length=-2, mass=-1, time=4, current=2)),
    "ohm": (1.0, _v(length=2, mass=1, time=-3, current=-2)), "S": (1.0, _v(length=-2, mass=-1, time=3, current=2)), "Wb": (1.0, _v(length=2, mass=1, time=-2, current=-1)),
    "T": (1.0, _v(mass=1, time=-2, current=-1)), "H": (1.0, _v(length=2, mass=1, time=-2, current=-2)), "lm": (1.0, _v(luminous=1)), "lx": (1.0, _v(length=-2, luminous=1)),
    "Bq": (1.0, _v(time=-1)), "Gy": (1.0, _v(length=2, time=-2)), "kat": (1.0, _v(amount=1, time=-1)),
}
_EXACT: dict[str, tuple[float, tuple[int, ...]]] = {
    "min": (60.0, _v(time=1)), "h": (3600.0, _v(time=1)), "hr": (3600.0, _v(time=1)), "day": (86400.0, _v(time=1)), "d": (86400.0, _v(time=1)), "yr": (365.25 * 86400.0, _v(time=1)), "year": (365.25 * 86400.0, _v(time=1)),
    "L": (1e-3, _v(length=3)), "l": (1e-3, _v(length=3)), "bar": (1e5, _v(length=-1, mass=1, time=-2)), "atm": (101325.0, _v(length=-1, mass=1, time=-2)), "mmHg": (133.322387415, _v(length=-1, mass=1, time=-2)), "torr": (101325.0 / 760, _v(length=-1, mass=1, time=-2)),
    "psi": (6894.757293168, _v(length=-1, mass=1, time=-2)), "eV": (1.602176634e-19, _v(length=2, mass=1, time=-2)), "cal": (4.184, _v(length=2, mass=1, time=-2)), "kcal": (4184.0, _v(length=2, mass=1, time=-2)),
    "Wh": (3600.0, _v(length=2, mass=1, time=-2)), "in": (0.0254, _v(length=1)), "inch": (0.0254, _v(length=1)), "ft": (0.3048, _v(length=1)), "feet": (0.3048, _v(length=1)), "mi": (1609.344, _v(length=1)),
    "yd": (0.9144, _v(length=1)), "lb": (0.45359237, _v(mass=1)), "lbs": (0.45359237, _v(mass=1)), "oz": (0.028349523125, _v(mass=1)), "mph": (0.44704, _v(length=1, time=-1)), "kn": (1852.0 / 3600.0, _v(length=1, time=-1)),
    "deg": (math.pi / 180.0, _v()), "arcmin": (math.pi / 10800.0, _v()), "arcsec": (math.pi / 648000.0, _v()), "percent": (0.01, _v()), "%": (0.01, _v()), "ppm": (1e-6, _v()), "ppb": (1e-9, _v()),
    "angstrom": (1e-10, _v(length=1)), "Å": (1e-10, _v(length=1)), "u": (1.66053906660e-27, _v(mass=1)), "Da": (1.66053906660e-27, _v(mass=1)), "gauss": (1e-4, _v(mass=1, time=-2, current=-1)), "G": (1e-4, _v(mass=1, time=-2, current=-1)),
    "dyn": (1e-5, _v(length=1, mass=1, time=-2)), "erg": (1e-7, _v(length=2, mass=1, time=-2)), "hp": (745.69987158227, _v(length=2, mass=1, time=-3)), "rpm": (2 * math.pi / 60.0, _v(time=-1)),
    "one": (1.0, _v()), "1": (1.0, _v()), "dimensionless": (1.0, _v()), "unitless": (1.0, _v()), "-": (1.0, _v()),
}
_ALIASES = {"Ω": "ohm", "kΩ": "kohm", "µ": "u", "Ohm": "ohm", "sec": "s", "second": "s", "seconds": "s", "meter": "m", "metre": "m", "meters": "m", "gram": "g", "grams": "g", "kilogram": "kg", "volt": "V", "amp": "A", "ampere": "A", "newton": "N", "joule": "J", "watt": "W",
            "pascal": "Pa", "hertz": "Hz", "kelvin": "K", "mole": "mol", "liter": "L", "litre": "L", "hour": "h", "minute": "min", "days": "day", "hours": "h", "minutes": "min", "radian": "rad", "degree": "deg", "degrees": "deg"}
_PREFIX = {"Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2, "da": 1e1, "d": 1e-1, "c": 1e-2, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18, "z": 1e-21, "y": 1e-24}
_SUPER = str.maketrans({"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁻": "-", "·": "*"})
_TEMPS = {"degC": (1.0, 273.15), "°C": (1.0, 273.15), "celsius": (1.0, 273.15), "degF": (5.0 / 9.0, 459.67 * 5.0 / 9.0), "°F": (5.0 / 9.0, 459.67 * 5.0 / 9.0), "fahrenheit": (5.0 / 9.0, 459.67 * 5.0 / 9.0), "delta_degC": (1.0, 0.0), "delta_degF": (5.0 / 9.0, 0.0)}


@dataclass(frozen=True)
class Unit:
    text: str
    factor: float                  # SI value = factor × value + offset
    dim: tuple[float, ...]
    offset: float = 0.0

    @property
    def dimensionless(self) -> bool:
        return all(abs(x) < 1e-12 for x in self.dim)

    def dim_text(self) -> str:
        parts = [f"{n}^{e:g}" if e != 1 else n for n, e in zip(DIMS, self.dim) if abs(e) > 1e-12]
        return " · ".join(parts) if parts else "dimensionless"

    def to_si(self, values):                                    # numpy array or float
        return values * self.factor + self.offset

    def from_si(self, values):
        return (values - self.offset) / self.factor


def _atom(name: str) -> tuple[float, tuple[int, ...]]:
    name = _ALIASES.get(name, name)
    if name in _EXACT:
        return _EXACT[name]
    if name in _BASE:
        return _BASE[name]
    if name == "kohm":
        return 1e3, _BASE["ohm"][1]
    for plen in (2, 1):                                         # try the longer prefix first ('da')
        if len(name) > plen and name[:plen] in _PREFIX:
            rest = _ALIASES.get(name[plen:], name[plen:])
            tab = _BASE.get(rest) or _EXACT.get(rest)
            if tab is not None and rest not in ("1", "-", "one", "dimensionless", "unitless", "%", "percent", "ppm", "ppb", "deg", "mph", "rpm"):
                return _PREFIX[name[:plen]] * tab[0], tab[1]
    raise UnitError(f"Unknown unit '{name}'.")


_TOKEN = re.compile(r"\s*(?:(\*\*|\^)|([*/()])|([A-Za-zµμΩ°Å%$]+(?:_[A-Za-z]+)?|\d+(?:\.\d+)?|-))")


def parse_unit(text: str | None) -> Unit:
    """The unit string → SI factor, dimension vector and offset."""
    raw = (text or "").strip()
    if raw == "":
        return Unit("", 1.0, _v())
    s = raw.translate(_SUPER)
    s = re.sub(r"(?<=[A-Za-zµμΩ°Å])(-?\d+)(?![\d.])", r"^\1", s)          # 's-2' / 'm2' → 's^-2' / 'm^2'
    s = s.replace("**", "^")
    if s == "-":
        return Unit(raw, 1.0, _v())
    if s in _TEMPS:
        f, o = _TEMPS[s]
        return Unit(raw, f, _v(temperature=1), o)
    toks: list[str] = []
    pos = 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = re.match(r"([A-Za-zµμΩ°Å%$]+(?:_[A-Za-z]+)?|\d+(?:\.\d+)?|[*/()^-])", s[pos:])
        if not m:
            raise UnitError(f"Cannot read '{s[pos:]}' in unit '{raw}'.")
        toks.append(m.group(1))
        pos += m.end()
    # insert implicit multiplication between adjacent factors (space-separated units)
    spaced: list[str] = []
    for i, t in enumerate(toks):
        if spaced and t not in ("*", "/", ")", "^") and spaced[-1] not in ("*", "/", "(", "^", "-"):
            spaced.append("*")
        spaced.append(t)
    toks = spaced
    idx = 0

    def peek() -> str | None:
        return toks[idx] if idx < len(toks) else None

    def power(base: tuple[float, tuple[float, ...]]) -> tuple[float, tuple[float, ...]]:
        nonlocal idx
        if peek() == "^":
            idx += 1
            sign = 1
            if peek() == "-":
                sign = -1
                idx += 1
            t = peek()
            if t is None or not re.fullmatch(r"\d+(?:\.\d+)?", t):
                raise UnitError(f"An exponent is expected after '^' in '{raw}'.")
            idx += 1
            e = sign * float(t)
            return base[0] ** e, tuple(x * e for x in base[1])
        return base

    def factor() -> tuple[float, tuple[float, ...]]:
        nonlocal idx
        t = peek()
        if t is None:
            raise UnitError(f"The unit '{raw}' ends unexpectedly.")
        if t == "(":
            idx += 1
            val = expr()
            if peek() != ")":
                raise UnitError(f"Missing ')' in '{raw}'.")
            idx += 1
            return power(val)
        if t in ("*", "/", ")", "^", "-"):
            raise UnitError(f"Unexpected '{t}' in '{raw}'.")
        idx += 1
        if re.fullmatch(r"\d+(?:\.\d+)?", t):
            return power((float(t), tuple(float(x) for x in _v())))
        if t in _TEMPS and t not in ("delta_degC", "delta_degF"):
            raise UnitError(f"'{t}' has an offset and cannot be part of a product or quotient: convert to K first (a temperature DIFFERENCE is 'delta_degC').")
        if t in ("delta_degC", "delta_degF"):
            return power((_TEMPS[t][0], tuple(float(x) for x in _v(temperature=1))))
        f, d = _atom(t)
        return power((f, tuple(float(x) for x in d)))

    def expr() -> tuple[float, tuple[float, ...]]:
        nonlocal idx
        f, d = factor()
        while peek() in ("*", "/"):
            op = toks[idx]
            idx += 1
            f2, d2 = factor()
            if op == "*":
                f, d = f * f2, _mul(d, d2)
            else:
                f, d = f / f2, _mul(d, d2, -1)
        return f, d

    f, d = expr()
    if idx != len(toks):
        raise UnitError(f"Cannot read '{' '.join(toks[idx:])}' in unit '{raw}'.")
    return Unit(raw, f, tuple(round(x, 12) for x in d))


def convert(value: float, src: str, dst: str) -> float:
    """value in `src` units expressed in `dst` units; refuses a change of dimension."""
    a, b = parse_unit(src), parse_unit(dst)
    if any(abs(x - y) > 1e-12 for x, y in zip(a.dim, b.dim)):
        raise UnitError(f"Cannot convert {a.dim_text()} to {b.dim_text()}.")
    return float(b.from_si(a.to_si(value)))
