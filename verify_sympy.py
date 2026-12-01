"""Hardened symbolic polynomial verifier using SymPy + exact paired .npy consistency check.

Uses a strict non-eval tokenizer (zero sympy.parse_expr/eval) and SymPy Matrix algebra
to prove A * B - scheme(A, B) == 0 identically and U, V, W match .npy entry-by-entry.
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np
from sympy import Matrix, Rational, expand, symbols

MUL_OPS: dict[str, tuple[str, str, str]] = {'gg': ('g', 'g', 'general'), 'ug': ('u', 'g', 'general'), 'sg': ('s', 'g', 'general'), 'kg': ('k', 'g', 'general'), 'wg': ('w', 'g', 'general'), 'uu': ('u', 'u', 'packed_upper'), 'us': ('u', 's', 'general'), 'uk': ('u', 'k', 'general'), 'uw': ('u', 'w', 'general'), 'ul': ('u', 'l', 'general'), 'ss': ('s', 's', 'general'), 'sk': ('s', 'k', 'general'), 'sw': ('s', 'w', 'general'), 'kk': ('k', 'k', 'general'), 'ww': ('w', 'w', 'general')}
T_OPS: dict[str, str] = {'gt': 'g', 'ut': 'u', 'st': 's', 'kt': 'k', 'wt': 'w'}

EXPECTED_FILES: tuple[str, ...] = (
    "sk-555-rank49-rec-0-0-0-z.txt",
    "sw-555-rank62-rec-0-0-0-z.txt",
)

EXPECTED_ALL_FILES: tuple[str, ...] = (
    "sk-555-rank49-rec-0-0-0-z.npy",
    "sk-555-rank49-rec-0-0-0-z.txt",
    "sw-555-rank62-rec-0-0-0-z.npy",
    "sw-555-rank62-rec-0-0-0-z.txt",
)

_FILE_RE = re.compile(r"^([a-z]{2})-(\d)(\d)(\d)-rank(\d+)-rec-(\d+)-(\d+)-(\d+)-([zq])\.txt\Z")
_M_RE = re.compile(r"^m(\d+)\s*=\s*\(([^()]*)\)\s*\(([^()]*)\)\s*\Z")
_C_RE = re.compile(r"^c(\d+)\s*=\s*([^()]+)\s*\Z")
_FIRST_TERM_RE = re.compile(r"\s*([+-]?)\s*(?:(\d+(?:/\d+)?)\s*\*?\s*)?([a-z]+)(\d+)")
_NEXT_TERM_RE = re.compile(r"\s*([+-])\s*(?:(\d+(?:/\d+)?)\s*\*?\s*)?([a-z]+)(\d+)")


def _parse_fraction_str(coeff_s: str) -> Fraction:
    if "/" in coeff_s:
        num_s, den_s = coeff_s.split("/", 1)
        den = int(den_s)
        if den <= 0:
            raise ValueError(f"Non-positive fraction denominator in {coeff_s!r}")
        return Fraction(int(num_s), den)
    return Fraction(int(coeff_s), 1)


def parse_linear_form_strict(expr: str, expected_var: str, dim: int) -> list[Fraction]:
    """Parse canonical linear form strictly; rejects adjacent unsigned terms and wrong variables."""
    vec = [Fraction(0, 1) for _ in range(dim)]
    s = expr.strip()
    if not s:
        raise ValueError("Empty linear form expression")
    if s == "0":
        return vec

    pos = 0
    first = True
    while pos < len(s):
        pattern = _FIRST_TERM_RE if first else _NEXT_TERM_RE
        m = pattern.match(s, pos)
        if m is None:
            raise ValueError(f"Syntax error (missing operator or invalid token) near {s[pos:]!r} in {expr!r}")
        pos = m.end()
        first = False
        sign_s, coeff_s, var_s, idx_s = m.groups()
        if var_s != expected_var:
            raise ValueError(f"Expected variable {expected_var!r}, got {var_s!r} in {expr!r}")
        idx = int(idx_s) - 1
        if idx < 0 or idx >= dim:
            raise ValueError(f"Index out of range: {var_s}{idx_s} not in 1..{dim}")
        coeff = _parse_fraction_str(coeff_s) if coeff_s else Fraction(1, 1)
        if sign_s == "-":
            coeff = -coeff
        vec[idx] += coeff
        while pos < len(s) and s[pos].isspace():
            pos += 1
    return vec


def _sym_pack(i: int, j: int, n: int) -> int:
    i2 = i if i < j else j
    j2 = j if i < j else i
    return (i2 * (2 * n - i2 - 1)) // 2 + j2


def _diag_mask(struct: str, n: int, n_par: int) -> list[bool]:
    mask = [False] * n_par
    if struct in ("u", "l", "s", "w"):
        for t in range(n):
            idx = _sym_pack(t, t, n)
            if idx < n_par:
                mask[idx] = True
    return mask


def compute_recursion_triple(
    op: str,
    n: int,
    u_rows: list[list[Fraction]],
    v_rows: list[list[Fraction]],
    w_cols: list[list[Fraction]],
) -> tuple[int, int, int]:
    """Compute exact upstream khoruzhii/flip-cpd recursion triple (src/core/select.h)."""
    rk = len(u_rows)
    n_u = len(u_rows[0]) if rk else 0
    n_v = len(v_rows[0]) if rk else 0
    n_w = len(w_cols)

    if op in MUL_OPS:
        a_s, b_s, _ = MUL_OPS[op]
        mask_u = _diag_mask(a_s, n, n_u)
        mask_v = _diag_mask(b_s, n, n_v)
        ab = ag = bg = 0
        for r in range(rk):
            l_diag = all(mask_u[i] for i in range(n_u) if u_rows[r][i] != 0)
            r_diag = all(mask_v[j] for j in range(n_v) if v_rows[r][j] != 0)
            if l_diag and r_diag:
                ab += 1
            elif l_diag:
                ag += 1
            elif r_diag:
                bg += 1
        if a_s == "g" and b_s == "g":
            return (0, 0, 0)
        if a_s != "g" and b_s == "g":
            return (ab + ag, 0, 0)
        if a_s == "g" and b_s != "g":
            return (ab + bg, 0, 0)
        if op[0] == op[1]:
            return (ab, ag + bg, 0)
        return (ab, ag, bg)

    st = T_OPS[op]
    if st == "k":
        return (0, 0, 0)
    mask_u = _diag_mask(st, n, n_u)
    mask_v = _diag_mask(st, n, n_v)
    at = ag = gt = 0
    for r in range(rk):
        flag_t = (u_rows[r] == v_rows[r])
        l_diag = all(mask_u[i] for i in range(n_u) if u_rows[r][i] != 0)
        r_diag = all(mask_v[j] for j in range(n_v) if v_rows[r][j] != 0)
        flag_a = l_diag or r_diag
        if flag_t and flag_a:
            at += 1
        elif flag_a:
            ag += 1
        elif flag_t:
            gt += 1
    return (at, ag, gt)


def parse_scheme_txt_strict(
    txt_path: Path,
) -> tuple[str, int, int, tuple[int, int, int], str, int, int, int, list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]:
    """Parse and validate file naming, strict equations, no duplicates, and all live products."""
    m_fn = _FILE_RE.match(txt_path.name)
    if not m_fn:
        raise ValueError(f"Filename {txt_path.name} does not match <op>-<nnn>-rank<R>-rec-<a>-<b>-<c>-<z|q>.txt")
    op, n1_s, n2_s, n3_s, rk_s, ra_s, rb_s, rc_s, field_s = m_fn.groups()
    n = int(n1_s)
    if int(n2_s) != n or int(n3_s) != n:
        raise ValueError(f"Non-square dimensions in {txt_path.name}")
    expected_rank = int(rk_s)
    expected_rec = (int(ra_s), int(rb_s), int(rc_s))

    if op in MUL_OPS:
        a_s, b_s, gamma_mode = MUL_OPS[op]
        out_is_upper = (gamma_mode == "packed_upper")
        dim_map = {"g": n * n, "s": n * (n + 1) // 2, "w": n * (n + 1) // 2, "u": n * (n + 1) // 2, "l": n * (n + 1) // 2, "k": n * (n - 1) // 2}
        n_u = dim_map[a_s]
        n_v = dim_map[b_s]
        n_w = (n * (n + 1) // 2) if out_is_upper else (n * n)
    elif op in T_OPS:
        st = T_OPS[op]
        dim_map = {"g": n * n, "s": n * (n + 1) // 2, "w": n * (n + 1) // 2, "u": n * (n + 1) // 2, "k": n * (n - 1) // 2}
        n_u = dim_map[st]
        n_v = n_u
        n_w = n * (n + 1) // 2
    else:
        raise ValueError(f"Unsupported structured op {op!r}")

    m_parsed: dict[int, tuple[list[Fraction], list[Fraction]]] = {}
    c_parsed: dict[int, str] = {}
    seen_c = False
    for ln_no, raw in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        mm = _M_RE.match(line)
        if mm:
            if seen_c:
                raise ValueError(f"Product definition appears after output c definition at line {ln_no} in {txt_path.name}")
            r_idx = int(mm.group(1))
            if r_idx in m_parsed:
                raise ValueError(f"Duplicate definition of m{r_idx} at line {ln_no} in {txt_path.name}")
            m_parsed[r_idx] = (
                parse_linear_form_strict(mm.group(2), "a", n_u),
                parse_linear_form_strict(mm.group(3), "b", n_v),
            )
            continue
        cm = _C_RE.match(line)
        if cm:
            seen_c = True
            c_idx = int(cm.group(1))
            if c_idx in c_parsed:
                raise ValueError(f"Duplicate definition of c{c_idx} at line {ln_no} in {txt_path.name}")
            c_parsed[c_idx] = cm.group(2)
            continue
        raise ValueError(f"Malformed line {ln_no} in {txt_path.name}: {line!r}")

    if len(m_parsed) != expected_rank or set(m_parsed.keys()) != set(range(1, expected_rank + 1)):
        raise ValueError(f"Expected contiguous m1..m{expected_rank}, got keys {sorted(m_parsed.keys())}")
    if len(c_parsed) != n_w or set(c_parsed.keys()) != set(range(1, n_w + 1)):
        raise ValueError(f"Expected contiguous c1..c{n_w}, got keys {sorted(c_parsed.keys())}")

    u_rows = [m_parsed[r + 1][0] for r in range(expected_rank)]
    v_rows = [m_parsed[r + 1][1] for r in range(expected_rank)]
    w_cols = [parse_linear_form_strict(c_parsed[k + 1], "m", expected_rank) for k in range(n_w)]

    # Live rank-1 term check: no zero left factor, zero right factor, or unused product
    for r in range(expected_rank):
        if all(x == 0 for x in u_rows[r]):
            raise ValueError(f"Dead product m{r + 1}: left factor U row is identically zero")
        if all(x == 0 for x in v_rows[r]):
            raise ValueError(f"Dead product m{r + 1}: right factor V row is identically zero")
        if all(w_cols[k][r] == 0 for k in range(n_w)):
            raise ValueError(f"Unused product m{r + 1}: zero weight in all outputs c1..c{n_w}")

    # Rational bounds & -z tag check
    max_den = 1
    max_num = 0
    for mat in (u_rows, v_rows, w_cols):
        for row in mat:
            for val in row:
                if val.denominator > max_den:
                    max_den = val.denominator
                if abs(val.numerator) > max_num:
                    max_num = abs(val.numerator)
    if field_s == "z" and max_den != 1:
        raise ValueError(f"Filename tagged '-z' but max_den={max_den}")

    # Recursion triple rec-a-b-c check matching flip-cpd/src/core/select.h
    actual_rec = compute_recursion_triple(op, n, u_rows, v_rows, w_cols)
    if actual_rec != expected_rec:
        raise ValueError(f"Recursion triple mismatch: filename says rec-{expected_rec}, computed rec-{actual_rec}")

    return op, n, expected_rank, expected_rec, field_s, n_u, n_v, n_w, u_rows, v_rows, w_cols


def validate_npy_pairs_against_txt(
    pairs_flat: list[tuple[int, int]],
    rk: int,
    n_u: int,
    n_v: int,
    n_w: int,
    field_s: str,
    u_rows: list[list[Fraction]],
    v_rows: list[list[Fraction]],
    w_cols: list[list[Fraction]],
) -> None:
    """Validate every binary (num, den) pair including zeros, reduction, and exact TXT equality."""
    expected_pairs = rk * (n_u + n_v + n_w)
    if len(pairs_flat) != expected_pairs:
        raise ValueError(f"Binary pair count mismatch: expected {expected_pairs}, got {len(pairs_flat)}")

    for idx, (num, den) in enumerate(pairs_flat):
        if den <= 0:
            raise ValueError(f"Invalid non-positive denominator in .npy at pair {idx}: ({num}, {den})")
        if num == 0 and den != 1:
            raise ValueError(f"Non-canonical zero pair in .npy at pair {idx}: ({num}, {den})")
        if math.gcd(abs(num), den) != 1:
            raise ValueError(f"Unreduced rational pair in .npy at pair {idx}: ({num}, {den})")
        if field_s == "z" and den != 1:
            raise ValueError(f"File tagged '-z' but .npy contains denominator {den} at pair {idx}")

    su = rk * n_u
    sv = rk * n_v
    for r in range(rk):
        for i in range(n_u):
            num, den = pairs_flat[r * n_u + i]
            if Fraction(num, den) != u_rows[r][i]:
                raise ValueError(f"Exact coefficient mismatch between .txt and .npy at U[{r}, {i}]")
        for j in range(n_v):
            num, den = pairs_flat[su + r * n_v + j]
            if Fraction(num, den) != v_rows[r][j]:
                raise ValueError(f"Exact coefficient mismatch between .txt and .npy at V[{r}, {j}]")
        for k in range(n_w):
            num, den = pairs_flat[su + sv + r * n_w + k]
            if Fraction(num, den) != w_cols[k][r]:
                raise ValueError(f"Exact coefficient mismatch between .txt and .npy at W[{r}, {k}]")


def _read_npy_int64_pairs(npy_path: Path, expected_cols: int) -> list[tuple[int, int]]:
    """Pure-stdlib NPY reader enforcing v1/v2, C-order, <i8 int64, exact shape and payload bytes."""
    data = npy_path.read_bytes()
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError(f"Invalid NPY magic header in {npy_path.name}")
    major, minor = data[6], data[7]
    if major == 1:
        hlen = struct.unpack("<H", data[8:10])[0]
        h_start = 10
    elif major in (2, 3):
        hlen = struct.unpack("<I", data[8:12])[0]
        h_start = 12
    else:
        raise ValueError(f"Unsupported NPY version {(major, minor)} in {npy_path.name}")
    header_str = data[h_start : h_start + hlen].decode("latin1").strip()
    header = ast.literal_eval(header_str)
    if not isinstance(header, dict):
        raise ValueError(f"Invalid NPY header object in {npy_path.name}")
    if header.get("descr") != "<i8":
        raise ValueError(f"Expected dtype '<i8', got {header.get('descr')!r}")
    if header.get("fortran_order") is not False:
        raise ValueError(f"Expected C-order (fortran_order=False), got {header.get('fortran_order')!r}")
    if header.get("shape") != (1, expected_cols):
        raise ValueError(f"Expected shape (1, {expected_cols}), got {header.get('shape')!r}")
    payload = data[h_start + hlen :]
    expected_bytes = expected_cols * 8
    if len(payload) != expected_bytes:
        raise ValueError(f"Truncated/padded .npy payload: expected {expected_bytes} bytes, got {len(payload)}")
    ints = struct.unpack(f"<{expected_cols}q", payload)
    return [(ints[2 * t], ints[2 * t + 1]) for t in range(expected_cols // 2)]



def _build_symbolic_matrix(struct: str, n: int, prefix: str) -> tuple[Matrix, list[object]]:
    """Construct n x n symbolic structured matrix and coordinate symbol list."""
    mat = Matrix.zeros(n, n)
    ordered: list[object] = []

    def _next_sym() -> object:
        idx = len(ordered) + 1
        sym = symbols(f"{prefix}{idx}")
        ordered.append(sym)
        return sym

    if struct == "g":
        for i in range(n):
            for j in range(n):
                mat[i, j] = _next_sym()
    elif struct == "u":
        for i in range(n):
            for j in range(i, n):
                mat[i, j] = _next_sym()
    elif struct == "l":
        for i in range(n):
            for j in range(i, n):
                mat[j, i] = _next_sym()
    elif struct == "s":
        for i in range(n):
            for j in range(i, n):
                s = _next_sym()
                mat[i, j] = s
                if i != j:
                    mat[j, i] = s
    elif struct == "k":
        for i in range(n):
            for j in range(i + 1, n):
                s = _next_sym()
                mat[i, j] = s
                mat[j, i] = -s
    elif struct == "w":
        for i in range(n):
            for j in range(i, n):
                s = _next_sym()
                mat[i, j] = s
                if i != j:
                    mat[j, i] = -s
    else:
        raise ValueError(f"Unknown structure {struct!r}")

    return mat, ordered


def _pack_symbolic_output(prod: Matrix, n: int, out_is_upper: bool) -> list[object]:
    if out_is_upper:
        return [expand(prod[i, j]) for i in range(n) for j in range(i, n)]
    return [expand(prod[i, j]) for i in range(n) for j in range(n)]


def verify_txt_and_npy(txt_path: Path, require_npy: bool = True) -> tuple[bool, dict[str, object]]:
    """Strictly verify .txt equations, live products, rec triple, .npy entry match, and symbolic C = A * B."""
    try:
        op, n, rk, rec, field_s, n_u, n_v, n_w, u_rows, v_rows, w_cols = parse_scheme_txt_strict(txt_path)
    except ValueError as exc:
        return False, {"error": str(exc)}

    npy_path = txt_path.with_suffix(".npy")
    npy_checked = False
    if npy_path.exists():
        try:
            exp_len = 2 * rk * (n_u + n_v + n_w)
            strict_pairs = _read_npy_int64_pairs(npy_path, exp_len)
            arr = np.load(npy_path, allow_pickle=False)
            if arr.dtype != np.int64 or arr.shape != (1, exp_len):
                raise ValueError(f"Unexpected .npy shape/dtype: {arr.shape} {arr.dtype} vs (1, {exp_len}) int64")
            raw_ints = arr.reshape(-1, 2).tolist()
            pairs = [(int(pair[0]), int(pair[1])) for pair in raw_ints]
            if pairs != strict_pairs:
                raise ValueError("NumPy loaded values differ from strict NPY header/payload decode")
            validate_npy_pairs_against_txt(pairs, rk, n_u, n_v, n_w, field_s, u_rows, v_rows, w_cols)
            npy_checked = True
        except ValueError as exc:
            return False, {"error": f".npy validation failed: {exc}"}
    elif require_npy:
        return False, {"error": f"Missing required paired binary {npy_path.name}"}

    if op in MUL_OPS:
        a_s, b_s, gamma_mode = MUL_OPS[op]
        out_is_upper = (gamma_mode == "packed_upper")
        b_struct = b_s
        is_mul = True
    else:
        a_s = T_OPS[op]
        b_struct = a_s
        out_is_upper = True
        is_mul = False

    a_mat, a_syms = _build_symbolic_matrix(a_s, n, "a")
    b_mat, b_syms = _build_symbolic_matrix(b_struct, n, "b")
    prod = (a_mat * b_mat) if is_mul else (a_mat * b_mat.T)
    c_truth = _pack_symbolic_output(prod, n, out_is_upper)

    m_sym: list[object] = []
    for r in range(rk):
        u_form = sum((Rational(u_rows[r][i].numerator, u_rows[r][i].denominator) * a_syms[i] for i in range(n_u) if u_rows[r][i] != 0), Rational(0, 1))
        v_form = sum((Rational(v_rows[r][j].numerator, v_rows[r][j].denominator) * b_syms[j] for j in range(n_v) if v_rows[r][j] != 0), Rational(0, 1))
        m_sym.append(u_form * v_form)

    sym_errs = 0
    for k in range(n_w):
        ck = sum((Rational(w_cols[k][r].numerator, w_cols[k][r].denominator) * m_sym[r] for r in range(rk) if w_cols[k][r] != 0), Rational(0, 1))
        if expand(c_truth[k] - ck) != 0:
            sym_errs += 1

    return sym_errs == 0, {
        "op": op,
        "n": n,
        "rank": rk,
        "rec": rec,
        "symbolic_outputs": n_w,
        "symbolic_errors": sym_errs,
        "npy_checked": npy_checked,
    }


def verify_dir(schemes_dir: Path, enforce_inventory: bool = True, require_npy: bool = True) -> int:
    txt_files = sorted(schemes_dir.glob("*.txt"))
    if not txt_files:
        print(f"ERROR: No .txt files found in {schemes_dir}", file=sys.stderr)
        return 1
    if enforce_inventory:
        all_entries = tuple(sorted(p.name for p in schemes_dir.iterdir()))
        if all_entries != EXPECTED_ALL_FILES:
            print(f"ERROR: Inventory mismatch: expected {EXPECTED_ALL_FILES}, got {all_entries}", file=sys.stderr)
            return 1
        found = tuple(p.name for p in txt_files)
        if found != EXPECTED_FILES:
            print(f"ERROR: Text inventory mismatch: expected {EXPECTED_FILES}, got {found}", file=sys.stderr)
            return 1
    all_ok = True
    for p in txt_files:
        ok, info = verify_txt_and_npy(p, require_npy=require_npy)
        status = "PASS" if ok else "FAIL"
        print(f"[SYMPY {status}] {p.name}: {info}")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Hardened SymPy symbolic verifier for structured MM certificates.")
    parser.add_argument("--dir", type=Path, default=None, help="Optional custom directory of scheme .txt files.")
    parser.add_argument("--allow-missing-npy", action="store_true", help="Allow .txt verification when paired .npy is absent.")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    if args.dir is not None:
        return verify_dir(args.dir, enforce_inventory=False, require_npy=(not args.allow_missing_npy))
    if args.allow_missing_npy:
        print("ERROR: --allow-missing-npy cannot be used on the default release check", file=sys.stderr)
        return 1
    return verify_dir(here / "schemes", enforce_inventory=True, require_npy=True)


if __name__ == "__main__":
    raise SystemExit(main())
