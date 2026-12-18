"""Gói tái lập của bài P01 (C-105, 02/12/2026): CHÉP ra một thư mục riêng đúng những tệp cần để sinh lại mọi con số
của bản thảo — không xoá, không sửa gì trong kho.

Vì sao có script này. Nhận xét 25 của người hướng dẫn yêu cầu công khai mã, tập đóng băng, trọng số, cấu hình và script.
Kho làm việc chứa cả mã của các thí nghiệm cũ, bộ dựng tài liệu và phần cứng; gói công khai của P01 chỉ cần phần
"sống" với bài. Script tính phần đó bằng ĐỒ THỊ IMPORT (không liệt kê tay), chép kèm kết quả và mô hình, ghi
MANIFEST.json (đường dẫn, kích thước, SHA-256), rồi — với --verify — chạy lại trong chính gói đó:
  (1) toàn bộ phép thử (code/tests);  (2) cost_unit_weight.py và review_checks.py analyse, so TỪNG BYTE với tệp gốc.

    python scripts/make_release_p01.py --out <thư mục MỚI hoặc rỗng> [--paper <GPT outputs/V7>] [--verify]
Với --paper, gói có thêm thư mục paper/: bộ sinh mọi số, bảng và hình của bản thảo (tools/make_v710.py) cùng các tệp nó sinh;
--verify khi đó chạy lại bộ sinh trên results/ của gói và so từng byte các tệp số, bảng và dữ liệu hình. Bản thảo không vào gói.

Script KHÔNG công khai gì và không chạm vào thư mục nguồn. Thư mục đích phải chưa tồn tại hoặc rỗng.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import math
import os
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]                     # .../research
CODE_DIRS = ("code/polarlib", "code/tests", "code/experiments", "code/tools", "src", "scripts", "hw")

# script GỐC của bài: mỗi script sinh ra ít nhất một tệp mà bản thảo v7.4 đọc (trực tiếp hoặc qua mô hình đóng băng)
ROOT_SCRIPTS = (
    "scripts/collect_sc_errors.py", "scripts/train_failure_detector.py", "scripts/train_corrector_v2.py",   # dữ liệu và mô hình đóng băng
    "scripts/sweep_selective_snr.py", "scripts/eval_selective_v2.py", "scripts/quantize_models.py",           # N = 128; bản INT8
    "scripts/regime_study.py", "scripts/extra_config_train.py", "scripts/scl_same_stream.py",                 # EXP-021, SCL trên cùng khung
    "scripts/alpha_validation_by_snr.py", "scripts/xcheck_sc_external.py",                                    # α theo SNR; EXP-020
    "scripts/gate_control_study.py", "scripts/scl_stream.py", "scripts/scl_fast.py",                          # ngưỡng τ của cổng H (EXP-023)
    "scripts/review_checks.py", "scripts/cost_unit_weight.py", "scripts/scl_xcheck.py",                       # EXP-024
    "scripts/scl_tie_diagnosis.py", "scripts/scl_double_pm_baseline.py", "scripts/ml_margin_check.py",       # EXP-025 (bản thảo v7.7)
    "scripts/cost_gate_h_ranker.py",
    "scripts/ranker_per_snr.py",                                                                             # EXP-026 (bản thảo v7.8)
    "scripts/confirm_stream.py", "scripts/cost_gate_h_ranker_v2.py", "scripts/cost_scl2_late_orderings.py",   # EXP-027 và hai số đếm (v7.9)
    "scripts/eqcf_codes.py",                                                                                 # EXP-028 (v7.10)
    "scripts/posthoc_gated_scl.py",                                                                          # EXP-030 (post hoc, v7.10)
    "scripts/posthoc_gated_scl_v2.py", "scripts/gate_platt_invariance.py",                                    # v7.11 (18/12): count of gated SCL-2; Platt check
    "scripts/make_release_p01.py",
)
EXTRA_FILES = ("code/requirements.txt", "docs/CONVENTIONS.md", "configs/failure_detector.yaml",
               "configs/sc_baseline.yaml", "configs/scl_baseline.yaml", "configs/cascl_baseline.yaml")
PUBLIC_README = "release/README_P01.md"                                  # README.md of the public package (the workspace README is internal)
PAPER_FILES = ("tools/make_v711.py", "manuscripts/numbers_v711.tex", "manuscripts/table1_v711.tex", "manuscripts/table2_v711.tex",
               "manuscripts/figdata_v711.json", "figures/fig2_robust_v711.pdf", "figures/fig3_fer_v711.pdf", "figures/fig4_budget_v711.pdf")
PAPER_GENERATED = PAPER_FILES[1:5]                                       # phải sinh lại đúng từng byte (PDF hình có thể khác byte giữa các bản matplotlib)
RESULT_GLOBS = (
    "results/sc_error_dataset/**/*", "results/failure_detector/*", "results/models/*", "results/quantization/*",
    "results/selective_v2/selective_sweep.csv", "results/selective_v2/selective_v2_nn2.csv", "results/selective_v2/selective_v2_nn2_int8.csv",
    "results/regime_study/**/*", "results/review_checks/**/*", "results/external_xcheck/*", "results/ranker_per_snr/**/*",
    "results/gate_control/PROTOCOL_EXP023_*", "results/gate_control/prepare_N*", "results/gate_control/thresholds_by_snr_N*",
    "results/gate_control/analysis_[BCDE]_20261129.json",                                                    # luồng xác nhận của EXP-023, bốn mã (v7.10)
    "results/confirm_stream/**/*", "results/eqcf_codes/*", "results/half_db_ds/*", "results/posthoc_gated_scl/*",
    "results/gate_control/frames_[BCDE]_*.npz", "results/gate_control/scl_*", "results/gate_control/models/**/*",   # inputs of EXP-030 (14 MB)                                                   # EXP-027 (luồng khoá), EXP-028
)


def code_files():
    out = {}
    for d in CODE_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            if "__pycache__" not in p.parts:
                out[p.relative_to(ROOT).as_posix()] = p
    return out


def module_table(files):
    mod = {}
    for rel in files:
        parts = pathlib.PurePosixPath(rel).with_suffix("").parts
        if rel.startswith("code/polarlib/"):
            mod["polarlib" if parts[-1] == "__init__" else "polarlib." + parts[-1]] = rel
        elif rel.startswith("src/"):
            mod[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = rel
        elif rel.startswith("scripts/"):
            mod.setdefault(parts[-1], rel)
    return mod


def imports_of(rel, path, mod):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    pkg = None
    if rel.startswith("code/polarlib/"):
        pkg = "polarlib"
    elif rel.startswith("src/"):
        pkg = ".".join(pathlib.PurePosixPath(rel).parts[:-1])
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            m = n.module or ""
            if n.level and pkg:
                base = pkg.split(".")
                base = base[:len(base) - (n.level - 1)]
                m = ".".join(base + ([m] if m else []))
            names.add(m)
            names.update(f"{m}.{a.name}" for a in n.names)
    out = set()
    for m in names:
        parts = m.split(".")
        for k in range(len(parts), 0, -1):                        # gói cha cũng được nạp (chạy __init__)
            if ".".join(parts[:k]) in mod:
                out.add(mod[".".join(parts[:k])])
    return out - {rel}


def closure(files, roots):
    mod = module_table(files)
    graph = {rel: imports_of(rel, p, mod) for rel, p in files.items()}
    seen, stack = set(), [r for r in roots if r in files]
    missing = [r for r in roots if r not in files]
    while stack:
        r = stack.pop()
        if r not in seen:
            seen.add(r)
            stack.extend(graph[r])
    return seen, graph, missing


def lines(p):
    with open(p, encoding="utf-8", errors="replace") as fh:
        return sum(1 for _ in fh)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan():
    files = code_files()
    tests = [r for r in files if r.startswith("code/tests/")]
    live, graph, missing = closure(files, list(ROOT_SCRIPTS) + tests)
    data = []
    for g in RESULT_GLOBS:
        data += [p for p in sorted(ROOT.glob(g)) if p.is_file() and "__pycache__" not in p.parts]
    extra = [ROOT / e for e in EXTRA_FILES if (ROOT / e).is_file()]
    return files, sorted(live), data, extra, missing


def build(out, files, live, data, extra, paper=None):
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"thư mục đích {out} đã có tệp — chọn thư mục mới (script không ghi đè, không xoá)")
    man = []
    for rel in live:
        man.append(("code", rel, files[rel]))
    for p in data:
        man.append(("data", p.relative_to(ROOT).as_posix(), p))
    for p in extra:
        man.append(("doc", p.relative_to(ROOT).as_posix(), p))
    man.append(("doc", "README.md", ROOT / PUBLIC_README))
    for rel in (PAPER_FILES if paper else ()):
        man.append(("paper", "paper/" + rel, paper / rel))
    rows = []
    for kind, rel, src in man:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        rows.append(dict(kind=kind, path=rel, bytes=src.stat().st_size, sha256=sha(src)))
    (out / "MANIFEST.json").write_text(json.dumps(dict(purpose="P01 reproduction package (copy; nothing published)", files=rows), indent=1), encoding="utf-8")
    return rows


def same_content(a, b, name, rel=1e-9):
    """Bằng nhau về nội dung: bỏ qua kiểu xuống dòng (CRLF/LF) và sai khác ở chữ số cuối của số thực (thư viện toán khác nhau
    giữa Windows và Linux cho p-value lệch khoảng 1 ulp); số nguyên và chữ phải trùng hẳn."""
    a, b = (x.decode("utf-8").replace("\r\n", "\n") for x in (a, b))
    if a == b:
        return True

    def eq(x, y):
        if isinstance(x, float) or isinstance(y, float):
            return isinstance(x, (int, float)) and isinstance(y, (int, float)) and math.isclose(x, y, rel_tol=rel, abs_tol=0.0)
        if isinstance(x, dict):
            return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
        if isinstance(x, list):
            return isinstance(y, list) and len(x) == len(y) and all(eq(u, v) for u, v in zip(x, y))
        return x == y

    def cell(s):
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return s
    if name.endswith(".json"):
        return eq(json.loads(a), json.loads(b))
    if name.endswith(".csv"):
        return eq([[cell(c) for c in r] for r in csv.reader(io.StringIO(a))], [[cell(c) for c in r] for r in csv.reader(io.StringIO(b))])
    return False


def run(cmd, cwd):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}                    # Windows pipes default to cp1252; tests print symbols such as ≡
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]


def verify(out):
    res = {}
    tests = sorted((out / "code" / "tests").glob("test_*.py"))               # cách chạy của kho: từng tệp, không cần pytest
    runs = {t.name: run([sys.executable, f"tests/{t.name}"], out / "code") for t in tests}
    res["tests"] = dict(ok=all(rc == 0 for rc, _ in runs.values()), files=len(runs), last_lines={k: v[1][0] for k, v in runs.items()})
    orig = {n: (ROOT / "results/review_checks" / n).read_bytes() for n in
            ("analysis_20261201.json", "variants_20261201.csv", "pairs_20261201.csv", "cost_unit_weight_N1024_K512_20261201.json",
             "cost_unit_weight_sensitivity_N1024_K512_20261201.csv")}
    rc1, t1 = run([sys.executable, "scripts/cost_unit_weight.py", "--tag", "20261201"], out)
    rc2, t2 = run([sys.executable, "scripts/review_checks.py", "analyse", "--tag", "20261201"], out)
    same = {n: same_content((out / "results/review_checks" / n).read_bytes(), b, n) for n, b in orig.items()}
    res["regenerate"] = dict(ok=rc1 == 0 and rc2 == 0 and all(same.values()), cost=t1[0], analyse=t2[0], same_content=same)
    if (out / "paper").is_dir():
        with tempfile.TemporaryDirectory() as tmp:
            ms = pathlib.Path(tmp) / "manuscripts"; ms.mkdir()
            rc3, t3 = run([sys.executable, str(out / "paper/tools/make_v711.py"), str(out / "results"), str(ms)], out)
            same3 = {n: (ms / pathlib.Path(n).name).is_file() and same_content((ms / pathlib.Path(n).name).read_bytes(), (out / "paper" / n).read_bytes(), n)
                     for n in PAPER_GENERATED}
        res["paper"] = dict(ok=rc3 == 0 and all(same3.values()), run=t3[0], same_content=same3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--paper", help="thư mục GPT outputs/V7 (chứa tools/make_v711.py và các tệp nó sinh)")
    ap.add_argument("--plan-only", action="store_true", dest="plan_only")
    args = ap.parse_args()
    files, live, data, extra, missing = plan()
    if missing:
        raise SystemExit(f"thiếu script gốc: {missing}")
    tot = sum(lines(p) for p in files.values())
    liv = sum(lines(files[r]) for r in live)
    left = sorted(set(files) - set(live))
    print(f"mã Python trong research/: {len(files)} tệp, {tot} dòng")
    print(f"gói P01: {len(live)} tệp mã, {liv} dòng ({100 * liv / tot:.1f} %); dữ liệu và mô hình: {len(data)} tệp, {sum(p.stat().st_size for p in data) / 1e6:.1f} MB")
    print(f"KHÔNG vào gói: {len(left)} tệp mã, {tot - liv} dòng:")
    for r in left:
        print(f"    {lines(files[r]):5d}  {r}")
    if args.plan_only:
        return
    out = pathlib.Path(args.out).resolve()
    paper = pathlib.Path(args.paper).resolve() if args.paper else None
    if paper:
        lack = [r for r in PAPER_FILES if not (paper / r).is_file()]
        if lack:
            raise SystemExit(f"thiếu tệp của bản thảo: {lack}")
    rows = build(out, files, live, data, extra, paper)
    print(f"đã chép {len(rows)} tệp vào {out}; MANIFEST.json ghi kích thước và SHA-256")
    if args.verify:
        res = verify(out)
        (out / "VERIFY.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res, indent=1, ensure_ascii=False))
        if not (res["tests"]["ok"] and res["regenerate"]["ok"] and res.get("paper", {"ok": True})["ok"]):
            raise SystemExit("KIỂM CHỨNG KHÔNG ĐẠT")
        print("KIỂM CHỨNG ĐẠT: gói tự chạy được; sinh lại đúng nội dung các tệp phân tích của EXP-024 (số thực tới 1e-9 tương đối)"
              + ("; bộ sinh của bản thảo cho lại đúng các tệp số, bảng và dữ liệu hình" if "paper" in res else ""))


if __name__ == "__main__":
    main()
