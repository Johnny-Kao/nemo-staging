"""Regression check for the TKE mixing-length limiter on nonuniform W levels.

Run from the repository root with Python 3 and gfortran. Compile the
production limiter and coefficient loops for one column. The oracle uses
the W-point coordinates and distance constraints, not the two sweeps.
"""
import math
import re
import subprocess
import tempfile
from pathlib import Path

SOURCE = "src/OCE/ZDF/zdftke.F90"
N = 8
FLOOR = 0.01
# e3t includes a final ghost-cell thickness; W coordinates exclude that last edge.
CASES = [
    ("uniform", [5]*8, [.04, 5, 10, 20, 1, 30, 10, FLOOR], [1]*7),
    ("stretch", [2, 5, 20, 35, 50, 80, 100, 120], [.04, 2, 20, 20, 1, 30, 10, FLOOR], [1]*7),
    ("stretch_bound", [2, 5, 20, 35, 50, 80, 100, 120], [.04, 5, 20, 40, 60, 1, 60, FLOOR], [1]*7),
    ("reverse", [40, 25, 15, 8, 4, 2, 1, .5], [.04, 15, 25, 30, 1, 12, 5, FLOOR], [1]*7),
    ("partial_bottom", [3, 6, 12, 24, 4, 48, 60, 75], [.04, 3, 25, 30, 1, FLOOR, FLOOR, FLOOR], [1,1,1,1,1,0,0]),
    ("stratified_synthetic", [3, 7, 15, 30, 60, 120, 220, 300], [.04, 5, 20, 12, 2, 50, 100, FLOOR], [1]*7),
    ("inactive_bound", [3, 7, 15, 30, 60, 120, 220, 300], [.04,.1,.1,.1,.1,.1,.1,FLOOR], [1]*7),
]
# Synthetic positive turbulence values; coefficients include nonzero background floors.
ENERGY = [1e-4, 2e-5, 4e-5, 8e-5, 1e-6, 3e-5, 1e-5, 1e-6]

def source():
    return (Path(__file__).resolve().parents[2] / SOURCE).read_text()

def expand(block):
    block = re.sub(r"(?m)^\s*DO_2Dik\(\s*0,\s*0,\s*([^,]+),\s*([^,]+),\s*([^)]+)\)\s*(?:!.*)?$",
                   r"do jk = \1, \2, \3\n  do ji = 1, jpi", block)
    block = re.sub(r"(?m)^\s*END_2D\s*(?:!.*)?$", "  end do\nend do", block)
    if "DO_2Dik" in block or "END_2D" in block:
        raise ValueError("unexpanded production macro")
    return block

def driver(src):
    start = src.index("CASE ( 2 )           ! |dk[xml]|")
    end = src.index("END SELECT", start)
    limiter = "select case(nn_mxl)\n" + expand(src[start:end]) + "\nend select\n"
    start = src.index("DO_2Dik( 0, 0, 1, jpkm1, 1 )   !* vertical eddy viscosity")
    end = src.index("END_2D", start) + len("END_2D")
    coeff = expand(src[start:end])
    return """program mixing_length
implicit none
integer, parameter :: wp=selected_real_kind(15), jpi=1, jpj=1, jpk=8, jpkm1=jpk-1, Kaa=1
integer :: ji,jj,jk,nn_mxl
real(wp), parameter :: rn_ediff=0.1_wp
real(wp) :: e3t(jpi,jpj,jpk,1), zmxlm(jpi,jpk), zmxld(jpi,jpk)
real(wp) :: en(jpi,jpj,jpk), wmask(jpi,jpj,jpk), avmb(jpk), avtb(jpk), avtb_2d(jpi,jpj)
real(wp) :: p_avm(jpi,jpj,jpk), p_avt(jpi,jpj,jpk), dissl(jpi,jpj,jpk)
real(wp) :: zemxl, zemlm, zemlp, zsqen, zav
jj=1
read(*,*) nn_mxl
read(*,*) e3t(1,1,:,1)
read(*,*) zmxlm(1,:)
read(*,*) en(1,1,:)
read(*,*) wmask(1,1,1:jpkm1)
wmask(1,1,jpk)=0
zmxld=0.01_wp
zmxld(:,1)=zmxlm(:,1)
avmb=1.2e-4_wp
avtb=1.2e-5_wp
avtb_2d=1._wp
""" + limiter + coeff + """
do jk=1,jpkm1
  write(*,'(5(es25.16,1x))') zmxlm(1,jk),zmxld(1,jk),p_avm(1,1,jk),p_avt(1,1,jk),dissl(1,1,jk)
end do
end program mixing_length
"""

def oracle(mode, thickness, raw, masks):
    z = [0.]
    for h in thickness[:-1]:
        z.append(z[-1]+h)
    rows = []
    for k in range(N-1):
        up = min(raw[i]+z[k]-z[i] for i in range(k+1))
        down = min(raw[i]+z[i]-z[k] for i in range(k,N))
        # Both schemes leave the surface value unchanged.
        mix = raw[0] if k==0 else min(up,down)
        diss = mix if mode==2 or k==0 else math.sqrt(up*down)
        rate = math.sqrt(ENERGY[k])
        coef = .1*mix*rate
        rows.append([mix,diss,max(coef,1.2e-4)*masks[k],max(coef,1.2e-5)*masks[k],rate/diss])
    return rows

def exercise(exe, label):
    failed = set()
    for name, thickness, raw, masks in CASES:
        for mode in (2,3):
            inputs = "\n".join(" ".join(map(str,row)) for row in ([mode],thickness,raw,ENERGY,masks))+"\n"
            lines = subprocess.check_output([str(exe)], input=inputs, text=True).splitlines()
            got = [list(map(float,line.split())) for line in lines]
            want = oracle(mode,thickness,raw,masks)
            assert len(got)==len(want) and all(len(row)==5 for row in got)
            errors = [max(abs(a[c]-b[c]) for a,b in zip(got,want)) for c in range(5)]
            bad = any(not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-13)
                      for row, expected in zip(got,want) for a,b in zip(row,expected))
            if bad:
                failed.add((name,mode))
            print(f"{label} {name} nn_mxl={mode}: {'MISMATCH' if bad else 'PASS'} "
                  f"max_abs(length,diss_length,avm,avt,dissl)={errors}",flush=True)
    return failed

def main():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "mixing_length.f90"
        exe = p.with_suffix("")
        p.write_text(driver(source()))
        subprocess.run(
            ["gfortran", "-O1", "-ffree-line-length-none", "-fdefault-real-8",
             "-fcheck=all", "-ffpe-trap=invalid,zero,overflow", str(p), "-o", str(exe)],
            check=True,
        )
        failed = exercise(exe, "limiter")
    if failed:
        raise SystemExit(f"Mixing-length regression: {sorted(failed)}")
    print("All mixing-length and coefficient checks passed.")


if __name__ == "__main__":
    main()
