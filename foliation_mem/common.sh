# same numbers on every runner: one instruction set for BLAS, numpy and numba
export OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" NUMBA_CPU_NAME=haswell PYTHONUNBUFFERED=1
P=${P:-https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr}
ROOT=${ROOT:-$HOME/fm}; SRC=$ROOT/src; mkdir -p $ROOT
get_source() { # pinned commit, no large files
  [ -d $SRC/.git ] || git clone -q --filter=blob:none --no-checkout https://github.com/saksham-loonker/SpiraFolia $SRC
  git -C $SRC sparse-checkout set --no-cone '/*' '!/outputs/' '!/docs/*.jpg' '!/docs/*.png' '!/docs/ink/'
  git -C $SRC checkout -q ${COMMIT:-0f862a7b5229c2bbaffe691b20989aa9d6deebbb}
  cp $GITHUB_WORKSPACE/foliation_mem/net.py $SRC/foliation/net.py
  python - $SRC/foliation/io.py <<'PY'
import re, sys
t = open(sys.argv[1]).read()
n = re.sub(r"zarr\.storage\.FSStore\(path, mode='r', exceptions=\(.*?\)\)", "__import__('foliation.net', fromlist=['x']).Http(path)", t)
assert n != t
open(sys.argv[1], 'w').write(n)
PY
  pip install -q -r $GITHUB_WORKSPACE/foliation_mem/requirements.txt; pip install -q --no-deps -e $SRC; pip freeze | grep -i -E 'numpy|scipy|numba|zarr' ; lscpu | grep 'Model name'; nproc; free -m; df -h / /mnt | cat
}
ours() { # our files laid over a copy of the pinned source
  mkdir -p $ROOT/ours; cp -r $SRC/foliation $ROOT/ours/; cp $GITHUB_WORKSPACE/foliation_mem/own/foliation/*.py $ROOT/ours/foliation/; }
