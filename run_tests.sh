#!/bin/sh
# Testy konwencji slayer-ft — offline, CPU, ok. 2 s (7 testow). Linux/vast.ai.
# Odpalanie: ./run_tests.sh (lub: cd slayer-ft && python tests/test_conventions.py)
# Nadpisie pythona: CTHULHU_PYTHON=/sciezka/do/python ./run_tests.sh
cd "$(dirname "$0")/slayer-ft" || exit 1

PY="${CTHULHU_PYTHON:-}"
if [ -z "$PY" ]; then
    if command -v python >/dev/null 2>&1; then
        PY=python
    else
        echo "Brak pythona — ustaw CTHULHU_PYTHON albo zainstaluj (patrz SETUP_WORKSPACE.md)."
        exit 1
    fi
fi

"$PY" -X utf8 tests/test_conventions.py
if [ $? -ne 0 ]; then
    echo ""
    echo "TESTY NIE PRZESZLY — nie odpalaj notebookow ani run_smoke.py/run_full.py."
    exit 1
fi
echo ""
echo "7 x OK — mozesz odpalac notebooki i skrypty runu."
