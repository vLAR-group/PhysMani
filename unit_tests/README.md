# Regression tests

Run from the outer PhysMani repository root with the packages installed.
Keep RLBench/PyRep and simulator shared-library paths configured by the runtime.
No test requires updated_3d_diffuser_actor.

Bench, policy, collection and evaluation launchers:

```bash
CUDA_VISIBLE_DEVICES="" PHYSMANI_RUN_WM_GPU=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 conda run --no-capture-output -n 3d_diffuser_actor python -m unittest discover -s unit_tests -p 'test_[!w]*.py' -v
```

World-model tests:

```bash
CUDA_VISIBLE_DEVICES="" PHYSMANI_RUN_WM_GPU=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 conda run --no-capture-output -n lerobot python -m unittest discover -s unit_tests -p 'test_w*.py' -v
```

These two patterns cover every test file exactly once. Launcher and transport
tests use mocks; they do not start collection, training, evaluation or servers.

The real WM GPU smoke is opt-in and skipped by the commands above.
The recorded-input test reads 32 existing episodes under
`eval_logs/physmani_data_20260919_113542_100634`; it skips if that fixture is absent.
The small legacy pickle fixture in `unit_tests/fixtures/` remains necessary to
verify old data can be read without the old Python modules.

Outer tests retain behavior, serialization and import-boundary coverage.
Legacy re-export identity tests remain in the original inner repository only.
